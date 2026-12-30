package edge

import (
	"bufio"
	"bytes"
	"context"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"runtime"
	"strconv"
	"strings"

	"github.com/hanzoai/egress"
)

// kernelSwapDisabled reports whether Linux has zero configured swap space
// (SwapTotal == 0 in /proc/meminfo and no active devices in /proc/swaps).
// Fail-closed: returns false on non-Linux or any read/parse error.
func kernelSwapDisabled() bool {
	if runtime.GOOS != "linux" {
		return false
	}
	meminfo, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return false
	}
	swaps, err := os.ReadFile("/proc/swaps")
	if err != nil {
		return false
	}
	return parseKernelSwapDisabled(meminfo, swaps)
}

func parseKernelSwapDisabled(meminfo, swaps []byte) bool {
	foundSwapTotal := false
	sc := bufio.NewScanner(bytes.NewReader(meminfo))
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "SwapTotal:") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			return false
		}
		kb, err := strconv.ParseUint(fields[1], 10, 64)
		if err != nil || kb != 0 {
			return false
		}
		foundSwapTotal = true
		break
	}
	if !foundSwapTotal {
		return false
	}
	lines := 0
	sc2 := bufio.NewScanner(bytes.NewReader(swaps))
	for sc2.Scan() {
		if strings.TrimSpace(sc2.Text()) != "" {
			lines++
		}
	}
	return lines == 1
}

// RunEgress embeds github.com/hanzoai/egress directly in-process as an optional
// outbound trust-boundary plane inside hanzo-edge, with zero duplicated code.
func RunEgress(ctx context.Context, args []string, logger *slog.Logger) error {
	var cfg egress.Config
	fs := flag.NewFlagSet("egress", flag.ContinueOnError)
	cfg.Flags(fs)
	if err := fs.Parse(args); err != nil {
		return fmt.Errorf("parsing egress flags: %w", err)
	}

	// Only pin the entire process with mlockall(MCL_CURRENT|MCL_FUTURE) when
	// kernel swap is actually configured. On swapless microVMs (SwapTotal == 0),
	// pages cannot be swapped to disk and mlockall causes madvise(MADV_DONTNEED)
	// to fail with EINVAL, defeating Go's heap scavenger across the whole edge
	// process (leaking GiBs of freed spans into Mlocked RAM).
	if !kernelSwapDisabled() {
		if err := egress.LockMemory(); err != nil {
			return fmt.Errorf("egress lock memory: %w", err)
		}
	} else {
		logger.Info("egress memory lock skipped (kernel SwapTotal=0; Go heap scavenger active)")
	}

	store, closeStore, err := egress.Vault(cfg)
	if err != nil {
		return fmt.Errorf("egress vault: %w", err)
	}
	defer closeStore()

	srv, err := egress.New(cfg, store, logger)
	if err != nil {
		return fmt.Errorf("egress server init: %w", err)
	}
	defer func() { _ = srv.Close() }()

	logger.Info("egress plane started",
		"listen", cfg.Listen,
		"http_listen", cfg.HTTPListen,
		"pq_tls", cfg.TLSCert != "",
		"pq_mtls", cfg.TLSCA != "",
		"kms_zap_pq", strings.HasPrefix(strings.ToLower(cfg.KMS), "zap+pq://"),
		"policy_routes", srv.RouteCount(),
	)

	errCh := make(chan error, 1)
	go func() {
		errCh <- srv.Listen()
	}()

	select {
	case <-ctx.Done():
		logger.Info("egress plane shutting down")
		_ = srv.Close()
		return nil
	case err := <-errCh:
		return err
	}
}
