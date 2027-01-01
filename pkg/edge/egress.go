package edge

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/hanzoai/egress"
)

const egressShutdownTimeout = 30 * time.Second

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
		if errors.Is(err, os.ErrNotExist) {
			// Kernel compiled with CONFIG_SWAP=n: /proc/swaps does not exist
			// while /proc/meminfo still reports SwapTotal: 0 kB.
			return parseMeminfoSwapZero(meminfo)
		}
		return false
	}
	return parseKernelSwapDisabled(meminfo, swaps)
}

func parseMeminfoSwapZero(meminfo []byte) bool {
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
		return err == nil && kb == 0
	}
	return false
}

func parseKernelSwapDisabled(meminfo, swaps []byte) bool {
	if !parseMeminfoSwapZero(meminfo) {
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
	if logger == nil {
		logger = slog.Default()
	}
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

	kmsLower := strings.ToLower(strings.TrimSpace(cfg.KMS))
	logger.Info("egress plane started",
		"listen", cfg.Listen,
		"http_listen", cfg.HTTPListen,
		"pq_tls", cfg.TLSCert != "",
		"pq_mtls", cfg.TLSCA != "",
		"kms_zap_pq", strings.HasPrefix(kmsLower, "zap://") || strings.HasPrefix(kmsLower, "zap+pq://"),
		"policy_routes", srv.RouteCount(),
	)

	if err := ctx.Err(); err != nil {
		return nil
	}

	errCh := make(chan error, 1)
	go func() {
		errCh <- srv.Listen()
	}()

	select {
	case <-ctx.Done():
		logger.Info("egress plane draining", "timeout", egressShutdownTimeout.String())
		drainCtx, cancel := context.WithTimeout(context.Background(), egressShutdownTimeout)
		defer cancel()
		if app := srv.App(); app != nil {
			if err := app.ShutdownWithContext(drainCtx); err != nil {
				logger.Warn("egress graceful shutdown error", "error", err)
			}
		}
		select {
		case err := <-errCh:
			if err != nil {
				logger.Debug("egress listener exited after shutdown", "error", err)
			}
		case <-drainCtx.Done():
			logger.Warn("egress listener did not exit before drain deadline")
		}
		logger.Info("egress plane stopped")
		return nil
	case err := <-errCh:
		return err
	}
}
