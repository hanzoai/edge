package edge

import (
	"context"
	"flag"
	"fmt"
	"log/slog"
	"strings"

	"github.com/hanzoai/egress"
)

// RunEgress embeds github.com/hanzoai/egress directly in-process as an optional
// outbound trust-boundary plane inside hanzo-edge, with zero duplicated code.
func RunEgress(ctx context.Context, args []string, logger *slog.Logger) error {
	var cfg egress.Config
	fs := flag.NewFlagSet("egress", flag.ContinueOnError)
	cfg.Flags(fs)
	if err := fs.Parse(args); err != nil {
		return fmt.Errorf("parsing egress flags: %w", err)
	}

	if err := egress.LockMemory(); err != nil {
		return fmt.Errorf("egress lock memory: %w", err)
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
