// Command edge runs Hanzo's unified sovereign edge plane, composing
// hanzoai/ingress, hanzoai/status, hanzoai/egress, and hanzoai/fabric (*.zt)
// into a single cloud-agnostic Go 1.27.1 binary with zero external tunnel SDKs.
package main

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"syscall"

	"hanzo.ai/edge/pkg/edge"
)

var (
	version   = "dev"
	buildDate = "unknown"
)

func main() {
	if len(os.Args) > 1 && (os.Args[1] == "version" || os.Args[1] == "--version") {
		fmt.Printf("hanzo-edge %s (built %s)\n", version, buildDate)
		return
	}

	logger := slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelInfo}))
	if err := keepCrash(terminationLog); err != nil {
		logger.Warn("crash reports go to stderr only", "error", err)
	}
	cfg, err := edge.ConfigFromEnv(os.Args[1:])
	if err != nil {
		logger.Error("invalid edge configuration", "error", err)
		_ = keepError(terminationLog, err)
		os.Exit(1)
	}

	logger.Info("starting hanzo-edge",
		"version", version,
		"ingress", cfg.IngressEnabled,
		"status", cfg.StatusEnabled,
		"egress", cfg.EgressEnabled,
		"zt", cfg.ZTEnabled,
		"strict_zt", cfg.StrictZT,
		"require_pq", cfg.RequirePQ,
		"allow_hybrid_crypto", cfg.AllowHybridCrypto,
		"allow_legacy_crypto", cfg.AllowLegacyCrypto,
	)

	ctx, cancel := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer cancel()

	if err := edge.Run(ctx, cfg, logger); err != nil {
		logger.Error("hanzo-edge exited with error", "error", err)
		_ = keepError(terminationLog, err)
		os.Exit(1)
	}
}
