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

	"hanzo.ai/edge/internal/drain"
	"hanzo.ai/edge/pkg/edge"
)

var (
	version   = "dev"
	buildDate = "unknown"
)

func main() {
	if len(os.Args) == 2 && os.Args[1] == "prestop" {
		if err := drain.PreStop(); err != nil {
			fmt.Fprintln(os.Stderr, "edge web drain:", err)
			os.Exit(1)
		}
		return
	}
	if len(os.Args) > 1 && (os.Args[1] == "version" || os.Args[1] == "--version") {
		fmt.Printf("hanzo-edge %s (built %s)\n", version, buildDate)
		return
	}

	logger := slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelInfo}))
	cfg, err := edge.ConfigFromEnv(os.Args[1:])
	if err != nil {
		logger.Error("invalid edge configuration", "error", err)
		os.Exit(1)
	}

	logger.Info("starting hanzo-edge",
		"version", version,
		"ingress", cfg.IngressEnabled,
		"status", cfg.StatusEnabled,
		"egress", cfg.EgressEnabled,
		"zt", cfg.ZTEnabled,
		"strict_zt", cfg.StrictZT,
	)

	ctx, cancel := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer cancel()

	if err := edge.Run(ctx, cfg, logger); err != nil {
		logger.Error("hanzo-edge exited with error", "error", err)
		os.Exit(1)
	}
}
