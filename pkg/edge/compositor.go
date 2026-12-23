package edge

import (
	"context"
	"fmt"
	"log/slog"
	"sync"

	// Ensure Pure-PQ hanzo.ai/fabric (*.zt) is compiled and initialized in the edge binary.
	_ "hanzo.ai/fabric"
)

// Run starts all configured orthogonal Hanzo edge planes concurrently and
// coordinates clean shutdown on context cancellation or fatal plane failure.
func Run(ctx context.Context, cfg Config, logger *slog.Logger) error {
	if err := cfg.Validate(); err != nil {
		return err
	}
	if logger == nil {
		logger = slog.Default()
	}

	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	var wg sync.WaitGroup
	errCh := make(chan error, 5)

	launch := func(name string, fn func(context.Context) error) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := fn(runCtx); err != nil && runCtx.Err() == nil {
				errCh <- fmt.Errorf("%s plane: %w", name, err)
				cancel()
			}
		}()
	}

	if cfg.ZTEnabled {
		launch("zt", func(c context.Context) error {
			return RunZT(c, logger)
		})
	}
	if cfg.StatusEnabled {
		launch("status", func(c context.Context) error {
			return RunStatus(c, cfg.StatusConfigPath, cfg.StatusListenAddr, logger)
		})
	}
	if cfg.IngressEnabled {
		launch("ingress", func(c context.Context) error {
			return RunIngress(c, cfg.IngressArgs, logger)
		})
	}
	if cfg.EgressEnabled {
		launch("egress", func(c context.Context) error {
			return RunEgress(c, cfg.EgressArgs, logger)
		})
	}

	if cfg.ReadyListen != "" {
		launch("ready", func(c context.Context) error {
			return RunReady(c, cfg.ReadyListen, ReadinessFromEnv(), logger)
		})
	}

	wg.Wait()
	close(errCh)
	for err := range errCh {
		if err != nil {
			return err
		}
	}
	return nil
}
