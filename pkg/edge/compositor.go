package edge

import (
	"context"
	"fmt"
	"log/slog"
	"sync"

	"hanzo.ai/edge/internal/drain"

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

	web := configuredWeb(cfg)
	var wg sync.WaitGroup
	errCh := make(chan error, 4)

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
			return runZT(c, logger, web.SDKDrain())
		})
	}
	if cfg.StatusEnabled {
		launch("status", func(c context.Context) error {
			return RunStatus(c, cfg.StatusConfigPath, cfg.StatusListenAddr, logger)
		})
	}
	if cfg.IngressEnabled {
		launch("ingress", func(c context.Context) error {
			return runIngress(c, cfg.IngressArgs, logger, web, BackendPolicyFromConfig(cfg))
		})
	}
	if cfg.EgressEnabled {
		launch("egress", func(c context.Context) error {
			return RunEgress(c, cfg.EgressArgs, logger)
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

func configuredWeb(cfg Config) *drain.Web {
	if !cfg.IngressEnabled || !envBool("EDGE_WEB_DRAIN_ENABLED", false) {
		return nil
	}
	return drain.NewWeb(cfg.ZTEnabled)
}
