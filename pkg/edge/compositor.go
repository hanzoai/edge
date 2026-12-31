package edge

import (
	"context"
	"fmt"
	"log/slog"
	"sync"
	"time"

	"hanzo.ai/edge/internal/drain"

	// Ensure Pure-PQ hanzo.ai/fabric (*.zt) is compiled and initialized in the edge binary.
	_ "hanzo.ai/fabric"
)

// Run starts all configured orthogonal Hanzo edge planes concurrently and
// coordinates zero-downtime drain-before-kill shutdown on context cancellation
// or fatal plane failure.
func Run(ctx context.Context, cfg Config, logger *slog.Logger) error {
	if err := cfg.Validate(); err != nil {
		return err
	}
	if logger == nil {
		logger = slog.Default()
	}

	// Decouple plane lifetimes from the outer signal ctx so SIGTERM/SIGINT can
	// immediately flip readiness to 503, disable keep-alives, advise ZT SDK
	// peers, and keep serving in-flight connections for DrainDelay before
	// closing listeners.
	planeCtx, cancelPlanes := context.WithCancel(context.Background())
	defer cancelPlanes()

	web := configuredWeb(cfg)
	gate := NewReadinessGate(cfg.ZTEnabled)
	if web != nil {
		web.OnDrain(gate.MarkDraining)
	}

	sdkDrain := web.SDKDrain()
	var (
		fallbackSDKDrain     chan struct{}
		closeFallbackSDKOnce sync.Once
	)
	if cfg.ZTEnabled && sdkDrain == nil {
		fallbackSDKDrain = make(chan struct{})
		sdkDrain = fallbackSDKDrain
	}
	closeFallbackSDK := func() {
		if fallbackSDKDrain != nil {
			closeFallbackSDKOnce.Do(func() { close(fallbackSDKDrain) })
		}
	}

	var wg sync.WaitGroup
	errCh := make(chan error, 4)

	launch := func(name string, fn func(context.Context) error) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := fn(planeCtx); err != nil && planeCtx.Err() == nil {
				errCh <- fmt.Errorf("%s plane: %w", name, err)
				cancelPlanes()
			}
		}()
	}

	if cfg.ZTEnabled {
		launch("zt", func(c context.Context) error {
			return runZT(c, logger, sdkDrain, gate.ZTRouter())
		})
	}
	if cfg.StatusEnabled {
		launch("status", func(c context.Context) error {
			return RunStatus(c, cfg.StatusConfigPath, cfg.StatusListenAddr, logger)
		})
	}
	if cfg.IngressEnabled {
		launch("ingress", func(c context.Context) error {
			return runIngress(c, cfg.IngressArgs, logger, web, gate, BackendPolicyFromConfig(cfg))
		})
	}
	if cfg.EgressEnabled {
		launch("egress", func(c context.Context) error {
			return RunEgress(c, cfg.EgressArgs, logger)
		})
	}

	// Coordinate Drain-Before-Kill when the outer signal context cancels.
	go func() {
		select {
		case <-ctx.Done():
			// Immediately flip readiness (/readyz + /ping) to 503, disable
			// HTTP/1 keep-alives, and signal the embedded ZT router to advise
			// SDK peers before waiting out any remaining drain window.
			gate.MarkDraining()
			delay := remainingDrainDelay(cfg.DrainDelay, web)
			web.Begin()
			closeFallbackSDK()

			if delay > 0 {
				logger.Info("edge draining before closing listeners",
					"drain_delay", delay.String(),
					"configured_delay", cfg.DrainDelay.String(),
				)
				timer := time.NewTimer(delay)
				select {
				case <-timer.C:
				case <-planeCtx.Done():
					timer.Stop()
				}
			}
			cancelPlanes()
		case <-planeCtx.Done():
		}
	}()

	wg.Wait()
	close(errCh)
	for err := range errCh {
		if err != nil {
			return err
		}
	}
	return nil
}

// remainingDrainDelay computes how much of drainDelay still needs to be held
// on SIGTERM. If edge-prestop already began draining earlier, elapsed drain
// time is credited so SIGTERM does not double-sleep past the termination grace
// period while still guaranteeing at least drainDelay of 503-unready serving.
func remainingDrainDelay(drainDelay time.Duration, web *drain.Web) time.Duration {
	if drainDelay <= 0 {
		return 0
	}
	if web == nil {
		return drainDelay
	}
	started := web.DrainedAt()
	if started.IsZero() {
		return drainDelay
	}
	elapsed := time.Since(started)
	if elapsed >= drainDelay {
		return 0
	}
	return drainDelay - elapsed
}

func configuredWeb(cfg Config) *drain.Web {
	if !cfg.IngressEnabled || !envBool("EDGE_WEB_DRAIN_ENABLED", true) {
		return nil
	}
	return drain.NewWeb(cfg.ZTEnabled)
}
