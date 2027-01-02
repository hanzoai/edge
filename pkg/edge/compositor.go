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

type planeRunners struct {
	zt      func(context.Context) error
	status  func(context.Context) error
	ingress func(context.Context) error
	egress  func(context.Context) error
}

// Run starts all configured orthogonal Hanzo edge planes concurrently and
// coordinates two-stage zero-downtime drain-before-kill shutdown on context
// cancellation or fatal plane failure:
//
//   - Stage 0: flip /readyz to 503, disable HTTP/1 keep-alives, advise ZT SDK
//     peers, and hold any remaining DrainDelay propagation window.
//   - Stage 1: cancel traffic planes (ingress, egress) first while zt and
//     status remain online so in-flight HTTP/2, WebSocket, git/OCI, and
//     Pure-PQ ZAP streams drain cleanly over *.zt and loopback backends,
//     bounded by DrainTimeout (default 45s).
//   - Stage 2: only after ingress and egress exit (or hit DrainTimeout),
//     cancel status and zt and wait for clean teardown.
func Run(ctx context.Context, cfg Config, logger *slog.Logger) error {
	if err := cfg.Validate(); err != nil {
		return err
	}
	if logger == nil {
		logger = slog.Default()
	}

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

	var runners planeRunners
	if cfg.ZTEnabled {
		runners.zt = func(c context.Context) error {
			return runZT(c, logger, sdkDrain, gate.ZTRouter())
		}
	}
	if cfg.StatusEnabled {
		// The status page must not stop the edge: retry instead of failing.
		runners.status = func(c context.Context) error {
			retry(c, logger, statusRetry, func(c context.Context) error {
				return RunStatus(c, cfg.StatusConfigPath, cfg.StatusListenAddr, logger)
			})
			return nil
		}
	}
	if cfg.IngressEnabled {
		runners.ingress = func(c context.Context) error {
			return runIngress(c, cfg.IngressArgs, logger, web, gate, BackendPolicyFromConfig(cfg))
		}
	}
	if cfg.EgressEnabled {
		runners.egress = func(c context.Context) error {
			return RunEgress(c, cfg.EgressArgs, logger)
		}
	}

	return runTwoStage(ctx, cfg, logger, web, gate, closeFallbackSDK, runners)
}

func runTwoStage(
	ctx context.Context,
	cfg Config,
	logger *slog.Logger,
	web *drain.Web,
	gate *ReadinessGate,
	closeFallbackSDK func(),
	runners planeRunners,
) error {
	if logger == nil {
		logger = slog.Default()
	}

	// Decouple traffic plane lifetimes (ingress, egress) from infrastructure
	// planes (zt, status) so SIGTERM drains in-flight streams before tearing
	// down the ZT overlay or local status backend.
	trafficCtx, cancelTraffic := context.WithCancel(context.Background())
	defer cancelTraffic()
	infraCtx, cancelInfra := context.WithCancel(context.Background())
	defer cancelInfra()

	var (
		trafficWG sync.WaitGroup
		infraWG   sync.WaitGroup
		fatalOnce sync.Once
	)
	fatalCh := make(chan struct{})
	triggerFatal := func() {
		fatalOnce.Do(func() { close(fatalCh) })
	}
	errCh := make(chan error, 4)

	launch := func(wg *sync.WaitGroup, planeCtx context.Context, name string, fn func(context.Context) error) {
		if fn == nil {
			return
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := fn(planeCtx); err != nil && planeCtx.Err() == nil {
				errCh <- fmt.Errorf("%s plane: %w", name, err)
				triggerFatal()
			}
		}()
	}

	launch(&infraWG, infraCtx, "zt", runners.zt)
	launch(&infraWG, infraCtx, "status", runners.status)
	launch(&trafficWG, trafficCtx, "ingress", runners.ingress)
	launch(&trafficWG, trafficCtx, "egress", runners.egress)

	trafficDone := make(chan struct{})
	if runners.ingress != nil || runners.egress != nil {
		go func() {
			trafficWG.Wait()
			close(trafficDone)
		}()
	} else {
		close(trafficDone)
	}

	infraDone := make(chan struct{})
	if runners.zt != nil || runners.status != nil {
		go func() {
			infraWG.Wait()
			close(infraDone)
		}()
	} else {
		close(infraDone)
	}

	allDone := make(chan struct{})
	go func() {
		<-trafficDone
		<-infraDone
		close(allDone)
	}()

	select {
	case <-ctx.Done():
		// Immediately flip /readyz to 503, disable HTTP/1 keep-alives, and
		// signal the embedded ZT router to advise SDK peers before waiting
		// out any remaining drain propagation window.
		gate.MarkDraining()
		delay := remainingDrainDelay(cfg.DrainDelay, web)
		web.Begin()
		if closeFallbackSDK != nil {
			closeFallbackSDK()
		}

		if delay > 0 {
			logger.Info("edge draining before closing listeners",
				"drain_delay", delay.String(),
				"configured_delay", cfg.DrainDelay.String(),
			)
			timer := time.NewTimer(delay)
			select {
			case <-timer.C:
			case <-fatalCh:
				timer.Stop()
			case <-allDone:
				timer.Stop()
			}
		}
	case <-fatalCh:
		gate.MarkDraining()
		web.Begin()
		if closeFallbackSDK != nil {
			closeFallbackSDK()
		}
	case <-allDone:
	}

	// Stage 1: Cancel ingress and egress first and wait for all in-flight
	// streams to finish draining while zt and status remain online.
	cancelTraffic()
	drainCeiling := effectiveDrainTimeout(cfg.DrainTimeout)
	select {
	case <-trafficDone:
	default:
		logger.Info("edge stage 1 shutdown: draining ingress and egress while zt and status stay up",
			"drain_timeout", drainCeiling.String(),
		)
		trafficTimer := time.NewTimer(drainCeiling)
		select {
		case <-trafficDone:
			trafficTimer.Stop()
		case <-trafficTimer.C:
			logger.Warn("edge stage 1 drain timeout reached; proceeding to zt and status shutdown",
				"drain_timeout", drainCeiling.String(),
			)
		}
	}

	// Stage 2: Only after ingress and egress finish draining (or timeout),
	// shut down status and zt cleanly.
	cancelInfra()
	<-infraDone

	// If a traffic plane exceeded Stage 1's drain ceiling, allow a brief
	// unwind window now that zt and status have closed without blocking exit.
	select {
	case <-trafficDone:
	default:
		grace := time.NewTimer(2 * time.Second)
		select {
		case <-trafficDone:
			grace.Stop()
		case <-grace.C:
			logger.Warn("edge traffic planes did not unwind after infrastructure shutdown")
		}
	}

	select {
	case err := <-errCh:
		return err
	default:
		return nil
	}
}

func effectiveDrainTimeout(d time.Duration) time.Duration {
	if d <= 0 {
		return DefaultDrainTimeout
	}
	return d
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
