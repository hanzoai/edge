package edge

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"strings"
	"testing"
	"time"

	"hanzo.ai/edge/internal/drain"
)

func TestLinkedWebRouterDrain(t *testing.T) {
	both := Config{IngressEnabled: true, ZTEnabled: true}

	// Default is enabled (EDGE_WEB_DRAIN_ENABLED unset -> true).
	t.Setenv("EDGE_WEB_DRAIN_ENABLED", "")
	wDefault := configuredWeb(both)
	if wDefault == nil || wDefault.SDKDrain() == nil {
		t.Fatal("expected web+router drain enabled by default")
	}
	select {
	case <-wDefault.SDKDrain():
		t.Fatal("premature router drain on default web")
	default:
	}

	// Explicit opt-out disables web drain cleanly.
	t.Setenv("EDGE_WEB_DRAIN_ENABLED", "false")
	if w := configuredWeb(both); w != nil || w.SDKDrain() != nil {
		t.Fatal("expected explicit EDGE_WEB_DRAIN_ENABLED=false to disable drain")
	}

	t.Setenv("EDGE_WEB_DRAIN_ENABLED", "true")
	if w := configuredWeb(Config{ZTEnabled: true}); w != nil || w.SDKDrain() != nil {
		t.Fatal("router-only process installed drain")
	}
	if w := configuredWeb(Config{IngressEnabled: true}); w == nil || w.SDKDrain() != nil {
		t.Fatal("standalone web lifecycle changed")
	}
	w := configuredWeb(both)
	if w.SDKDrain() == nil || w.SDKDrain() == configuredWeb(both).SDKDrain() {
		t.Fatal("missing private router signal")
	}
	select {
	case <-w.SDKDrain():
		t.Fatal("premature router drain")
	default:
	}
}

func TestDrainDelayConfigAndRemaining(t *testing.T) {
	t.Setenv("EDGE_INGRESS_ENABLED", "true")
	t.Setenv("EDGE_DRAIN_DELAY", "")
	cfg, err := ConfigFromEnv(nil)
	if err != nil {
		t.Fatalf("ConfigFromEnv default DrainDelay failed: %v", err)
	}
	if DefaultDrainDelay != 15*time.Second {
		t.Fatalf("expected DefaultDrainDelay=15s, got %v", DefaultDrainDelay)
	}
	if cfg.DrainDelay != DefaultDrainDelay {
		t.Fatalf("expected default DrainDelay=%v, got %v", DefaultDrainDelay, cfg.DrainDelay)
	}

	t.Setenv("EDGE_DRAIN_DELAY", "250ms")
	cfg, err = ConfigFromEnv(nil)
	if err != nil || cfg.DrainDelay != 250*time.Millisecond {
		t.Fatalf("expected DrainDelay=250ms, got %v err=%v", cfg.DrainDelay, err)
	}

	t.Setenv("EDGE_DRAIN_DELAY", "0s")
	cfg, err = ConfigFromEnv(nil)
	if err != nil || cfg.DrainDelay != 0 {
		t.Fatalf("expected DrainDelay=0s, got %v err=%v", cfg.DrainDelay, err)
	}

	t.Setenv("EDGE_DRAIN_DELAY", "-1s")
	if _, err := ConfigFromEnv(nil); err == nil {
		t.Fatal("expected error for negative EDGE_DRAIN_DELAY")
	}

	t.Setenv("EDGE_DRAIN_DELAY", "bogus")
	if _, err := ConfigFromEnv(nil); err == nil {
		t.Fatal("expected error for invalid EDGE_DRAIN_DELAY")
	}

	if err := (Config{IngressEnabled: true, DrainDelay: -time.Second}).Validate(); err == nil {
		t.Fatal("expected Validate() to reject negative DrainDelay")
	}

	// Fresh web (not yet drained via preStop) returns full DrainDelay.
	w := drain.NewWeb(true)
	if got := remainingDrainDelay(200*time.Millisecond, w); got != 200*time.Millisecond {
		t.Fatalf("expected full 200ms before drain, got %v", got)
	}

	// Once preStop triggers Begin(), elapsed drain time is credited.
	w.Begin()
	time.Sleep(40 * time.Millisecond)
	rem := remainingDrainDelay(200*time.Millisecond, w)
	if rem <= 0 || rem >= 180*time.Millisecond {
		t.Fatalf("expected credited remaining delay in (0, 180ms), got %v", rem)
	}

	// If preStop already held longer than DrainDelay, remaining is 0.
	if rem := remainingDrainDelay(10*time.Millisecond, w); rem != 0 {
		t.Fatalf("expected 0 remaining delay when elapsed >= drainDelay, got %v", rem)
	}
}

func TestDrainTimeoutConfig(t *testing.T) {
	t.Setenv("EDGE_INGRESS_ENABLED", "true")
	t.Setenv(EnvDrainTimeout, "")
	cfg, err := ConfigFromEnv(nil)
	if err != nil {
		t.Fatalf("ConfigFromEnv default DrainTimeout failed: %v", err)
	}
	if DefaultDrainTimeout != 45*time.Second {
		t.Fatalf("expected DefaultDrainTimeout=45s, got %v", DefaultDrainTimeout)
	}
	if cfg.DrainTimeout != DefaultDrainTimeout {
		t.Fatalf("expected default DrainTimeout=%v, got %v", DefaultDrainTimeout, cfg.DrainTimeout)
	}

	t.Setenv(EnvDrainTimeout, "30s")
	cfg, err = ConfigFromEnv(nil)
	if err != nil || cfg.DrainTimeout != 30*time.Second {
		t.Fatalf("expected DrainTimeout=30s, got %v err=%v", cfg.DrainTimeout, err)
	}

	for _, bad := range []string{"0s", "-1s", "bogus"} {
		t.Setenv(EnvDrainTimeout, bad)
		if _, err := ConfigFromEnv(nil); err == nil {
			t.Fatalf("expected error for %s=%q", EnvDrainTimeout, bad)
		}
	}

	if err := (Config{IngressEnabled: true, DrainTimeout: -time.Second}).Validate(); err == nil {
		t.Fatal("expected Validate() to reject negative DrainTimeout")
	}
	if got := effectiveDrainTimeout(0); got != DefaultDrainTimeout {
		t.Fatalf("expected effectiveDrainTimeout(0)=%v, got %v", DefaultDrainTimeout, got)
	}
}

func TestTwoStageShutdownDrainsTrafficBeforeInfra(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	logger := slog.New(slog.NewTextHandler(io.Discard, nil))
	web := drain.NewWeb(true)
	gate := NewReadinessGate(true)

	ingressStarted := make(chan struct{})
	egressStarted := make(chan struct{})
	ztStarted := make(chan struct{})
	statusStarted := make(chan struct{})

	ingressCanceled := make(chan struct{})
	egressCanceled := make(chan struct{})
	ztCanceled := make(chan struct{})
	statusCanceled := make(chan struct{})

	releaseIngress := make(chan struct{})
	releaseEgress := make(chan struct{})

	done := make(chan error, 1)
	go func() {
		done <- runTwoStage(ctx, Config{
			IngressEnabled: true,
			EgressEnabled:  true,
			ZTEnabled:      true,
			StatusEnabled:  true,
			DrainDelay:     0,
			DrainTimeout:   5 * time.Second,
		}, logger, web, gate, nil, planeRunners{
			zt: func(c context.Context) error {
				close(ztStarted)
				<-c.Done()
				close(ztCanceled)
				return nil
			},
			status: func(c context.Context) error {
				close(statusStarted)
				<-c.Done()
				close(statusCanceled)
				return nil
			},
			ingress: func(c context.Context) error {
				close(ingressStarted)
				<-c.Done()
				close(ingressCanceled)
				<-releaseIngress
				return nil
			},
			egress: func(c context.Context) error {
				close(egressStarted)
				<-c.Done()
				close(egressCanceled)
				<-releaseEgress
				return nil
			},
		})
	}()

	<-ingressStarted
	<-egressStarted
	<-ztStarted
	<-statusStarted

	// Trigger SIGTERM/ctx cancel.
	cancel()

	// Stage 1: ingress and egress must both receive cancel immediately.
	select {
	case <-ingressCanceled:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for ingress cancel")
	}
	select {
	case <-egressCanceled:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for egress cancel")
	}

	if !gate.IsDraining() || !web.Draining() {
		t.Fatal("expected gate and web draining immediately on SIGTERM")
	}
	select {
	case <-web.SDKDrain():
	default:
		t.Fatal("expected SDKDrain closed immediately on SIGTERM")
	}

	// While ingress and egress are still draining, zt and status MUST stay up.
	select {
	case <-ztCanceled:
		t.Fatal("zt canceled prematurely while ingress and egress were still draining")
	case <-statusCanceled:
		t.Fatal("status canceled prematurely while ingress and egress were still draining")
	case <-time.After(50 * time.Millisecond):
	}

	// Finish ingress only; egress is still draining so zt/status must stay up.
	close(releaseIngress)
	select {
	case <-ztCanceled:
		t.Fatal("zt canceled prematurely while egress was still draining")
	case <-statusCanceled:
		t.Fatal("status canceled prematurely while egress was still draining")
	case <-time.After(50 * time.Millisecond):
	}

	// Finish egress; Stage 2 must now cancel both status and zt cleanly.
	close(releaseEgress)
	select {
	case <-ztCanceled:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for zt Stage 2 cancel")
	}
	select {
	case <-statusCanceled:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for status Stage 2 cancel")
	}
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("runTwoStage returned unexpected error: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for runTwoStage to return")
	}
}

func TestTwoStageShutdownDrainCeilingUnblocksInfra(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	logger := slog.New(slog.NewTextHandler(io.Discard, nil))
	web := drain.NewWeb(true)
	gate := NewReadinessGate(true)

	ingressStarted := make(chan struct{})
	ztStarted := make(chan struct{})
	ztCanceled := make(chan struct{})
	releaseStuckIngress := make(chan struct{})
	defer close(releaseStuckIngress)

	done := make(chan error, 1)
	go func() {
		done <- runTwoStage(ctx, Config{
			IngressEnabled: true,
			ZTEnabled:      true,
			DrainDelay:     0,
			DrainTimeout:   80 * time.Millisecond,
		}, logger, web, gate, nil, planeRunners{
			zt: func(c context.Context) error {
				close(ztStarted)
				<-c.Done()
				close(ztCanceled)
				return nil
			},
			ingress: func(c context.Context) error {
				close(ingressStarted)
				<-c.Done()
				<-releaseStuckIngress
				return nil
			},
		})
	}()

	<-ingressStarted
	<-ztStarted
	cancel()

	// Stage 2 must fire once the 80ms ceiling expires even though ingress is stuck.
	select {
	case <-ztCanceled:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for Stage 2 zt cancel after DrainTimeout ceiling")
	}
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("runTwoStage returned unexpected error: %v", err)
		}
	case <-time.After(6 * time.Second):
		t.Fatal("timed out waiting for runTwoStage to return after ceiling")
	}
}

func TestTwoStageShutdownFatalPlaneSkipsDrainDelay(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	logger := slog.New(slog.NewTextHandler(io.Discard, nil))
	web := drain.NewWeb(true)
	gate := NewReadinessGate(true)

	ingressCanceled := make(chan struct{})
	statusCanceled := make(chan struct{})
	releaseIngress := make(chan struct{})
	ztErr := errors.New("zt controller crashed")

	start := time.Now()
	done := make(chan error, 1)
	go func() {
		done <- runTwoStage(ctx, Config{
			IngressEnabled: true,
			StatusEnabled:  true,
			ZTEnabled:      true,
			DrainDelay:     5 * time.Second,
			DrainTimeout:   2 * time.Second,
		}, logger, web, gate, nil, planeRunners{
			zt: func(_ context.Context) error {
				return ztErr
			},
			status: func(c context.Context) error {
				<-c.Done()
				close(statusCanceled)
				return nil
			},
			ingress: func(c context.Context) error {
				<-c.Done()
				close(ingressCanceled)
				<-releaseIngress
				return nil
			},
		})
	}()

	// Fatal error must abort DrainDelay immediately and start Stage 1.
	select {
	case <-ingressCanceled:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for ingress cancel on fatal zt error")
	}
	if time.Since(start) >= 2*time.Second {
		t.Fatalf("expected DrainDelay to be skipped on fatal error, took %v", time.Since(start))
	}

	// Status stays up until ingress finishes draining.
	select {
	case <-statusCanceled:
		t.Fatal("status canceled before ingress finished draining")
	case <-time.After(40 * time.Millisecond):
	}

	close(releaseIngress)
	select {
	case <-statusCanceled:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for status cancel after ingress drained")
	}

	select {
	case err := <-done:
		if err == nil || !strings.Contains(err.Error(), "zt plane") || !errors.Is(err, ztErr) {
			t.Fatalf("expected wrapped zt plane error, got %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for runTwoStage to return")
	}
}
