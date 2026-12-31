package edge

import (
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
