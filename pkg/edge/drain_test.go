package edge

import "testing"

func TestLinkedWebRouterDrain(t *testing.T) {
	both := Config{IngressEnabled: true, ZTEnabled: true}
	t.Setenv("EDGE_WEB_DRAIN_ENABLED", "false")
	if w := configuredWeb(both); w != nil || w.SDKDrain() != nil {
		t.Fatal("drain enabled by default")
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
