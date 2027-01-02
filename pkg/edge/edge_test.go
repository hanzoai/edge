package edge

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestValidateLoopbackAddr(t *testing.T) {
	valid := []string{"127.0.0.1:8096", "[::1]:8096", "localhost:8096"}
	for _, a := range valid {
		if err := ValidateLoopbackAddr(a); err != nil {
			t.Errorf("ValidateLoopbackAddr(%q) unexpected error: %v", a, err)
		}
	}
	invalid := []string{"0.0.0.0:8096", ":8096", "198.51.100.19:8096", "hanzo-status.hanzo.svc.cluster.local:8095", "not-a-hostport"}
	for _, a := range invalid {
		if err := ValidateLoopbackAddr(a); err == nil {
			t.Errorf("ValidateLoopbackAddr(%q) expected error, got nil", a)
		}
	}
}

func TestValidateZTBackendURL(t *testing.T) {
	valid := []string{
		"http://127.0.0.1:8096",
		"http://localhost:8787",
		"zap+pq://cloud.zt:9653",
		"http://s3-http.zt:9005",
		"zt://edge.zt:8787",
	}
	for _, u := range valid {
		if err := ValidateZTBackendURL(u); err != nil {
			t.Errorf("ValidateZTBackendURL(%q) unexpected error: %v", u, err)
		}
	}
	invalid := []string{
		"http://198.51.100.19:8095",
		"http://192.168.1.10:8080",
		"http://cloud.hanzo.svc.cluster.local:8000",
		"http://hanzo-status.hanzo.svc.cluster.local:8095",
		"https://example.com",
		"://bad",
	}
	for _, u := range invalid {
		if err := ValidateZTBackendURL(u); err == nil {
			t.Errorf("ValidateZTBackendURL(%q) expected error, got nil", u)
		}
	}
}

func TestConfigValidation(t *testing.T) {
	if err := (Config{}).Validate(); err == nil {
		t.Fatal("expected error when no planes enabled")
	}
	if err := (Config{StatusEnabled: true, StatusListenAddr: "127.0.0.1:8096"}).Validate(); err == nil {
		t.Fatal("expected error when status enabled without config path")
	}
	if err := (Config{StatusEnabled: true, StatusConfigPath: "/tmp/status.yaml", StatusListenAddr: "0.0.0.0:8096"}).Validate(); err == nil {
		t.Fatal("expected error when status listen addr is non-loopback")
	}
	if err := (Config{StatusEnabled: true, StatusConfigPath: "/tmp/status.yaml", StatusListenAddr: "127.0.0.1:8096"}).Validate(); err != nil {
		t.Fatalf("unexpected error for valid loopback status config: %v", err)
	}
	if err := (Config{ZTEnabled: true}).Validate(); err == nil {
		t.Fatal("expected error when zt enabled without ZT_HOME")
	}
	if err := (Config{ZTEnabled: true, ZTHome: "/tmp/zt-data"}).Validate(); err != nil {
		t.Fatalf("unexpected error for valid zt config: %v", err)
	}
	if err := (Config{
		IngressEnabled:   true,
		StatusEnabled:    true,
		StatusConfigPath: "/tmp/status.yaml",
		StatusListenAddr: "127.0.0.1:8096",
		EgressEnabled:    true,
		ZTEnabled:        true,
		ZTHome:           "/tmp/zt-data",
		StrictZT:         true,
	}).Validate(); err != nil {
		t.Fatalf("unexpected error for valid 4-plane config: %v", err)
	}
}

func TestConfigFromEnvFourPlanes(t *testing.T) {
	t.Setenv("EDGE_INGRESS_ENABLED", "true")
	t.Setenv("EDGE_STATUS_ENABLED", "true")
	t.Setenv("EDGE_STATUS_CONFIG", "/tmp/status.yaml")
	t.Setenv("EDGE_STATUS_LISTEN", "127.0.0.1:8096")
	t.Setenv("EDGE_EGRESS_ENABLED", "true")
	t.Setenv("EDGE_ZT_ENABLED", "true")
	t.Setenv("ZT_HOME", "/tmp/zt-data")

	cfg, err := ConfigFromEnv([]string{"--configFile=/etc/hanzo-ingress/ingress.yaml"})
	if err != nil {
		t.Fatalf("ConfigFromEnv 4-plane failed: %v", err)
	}
	if !cfg.IngressEnabled || !cfg.StatusEnabled || !cfg.EgressEnabled || !cfg.ZTEnabled {
		t.Fatalf("expected all 4 planes enabled, got %+v", cfg)
	}
	if cfg.ZTHome != "/tmp/zt-data" {
		t.Fatalf("expected ZTHome=/tmp/zt-data, got %q", cfg.ZTHome)
	}
}

func TestZTRuntimeInitAndFailClosedEnv(t *testing.T) {
	// Idempotent runtime init (registers transport parsers & build info).
	initZTRuntime()
	initZTRuntime()

	t.Setenv("ZT_HOME", "")
	if err := RunZT(context.Background(), slog.New(slog.NewTextHandler(io.Discard, nil))); err == nil {
		t.Fatal("expected RunZT to fail closed when ZT_HOME is unset")
	}

	t.Setenv("ZT_HOME", t.TempDir())
	t.Setenv("ZT_CTRL_ADVERTISED_ADDRESS", "")
	if err := RunZT(context.Background(), slog.New(slog.NewTextHandler(io.Discard, nil))); err == nil {
		t.Fatal("expected RunZT to fail closed when ZT_CTRL_ADVERTISED_ADDRESS is unset")
	}
}

func TestStatusRetry(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	runs := 0
	retry(ctx, slog.New(slog.NewTextHandler(io.Discard, nil)), time.Millisecond, func(context.Context) error {
		runs++
		if runs == 3 {
			cancel()
		}
		return errors.New("store unreachable")
	})
	if runs != 3 {
		t.Fatalf("runs = %d, want 3", runs)
	}
}

func TestRunStatusInProcess(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer upstream.Close()

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("allocating free port: %v", err)
	}
	addr := ln.Addr().String()
	_ = ln.Close()

	cfgPath := filepath.Join(t.TempDir(), "config.yaml")
	yamlBody := fmt.Sprintf(`concurrency: 2
ui:
  title: "Hanzo Status"
  header: "Status"
  brand: hanzo
  link: "https://hanzo.ai"
  dark-mode: true
endpoints:
  - name: "api.hanzo.ai"
    group: "Core API"
    url: "%s"
    interval: 200ms
    conditions:
      - "[STATUS] == 200"
`, upstream.URL)
	if err := os.WriteFile(cfgPath, []byte(yamlBody), 0o600); err != nil {
		t.Fatalf("writing config: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	logger := slog.New(slog.NewTextHandler(io.Discard, nil))
	done := make(chan error, 1)
	go func() {
		done <- Run(ctx, Config{
			StatusEnabled:    true,
			StatusConfigPath: cfgPath,
			StatusListenAddr: addr,
			StrictZT:         true,
		}, logger)
	}()

	client := &http.Client{Timeout: 2 * time.Second}
	baseURL := "http://" + addr

	// Wait for /health -> 200 {"status":"UP"}
	deadline := time.Now().Add(10 * time.Second)
	for {
		resp, err := client.Get(baseURL + "/health")
		if err == nil && resp.StatusCode == http.StatusOK {
			_ = resp.Body.Close()
			break
		}
		if resp != nil {
			_ = resp.Body.Close()
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for embedded hanzo.ai/status /health on %s", baseURL)
		}
		time.Sleep(100 * time.Millisecond)
	}

	// Verify /v1/status/endpoints/statuses returns real probe results from upstream hanzo.ai/status.
	var statuses []struct {
		Name    string `json:"name"`
		Group   string `json:"group"`
		Key     string `json:"key"`
		Results []struct {
			Success bool `json:"success"`
			Status  int  `json:"status"`
		} `json:"results"`
	}
	deadline = time.Now().Add(10 * time.Second)
	for {
		resp, err := client.Get(baseURL + "/v1/status/endpoints/statuses")
		if err == nil && resp.StatusCode == http.StatusOK {
			body, _ := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if err := json.Unmarshal(body, &statuses); err == nil && len(statuses) == 1 && len(statuses[0].Results) > 0 {
				break
			}
		} else if resp != nil {
			_ = resp.Body.Close()
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for probe results in /v1/status/endpoints/statuses")
		}
		time.Sleep(150 * time.Millisecond)
	}
	if statuses[0].Key != "core-api_api-hanzo-ai" || !statuses[0].Results[len(statuses[0].Results)-1].Success {
		t.Fatalf("unexpected status result: %+v", statuses[0])
	}

	// Verify SPA / returns Hanzo Status HTML.
	resp, err := client.Get(baseURL + "/")
	if err != nil {
		t.Fatalf("GET /: %v", err)
	}
	htmlBody, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(htmlBody), "Hanzo Status") {
		t.Fatalf("unexpected / response: status=%d", resp.StatusCode)
	}

	// Verify clean graceful shutdown.
	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("Run returned error on cancel: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("timed out waiting for graceful shutdown")
	}
}
