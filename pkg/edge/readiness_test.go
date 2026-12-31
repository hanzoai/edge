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
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"hanzo.ai/edge/internal/drain"
	"hanzo.ai/ingress/pkg/config/dynamic"
	"hanzo.ai/ingress/pkg/ping"
)

type fakeZTRouterInspector struct {
	shutdown         atomic.Bool
	forwarder        atomic.Bool
	listeners        atomic.Bool
	activeController atomic.Bool
	mu               sync.Mutex
	linksErr         error
}

func (f *fakeZTRouterInspector) IsShutdown() bool          { return f.shutdown.Load() }
func (f *fakeZTRouterInspector) HasForwarder() bool        { return f.forwarder.Load() }
func (f *fakeZTRouterInspector) HasEdgeListeners() bool    { return f.listeners.Load() }
func (f *fakeZTRouterInspector) HasActiveController() bool { return f.activeController.Load() }
func (f *fakeZTRouterInspector) RequiredLinksSatisfied(_ context.Context) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.linksErr
}
func (f *fakeZTRouterInspector) setLinksErr(err error) {
	f.mu.Lock()
	f.linksErr = err
	f.mu.Unlock()
}

func probeStatus(t *testing.T, client *http.Client, url string) (int, []byte) {
	t.Helper()
	resp, err := client.Get(url)
	if err != nil {
		t.Fatalf("GET %s failed: %v", url, err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read %s body failed: %v", url, err)
	}
	return resp.StatusCode, body
}

func TestTrueStartupReadinessAndDraining_Race(t *testing.T) {
	ph := &ping.Handler{}
	ph.SetDefaults()
	ph.SetReadinessCacheTTL(0) // evaluate every transition immediately

	gate := NewReadinessGate(true)
	gate.SetRequireDynamicRoutes(true)
	gate.AttachPing(ph)

	web := drain.NewWeb(true)
	web.OnDrain(ph.MarkDraining)
	web.OnDrain(gate.MarkDraining)

	slowStarted := make(chan struct{})
	slowRelease := make(chan struct{})

	app := http.HandlerFunc(func(rw http.ResponseWriter, req *http.Request) {
		if req.URL.Path == "/slow" {
			close(slowStarted)
			<-slowRelease
		}
		rw.WriteHeader(http.StatusOK)
		_, _ = rw.Write([]byte("served"))
	})

	srv := httptest.NewServer(web.Wrap(gate.WrapProbeHandler(app)))
	defer srv.Close()
	client := &http.Client{Timeout: 3 * time.Second}

	// 1. Cold start: /ping, /healthz, /livez MUST be 200 (pure liveness); ONLY /readyz MUST be 503.
	if code, _ := probeStatus(t, client, srv.URL+"/ping"); code != http.StatusOK {
		t.Fatalf("cold-start /ping = %d, want 200 (pure liveness)", code)
	}
	if code, _ := probeStatus(t, client, srv.URL+"/healthz"); code != http.StatusOK {
		t.Fatalf("cold-start /healthz = %d, want 200", code)
	}
	if code, _ := probeStatus(t, client, srv.URL+"/livez"); code != http.StatusOK {
		t.Fatalf("cold-start /livez = %d, want 200", code)
	}
	code, body := probeStatus(t, client, srv.URL+"/readyz")
	if code != http.StatusServiceUnavailable {
		t.Fatalf("cold-start /readyz = %d (%s), want 503", code, body)
	}
	var rr ping.ReadinessResponse
	if err := json.Unmarshal(body, &rr); err != nil {
		t.Fatalf("unmarshal /readyz: %v (%s)", err, body)
	}
	if rr.Checks[RoutesReadyCheckName].Status != "unready" || rr.Checks[ping.ZTRouterCheckName].Status != "unready" {
		t.Fatalf("expected both ingress_routes and zt_router unready at cold start, got %+v", rr.Checks)
	}

	// 2. Internal-only config switch must NOT satisfy requireDynamic=true.
	gate.MarkRoutesSwitched(dynamic.Configuration{
		HTTP: &dynamic.HTTPConfiguration{
			Routers: map[string]*dynamic.Router{
				"ping@internal": {Service: "ping@internal"},
			},
		},
	})
	if code, _ := probeStatus(t, client, srv.URL+"/readyz"); code != http.StatusServiceUnavailable {
		t.Fatalf("internal-only routes should still be 503, got %d", code)
	}

	// 3. Dynamic routes loaded, ZT router still missing -> still 503.
	gate.MarkRoutesSwitched(dynamic.Configuration{
		HTTP: &dynamic.HTTPConfiguration{
			Routers: map[string]*dynamic.Router{
				"mpc@file": {Service: "mpc@file"},
			},
		},
	})
	code, body = probeStatus(t, client, srv.URL+"/readyz")
	if code != http.StatusServiceUnavailable {
		t.Fatalf("routes loaded without ZT router should be 503, got %d (%s)", code, body)
	}
	if err := json.Unmarshal(body, &rr); err != nil {
		t.Fatalf("unmarshal /readyz: %v", err)
	}
	if rr.Checks[RoutesReadyCheckName].Status != "ready" || rr.Checks[ping.ZTRouterCheckName].Status != "unready" {
		t.Fatalf("expected ingress_routes=ready and zt_router=unready, got %+v", rr.Checks)
	}
	if code, _ := probeStatus(t, client, srv.URL+"/ping"); code != http.StatusOK {
		t.Fatalf("routes loaded without ZT router: /ping = %d, want 200 (pure liveness)", code)
	}

	// 4. Attach embedded ZT router and step through forwarder -> listeners -> controller -> links.
	fakeZT := &fakeZTRouterInspector{}
	fakeZT.setLinksErr(errors.New("0 active links"))
	gate.ZTRouter().setInspector(fakeZT)

	if code, _ := probeStatus(t, client, srv.URL+"/readyz"); code != http.StatusServiceUnavailable {
		t.Fatalf("ZT router without forwarder should be 503, got %d", code)
	}
	fakeZT.forwarder.Store(true)
	if code, _ := probeStatus(t, client, srv.URL+"/readyz"); code != http.StatusServiceUnavailable {
		t.Fatalf("ZT router without edge listeners should be 503, got %d", code)
	}
	fakeZT.listeners.Store(true)
	if code, _ := probeStatus(t, client, srv.URL+"/readyz"); code != http.StatusServiceUnavailable {
		t.Fatalf("ZT router without controller channel should be 503, got %d", code)
	}
	fakeZT.activeController.Store(true)
	if code, _ := probeStatus(t, client, srv.URL+"/readyz"); code != http.StatusServiceUnavailable {
		t.Fatalf("ZT router without required links should be 503, got %d", code)
	}

	// 5. All ZT planes + routes ready -> /readyz=200, /ping=200, /healthz=200.
	fakeZT.setLinksErr(nil)
	if code, body := probeStatus(t, client, srv.URL+"/readyz"); code != http.StatusOK {
		t.Fatalf("fully ready /readyz = %d (%s), want 200", code, body)
	}
	if code, _ := probeStatus(t, client, srv.URL+"/ping"); code != http.StatusOK {
		t.Fatalf("fully ready /ping = %d, want 200", code)
	}
	if code, _ := probeStatus(t, client, srv.URL+"/healthz"); code != http.StatusOK {
		t.Fatalf("fully ready /healthz = %d, want 200", code)
	}

	// 6. Launch concurrent probe traffic + an in-flight /slow request, then trigger drain.
	slowDone := make(chan error, 1)
	go func() {
		resp, err := client.Get(srv.URL + "/slow")
		if err != nil {
			slowDone <- err
			return
		}
		defer resp.Body.Close()
		b, err := io.ReadAll(resp.Body)
		if err != nil {
			slowDone <- err
			return
		}
		if resp.StatusCode != http.StatusOK || string(b) != "served" {
			slowDone <- fmt.Errorf("unexpected /slow response: %d %q", resp.StatusCode, b)
			return
		}
		slowDone <- nil
	}()
	<-slowStarted

	var raceWG sync.WaitGroup
	stopProbes := make(chan struct{})
	for _, path := range []string{"/healthz", "/readyz", "/ping", "/app"} {
		p := path
		raceWG.Add(1)
		go func() {
			defer raceWG.Done()
			for {
				select {
				case <-stopProbes:
					return
				default:
					resp, err := client.Get(srv.URL + p)
					if err == nil {
						_, _ = io.Copy(io.Discard, resp.Body)
						_ = resp.Body.Close()
					}
				}
			}
		}()
	}

	// Trigger drain (as edge-prestop or SIGTERM does).
	web.Begin()

	// Immediately verify /readyz is 503 while /ping, /healthz, /livez remain 200 and SDKDrain closed.
	select {
	case <-web.SDKDrain():
	default:
		t.Fatal("expected SDKDrain closed immediately on drain")
	}
	if code, body := probeStatus(t, client, srv.URL+"/readyz"); code != http.StatusServiceUnavailable {
		t.Fatalf("draining /readyz = %d (%s), want 503", code, body)
	}
	if code, _ := probeStatus(t, client, srv.URL+"/ping"); code != http.StatusOK {
		t.Fatalf("draining /ping = %d, want 200 (pure liveness)", code)
	}
	if code, _ := probeStatus(t, client, srv.URL+"/healthz"); code != http.StatusOK {
		t.Fatalf("draining /healthz = %d, want 200", code)
	}
	if code, _ := probeStatus(t, client, srv.URL+"/livez"); code != http.StatusOK {
		t.Fatalf("draining /livez = %d, want 200", code)
	}

	// Release the in-flight request and prove it finishes cleanly during drain.
	close(slowRelease)
	if err := <-slowDone; err != nil {
		t.Fatalf("in-flight request failed during drain: %v", err)
	}

	close(stopProbes)
	raceWG.Wait()
}

func TestRunDrainBeforeKill_ServesInFlightDuringDrainWindow(t *testing.T) {
	// Real backend serving both fast, probe-named customer paths, and slow requests.
	slowStarted := make(chan struct{})
	slowRelease := make(chan struct{})
	upstream := httptest.NewServer(http.HandlerFunc(func(rw http.ResponseWriter, req *http.Request) {
		if req.URL.Path == "/inflight" {
			close(slowStarted)
			<-slowRelease
		}
		rw.WriteHeader(http.StatusOK)
		_, _ = rw.Write([]byte("backend-ok:" + req.URL.Path))
	}))
	defer upstream.Close()

	// Allocate separate ephemeral ports for public web entrypoint and dedicated ping entrypoint.
	webLn, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("allocating web port: %v", err)
	}
	webAddr := webLn.Addr().String()
	_ = webLn.Close()

	pingLn, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("allocating ping port: %v", err)
	}
	pingAddr := pingLn.Addr().String()
	_ = pingLn.Close()

	dir := t.TempDir()
	dynPath := filepath.Join(dir, "dynamic.yaml")
	dynYAML := fmt.Sprintf(`http:
  routers:
    app:
      entryPoints: ["web"]
      rule: "PathPrefix(\x60/\x60)"
      service: app-svc
  services:
    app-svc:
      loadBalancer:
        servers:
          - url: %q
`, upstream.URL)
	if err := os.WriteFile(dynPath, []byte(dynYAML), 0o600); err != nil {
		t.Fatalf("write dynamic.yaml: %v", err)
	}

	staticPath := filepath.Join(dir, "ingress.yaml")
	staticYAML := fmt.Sprintf(`entryPoints:
  web:
    address: %q
  ping:
    address: %q
ping:
  entryPoint: ping
providers:
  file:
    filename: %q
    watch: false
log:
  level: ERROR
`, webAddr, pingAddr, dynPath)
	if err := os.WriteFile(staticPath, []byte(staticYAML), 0o600); err != nil {
		t.Fatalf("write ingress.yaml: %v", err)
	}

	t.Setenv("EDGE_WEB_DRAIN_ENABLED", "true")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	const drainWindow = 300 * time.Millisecond
	done := make(chan error, 1)
	go func() {
		done <- Run(ctx, Config{
			IngressEnabled: true,
			IngressArgs:    []string{"--configFile=" + staticPath},
			StrictZT:       true,
			RequirePQ:      false, // loopback httptest upstream
			DrainDelay:     drainWindow,
		}, slog.New(slog.NewTextHandler(io.Discard, nil)))
	}()

	tr := &http.Transport{}
	defer tr.CloseIdleConnections()
	client := &http.Client{Timeout: 3 * time.Second, Transport: tr}
	webURL := "http://" + webAddr
	pingURL := "http://" + pingAddr

	// Wait until /readyz on dedicated ping entrypoint returns 200 (dynamic routes switched).
	deadline := time.Now().Add(10 * time.Second)
	for {
		resp, err := client.Get(pingURL + "/readyz")
		if err == nil && resp.StatusCode == http.StatusOK {
			_ = resp.Body.Close()
			break
		}
		if resp != nil {
			_ = resp.Body.Close()
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for live ingress /readyz=200 on %s", pingURL)
		}
		time.Sleep(50 * time.Millisecond)
	}

	// Dedicated ping entrypoint serves liveness + readiness probes.
	if code, _ := probeStatus(t, client, pingURL+"/ping"); code != http.StatusOK {
		t.Fatalf("live ping /ping = %d, want 200", code)
	}
	if code, _ := probeStatus(t, client, pingURL+"/healthz"); code != http.StatusOK {
		t.Fatalf("live ping /healthz = %d, want 200", code)
	}

	// Public web entrypoint MUST NOT hijack customer /readyz, /healthz, /livez, or /ping paths!
	for _, customerPath := range []string{"/ok", "/readyz", "/healthz", "/livez", "/ping"} {
		want := "backend-ok:" + customerPath
		if code, body := probeStatus(t, client, webURL+customerPath); code != http.StatusOK || string(body) != want {
			t.Fatalf("public web %s = %d %q, want 200 %q (must pass through untouched to backend)", customerPath, code, body, want)
		}
	}

	// Start an in-flight proxied request BEFORE triggering SIGTERM (cancel).
	inflightErr := make(chan error, 1)
	go func() {
		resp, err := client.Get(webURL + "/inflight")
		if err != nil {
			inflightErr <- err
			return
		}
		defer resp.Body.Close()
		b, err := io.ReadAll(resp.Body)
		if err != nil {
			inflightErr <- err
			return
		}
		if resp.StatusCode != http.StatusOK || string(b) != "backend-ok:/inflight" {
			inflightErr <- fmt.Errorf("in-flight status=%d body=%q", resp.StatusCode, b)
			return
		}
		inflightErr <- nil
	}()
	<-slowStarted

	// Simulate SIGTERM!
	sigAt := time.Now()
	cancel()

	// ONLY /readyz on ping entrypoint MUST flip to 503 immediately while /ping & /healthz stay 200!
	readyFlipDeadline := time.Now().Add(200 * time.Millisecond)
	for {
		cReady, _ := probeStatus(t, client, pingURL+"/readyz")
		if cReady == http.StatusServiceUnavailable {
			break
		}
		if time.Now().After(readyFlipDeadline) {
			t.Fatalf("/readyz did not flip to 503 promptly on SIGTERM: got %d", cReady)
		}
		time.Sleep(10 * time.Millisecond)
	}
	if code, _ := probeStatus(t, client, pingURL+"/ping"); code != http.StatusOK {
		t.Fatalf("draining ping /ping = %d, want 200 (pure liveness)", code)
	}
	if code, _ := probeStatus(t, client, pingURL+"/healthz"); code != http.StatusOK {
		t.Fatalf("draining ping /healthz = %d, want 200", code)
	}

	// Requests arriving on public web during DrainDelay MUST still succeed cleanly (including customer /readyz!).
	if code, body := probeStatus(t, client, webURL+"/during-drain"); code != http.StatusOK || string(body) != "backend-ok:/during-drain" {
		t.Fatalf("request during drain window failed: %d %q", code, body)
	}
	if code, body := probeStatus(t, client, webURL+"/readyz"); code != http.StatusOK || string(body) != "backend-ok:/readyz" {
		t.Fatalf("public web /readyz during drain = %d %q, want 200 backend-ok:/readyz (must not be hijacked)", code, body)
	}

	// Release the in-flight request mid-drain and verify zero drop.
	close(slowRelease)
	if err := <-inflightErr; err != nil {
		t.Fatalf("in-flight request dropped during SIGTERM drain: %v", err)
	}

	// Verify Run() held open for DrainDelay and then exited cleanly.
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("Run returned error on graceful drain shutdown: %v", err)
		}
		if elapsed := time.Since(sigAt); elapsed < drainWindow-30*time.Millisecond {
			t.Fatalf("Run shut down too early (%v < drainWindow %v)", elapsed, drainWindow)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("timed out waiting for Run to exit after DrainDelay")
	}
}
