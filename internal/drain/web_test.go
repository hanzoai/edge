package drain

import (
	"bufio"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestPreStopHoldDefaultAndEnv(t *testing.T) {
	t.Setenv(EnvPreStopHold, "")
	if DefaultPreStopHold != 20*time.Second {
		t.Fatalf("expected DefaultPreStopHold=20s, got %v", DefaultPreStopHold)
	}
	if got := preStopHold(); got != DefaultPreStopHold {
		t.Fatalf("expected default preStop hold %v, got %v", DefaultPreStopHold, got)
	}
	t.Setenv(EnvPreStopHold, "25s")
	if got := preStopHold(); got != 25*time.Second {
		t.Fatalf("expected 25s preStop hold, got %v", got)
	}
	t.Setenv(EnvPreStopHold, "0s")
	if got := preStopHold(); got != 0 {
		t.Fatalf("expected 0s preStop hold, got %v", got)
	}
	t.Setenv(EnvPreStopHold, "-5s")
	if got := preStopHold(); got != DefaultPreStopHold {
		t.Fatalf("expected fallback 20s on negative hold, got %v", got)
	}
	t.Setenv(EnvPreStopHold, "not-a-duration")
	if got := preStopHold(); got != DefaultPreStopHold {
		t.Fatalf("expected fallback 20s on invalid hold, got %v", got)
	}
}

func TestWebBeginDrainsKeepAlivesRunsHooksAndSignalsRouter(t *testing.T) {
	w := NewWeb(true)
	if w.Draining() || !w.DrainedAt().IsZero() {
		t.Fatal("fresh Web unexpectedly draining")
	}

	var hookCalls atomic.Int32
	w.OnDrain(func() {
		if !w.Draining() {
			t.Error("draining flag not set when OnDrain hook ran")
		}
		select {
		case <-w.SDKDrain():
			t.Error("SDKDrain closed before OnDrain hook finished")
		default:
		}
		hookCalls.Add(1)
	})

	started := make(chan struct{})
	release := make(chan struct{})
	srv := httptest.NewServer(w.Wrap(http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/slow" {
			close(started)
			<-release
		}
		rw.WriteHeader(http.StatusOK)
		_, _ = rw.Write([]byte("ok"))
	})))
	defer srv.Close()

	// Warm an idle keep-alive connection.
	idle, err := net.DialTimeout("tcp", srv.Listener.Addr().String(), time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer idle.Close()
	_ = idle.SetDeadline(time.Now().Add(4 * time.Second))
	ir := bufio.NewReader(idle)
	if _, err := fmt.Fprintf(idle, "GET / HTTP/1.1\r\nHost: test\r\n\r\n"); err != nil {
		t.Fatal(err)
	}
	resp, err := http.ReadResponse(ir, nil)
	if err != nil || resp.Close {
		t.Fatalf("warm keep-alive failed: resp=%v err=%v", resp, err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()

	// Start an in-flight request before Begin().
	busy, err := net.DialTimeout("tcp", srv.Listener.Addr().String(), time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer busy.Close()
	_ = busy.SetDeadline(time.Now().Add(4 * time.Second))
	br := bufio.NewReader(busy)
	if _, err := fmt.Fprintf(busy, "GET /slow HTTP/1.1\r\nHost: test\r\n\r\n"); err != nil {
		t.Fatal(err)
	}
	<-started

	// Trigger concurrent Begin() calls.
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			w.Begin()
		}()
	}
	wg.Wait()

	if !w.Draining() || w.DrainedAt().IsZero() {
		t.Fatal("expected Draining=true and non-zero DrainedAt after Begin()")
	}
	if hookCalls.Load() != 1 {
		t.Fatalf("expected OnDrain called once, got %d", hookCalls.Load())
	}
	select {
	case <-w.SDKDrain():
	default:
		t.Fatal("expected SDKDrain closed after Begin()")
	}

	// Late OnDrain hook runs immediately.
	var lateCalled atomic.Bool
	w.OnDrain(func() { lateCalled.Store(true) })
	if !lateCalled.Load() {
		t.Fatal("late OnDrain hook did not run immediately")
	}

	// Idle keep-alive connection is closed immediately; in-flight request completes cleanly.
	if _, err := ir.ReadByte(); err != io.EOF {
		t.Fatalf("expected EOF on idle keep-alive conn, got %v", err)
	}
	close(release)
	resp, err = http.ReadResponse(br, nil)
	if err != nil || resp.StatusCode != http.StatusOK || !resp.Close {
		t.Fatalf("in-flight request did not finish cleanly with Connection: close: resp=%v err=%v", resp, err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()

	// Nil receiver safety.
	var nilWeb *Web
	nilWeb.Begin()
	if nilWeb.Draining() || !nilWeb.DrainedAt().IsZero() || nilWeb.SDKDrain() != nil {
		t.Fatal("nil Web methods not safe")
	}
}
