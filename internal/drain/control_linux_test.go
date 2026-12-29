package drain

import (
	"bufio"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"syscall"
	"testing"
	"time"
)

func startControl(t *testing.T, w *Web) string {
	t.Helper()
	addr := fmt.Sprintf("@edge-test-%d-%d", os.Getpid(), time.Now().UnixNano())
	control, err := w.listen(addr)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = control.Close() })
	return addr
}

func open(t *testing.T, server *httptest.Server) (net.Conn, *bufio.Reader) {
	t.Helper()
	c, err := net.DialTimeout("tcp", server.Listener.Addr().String(), time.Second)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = c.Close() })
	if err = c.SetDeadline(time.Now().Add(4 * time.Second)); err != nil {
		t.Fatal(err)
	}
	return c, bufio.NewReader(c)
}
func send(t *testing.T, c net.Conn, path string) {
	t.Helper()
	if _, err := fmt.Fprintf(c, "GET %s HTTP/1.1\r\nHost: test\r\n\r\n", path); err != nil {
		t.Fatal(err)
	}
}
func readResponse(t *testing.T, r *bufio.Reader, closeConn bool) {
	t.Helper()
	resp, err := http.ReadResponse(r, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil || resp.StatusCode != http.StatusAccepted || string(data) != "intact" || resp.Close != closeConn {
		t.Fatalf("unexpected status=%d body=%q close=%v err=%v", resp.StatusCode, data, resp.Close, err)
	}
}
func expectEOF(t *testing.T, r *bufio.Reader) {
	t.Helper()
	if _, err := r.ReadByte(); err != io.EOF {
		t.Fatalf("expected EOF, got %v", err)
	}
}

func TestPreStopDrainsHTTP1(t *testing.T) {
	var web Web
	addr := startControl(t, &web)
	started := make(chan struct{})
	release := make(chan struct{})
	srv := httptest.NewServer(web.Wrap(http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/busy" {
			close(started)
			select {
			case <-release:
			case <-time.After(3 * time.Second):
				t.Error("timeout")
				return
			}
		}
		rw.WriteHeader(http.StatusAccepted)
		_, _ = rw.Write([]byte("intact"))
	})))
	defer srv.Close()
	idle, ir := open(t, srv)
	for range 2 {
		send(t, idle, "/")
		readResponse(t, ir, false)
	}
	busy, br := open(t, srv)
	send(t, busy, "/busy")
	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("request never started")
	}
	for range 2 {
		if err := preStop(addr, 0); err != nil {
			t.Fatal(err)
		}
	}
	expectEOF(t, ir)
	close(release)
	readResponse(t, br, true)
	expectEOF(t, br)
	fresh, fr := open(t, srv)
	send(t, fresh, "/")
	readResponse(t, fr, true)
	expectEOF(t, fr)
}

func TestPreStopBeforeFirstRequest(t *testing.T) {
	var web Web
	if err := preStop(startControl(t, &web), 0); err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(web.Wrap(http.HandlerFunc(func(rw http.ResponseWriter, _ *http.Request) {
		rw.WriteHeader(http.StatusAccepted)
		_, _ = io.WriteString(rw, "intact")
	})))
	defer srv.Close()
	fresh, r := open(t, srv)
	send(t, fresh, "/")
	readResponse(t, r, true)
	expectEOF(t, r)
}

func TestDrainPreservesHijack(t *testing.T) {
	var web Web
	srv := httptest.NewServer(web.Wrap(http.HandlerFunc(func(rw http.ResponseWriter, _ *http.Request) {
		c, b, err := rw.(http.Hijacker).Hijack()
		if err != nil {
			t.Error(err)
			return
		}
		defer c.Close()
		_ = c.SetDeadline(time.Now().Add(4 * time.Second))
		_, _ = io.WriteString(c, "HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: demo\r\n\r\n")
		s, err := b.ReadString('\n')
		if err == nil {
			_, _ = io.WriteString(c, s)
		}
	})))
	defer srv.Close()
	c, r := open(t, srv)
	_, _ = io.WriteString(c, "GET / HTTP/1.1\r\nHost: test\r\nConnection: Upgrade\r\nUpgrade: demo\r\n\r\n")
	resp, err := http.ReadResponse(r, nil)
	if err != nil || resp.StatusCode != 101 {
		t.Fatalf("upgrade failed %v", err)
	}
	defer resp.Body.Close()
	web.begin()
	_, _ = io.WriteString(c, "still active\n")
	if s, err := r.ReadString('\n'); err != nil || strings.TrimSpace(s) != "still active" {
		t.Fatalf("lost upgrade %q: %v", s, err)
	}
}

func TestControlFailsClosed(t *testing.T) {
	uid := uint32(os.Geteuid())
	if trusted(nil) || trusted(&syscall.Ucred{Uid: uid, Pid: 0}) || trusted(&syscall.Ucred{Uid: uid + 1, Pid: 1}) {
		t.Fatal("untrusted peer accepted")
	}
	web := NewWeb(true)
	addr := startControl(t, web)
	c, err := net.DialTimeout("unix", addr, time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	_ = c.SetDeadline(time.Now().Add(time.Second))
	_, _ = c.Write([]byte("X"))
	expectEOF(t, bufio.NewReader(c))
	if web.draining.Load() {
		t.Fatal("malformed command drained")
	}
	select {
	case <-web.SDKDrain():
		t.Fatal("malformed command notified router")
	default:
	}
	const hold = 20 * time.Millisecond
	start := time.Now()
	if err = preStop(addr+"-missing", hold); err == nil || time.Since(start) < hold {
		t.Fatal("missing listener failed to preserve preStop delay")
	}
}

func TestPreStopSignalsRouterOnce(t *testing.T) {
	web := NewWeb(true)
	addr := startControl(t, web)
	sdk := web.SDKDrain()
	srv := httptest.NewServer(web.Wrap(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusAccepted)
		_, _ = io.WriteString(w, "intact")
	})))
	defer srv.Close()
	idle, r := open(t, srv)
	send(t, idle, "/")
	readResponse(t, r, false)
	select {
	case <-sdk:
		t.Fatal("normal traffic triggered a drain")
	default:
	}
	if err := preStop(addr, 0); err != nil {
		t.Fatal(err)
	}
	select {
	case <-sdk:
	default:
		t.Fatal("acknowledged before the router signal")
	}
	if !web.draining.Load() {
		t.Fatal("router signaled before web drain")
	}
	expectEOF(t, r)
	// Concurrent repeated hooks and direct entry test ownership independently
	// of the current serial Unix accept loop.
	done := make(chan error, 16)
	for range 8 {
		go func() { done <- preStop(addr, 0) }()
		go func() { web.begin(); done <- nil }()
	}
	for range 16 {
		if err := <-done; err != nil {
			t.Fatal(err)
		}
	}
	if web.SDKDrain() != sdk {
		t.Fatal("router signal changed during drain")
	}
}
