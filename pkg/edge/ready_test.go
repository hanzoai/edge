package edge

import (
	"context"
	"net"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"
	"time"
)

// up returns an address that accepts TCP; down returns one that refuses.
func up(t *testing.T) string {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { l.Close() })
	go func() {
		for {
			c, err := l.Accept()
			if err != nil {
				return
			}
			c.Close()
		}
	}()
	return l.Addr().String()
}

func down(t *testing.T) string {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := l.Addr().String()
	l.Close()
	return addr
}

func TestReadinessNetwork(t *testing.T) {
	ping := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {}))
	defer ping.Close()

	cases := []struct {
		name    string
		targets func() []string
		ready   bool
	}{
		{"dead pod network", func() []string { return []string{down(t), down(t), down(t)} }, false},
		{"one dead peer", func() []string { return []string{up(t), down(t), up(t)} }, true},
		{"all peers dead, api up", func() []string { return []string{up(t), down(t), down(t)} }, true},
		{"api down, peer up", func() []string { return []string{down(t), up(t)} }, true},
		{"single node, api only", func() []string { return []string{up(t)} }, true},
		{"no target", func() []string { return nil }, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			r := Readiness{Ping: ping.URL, Targets: c.targets(), Timeout: 500 * time.Millisecond}
			err := r.Check(context.Background())
			if (err == nil) != c.ready {
				t.Fatalf("ready=%v want %v (err %v)", err == nil, c.ready, err)
			}
		})
	}
}

// A dial that never completes (packets dropped, as on a dead VM network)
// must fail within the timeout, not hang the probe.
func TestReadinessBlackhole(t *testing.T) {
	r := Readiness{
		Targets: []string{"api:443", "peer:10080"},
		Timeout: 200 * time.Millisecond,
		Dial: func(ctx context.Context, _, _ string) (net.Conn, error) {
			<-ctx.Done()
			return nil, ctx.Err()
		},
	}
	start := time.Now()
	if err := r.Check(context.Background()); err == nil {
		t.Fatal("blackholed network reported ready")
	}
	if d := time.Since(start); d > time.Second {
		t.Fatalf("check took %v", d)
	}
}

func TestReadinessPingFails(t *testing.T) {
	ping := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer ping.Close()
	r := Readiness{Ping: ping.URL, Targets: []string{up(t)}}
	if err := r.Check(context.Background()); err == nil {
		t.Fatal("ingress ping 503 reported ready")
	}
}

func TestPeersSkipsSelf(t *testing.T) {
	got := peers("dgx=zt-edge-dgx.hanzo.svc:10080, evo=zt-edge-evo.hanzo.svc:10080,van=zt-edge-van.hanzo.svc:10080,bad", "evo")
	want := []string{"zt-edge-dgx.hanzo.svc:10080", "zt-edge-van.hanzo.svc:10080"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v want %v", got, want)
	}
}
