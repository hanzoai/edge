package edge

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"strings"
	"time"
)

// Readiness is the pod's readiness answer: the local ingress answers its ping,
// and the pod's network reaches past the node. The network passes when at
// least one target accepts a TCP connection: the kube API service, or the
// link listener of another node's edge. Requiring only one keeps a peer outage
// (or an API outage) from turning every edge unready at once and emptying the
// Service; a pod whose network is dead reaches none of them.
type Readiness struct {
	Ping    string   // local ingress ping URL; empty skips it
	Targets []string // host:port, none on this node
	Timeout time.Duration
	Dial    func(ctx context.Context, network, addr string) (net.Conn, error)
	Client  *http.Client
}

// ReadinessFromEnv reads EDGE_READY_PING (default http://127.0.0.1:8787/ping),
// the kube API from KUBERNETES_SERVICE_HOST/PORT, and EDGE_READY_PEERS, a comma
// list of node=host:port; the entry for NODE_NAME is skipped.
func ReadinessFromEnv() Readiness {
	r := Readiness{
		Ping:    firstNonEmpty(os.Getenv("EDGE_READY_PING"), "http://127.0.0.1:8787/ping"),
		Timeout: time.Second,
	}
	if h, p := os.Getenv("KUBERNETES_SERVICE_HOST"), os.Getenv("KUBERNETES_SERVICE_PORT"); h != "" && p != "" {
		r.Targets = append(r.Targets, net.JoinHostPort(h, p))
	}
	r.Targets = append(r.Targets, peers(os.Getenv("EDGE_READY_PEERS"), os.Getenv("NODE_NAME"))...)
	return r
}

func peers(spec, self string) []string {
	var out []string
	for _, e := range strings.Split(spec, ",") {
		node, addr, ok := strings.Cut(strings.TrimSpace(e), "=")
		if !ok || node == "" || addr == "" || node == self {
			continue
		}
		out = append(out, addr)
	}
	return out
}

// Check returns nil when the pod is ready.
func (r Readiness) Check(ctx context.Context) error {
	if r.Ping != "" {
		if err := r.ping(ctx); err != nil {
			return fmt.Errorf("ingress ping: %w", err)
		}
	}
	return r.network(ctx)
}

func (r Readiness) ping(ctx context.Context) error {
	ctx, cancel := context.WithTimeout(ctx, r.timeout())
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, r.Ping, nil)
	if err != nil {
		return err
	}
	client := r.Client
	if client == nil {
		client = &http.Client{Transport: &http.Transport{Proxy: nil, DisableKeepAlives: true}}
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%s: %s", r.Ping, resp.Status)
	}
	return nil
}

func (r Readiness) network(ctx context.Context) error {
	if len(r.Targets) == 0 {
		return errors.New("no network target: set KUBERNETES_SERVICE_HOST/PORT or EDGE_READY_PEERS")
	}
	dial := r.Dial
	if dial == nil {
		dial = (&net.Dialer{}).DialContext
	}
	ctx, cancel := context.WithTimeout(ctx, r.timeout())
	defer cancel()
	errs := make(chan error, len(r.Targets))
	for _, t := range r.Targets {
		go func() {
			c, err := dial(ctx, "tcp", t)
			if err == nil {
				c.Close()
			}
			errs <- err
		}()
	}
	var all []error
	for range r.Targets {
		err := <-errs
		if err == nil {
			return nil
		}
		all = append(all, err)
	}
	return fmt.Errorf("pod network reaches none of %v: %w", r.Targets, errors.Join(all...))
}

func (r Readiness) timeout() time.Duration {
	if r.Timeout > 0 {
		return r.Timeout
	}
	return time.Second
}

// RunReady serves GET /ready on addr until ctx ends.
func RunReady(ctx context.Context, addr string, r Readiness, logger *slog.Logger) error {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /ready", func(w http.ResponseWriter, req *http.Request) {
		if err := r.Check(req.Context()); err != nil {
			logger.Warn("not ready", "error", err)
			http.Error(w, err.Error(), http.StatusServiceUnavailable)
			return
		}
		w.WriteHeader(http.StatusOK)
	})
	srv := &http.Server{Addr: addr, Handler: mux, ReadHeaderTimeout: 2 * time.Second}
	go func() {
		<-ctx.Done()
		sctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_ = srv.Shutdown(sctx)
	}()
	logger.Info("readiness plane started", "addr", addr, "targets", r.Targets)
	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}
