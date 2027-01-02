// Package drain retires the cleartext web entrypoint's HTTP/1 keep-alives
// before shutdown, flips readiness probes to draining, and signals the embedded
// ZT router to advise SDK peers to migrate circuits cleanly.
package drain

import (
	"errors"
	"net/http"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// ErrUnsupported is returned when Linux abstract-socket preStop control is
// invoked on a non-Linux platform.
var ErrUnsupported = errors.New("edge preStop requires Linux pod namespaces")

// DefaultPreStopHold is the default propagation window held by edge-prestop
// after flipping readiness to 503, disabling HTTP/1 keep-alives, and signaling
// the embedded ZT router to drain SDK peers.
const DefaultPreStopHold = 20 * time.Second

// EnvPreStopHold optionally overrides DefaultPreStopHold for edge-prestop.
const EnvPreStopHold = "EDGE_PRESTOP_HOLD"

func preStopHold() time.Duration {
	raw := strings.TrimSpace(os.Getenv(EnvPreStopHold))
	if raw == "" {
		return DefaultPreStopHold
	}
	d, err := time.ParseDuration(raw)
	if err != nil || d < 0 {
		return DefaultPreStopHold
	}
	return d
}

// Web belongs to one Edge process. Ingress switches handlers on reload while
// keeping the same underlying net/http server(s).
type Web struct {
	beginOnce     sync.Once
	sdkDrain      chan struct{}
	server        atomic.Pointer[http.Server]
	extraSnapshot atomic.Pointer[[]*http.Server]
	draining      atomic.Bool
	drainedAt     atomic.Int64

	mu           sync.Mutex
	extraServers []*http.Server
	onDrain      []func()
}

// NewWeb creates a single drain lifetime shared by the configured planes.
func NewWeb(withRouter bool) *Web {
	w := new(Web)
	if withRouter {
		w.sdkDrain = make(chan struct{})
	}
	return w
}

// SDKDrain is nil if either plane or web drain is disabled. Only Begin closes it.
func (w *Web) SDKDrain() <-chan struct{} {
	if w == nil {
		return nil
	}
	return w.sdkDrain
}

// Begin idempotently starts draining: it runs OnDrain hooks (flipping readiness
// to 503 immediately), disables HTTP/1 keep-alives on captured web servers, and
// closes SDKDrain so the embedded ZT router advises SDK peers to migrate off.
func (w *Web) Begin() {
	if w == nil {
		return
	}
	w.begin()
}

// Draining reports whether draining has started.
func (w *Web) Draining() bool {
	if w == nil {
		return false
	}
	return w.draining.Load()
}

// DrainedAt returns the time Begin first started draining, or the zero Time if
// draining has not begun.
func (w *Web) DrainedAt() time.Time {
	if w == nil {
		return time.Time{}
	}
	ns := w.drainedAt.Load()
	if ns == 0 {
		return time.Time{}
	}
	return time.Unix(0, ns)
}

func (w *Web) Wrap(next http.Handler) http.Handler {
	if w == nil {
		return next
	}
	var seen atomic.Pointer[http.Server]
	return http.HandlerFunc(func(rw http.ResponseWriter, req *http.Request) {
		if srv, ok := req.Context().Value(http.ServerContextKey).(*http.Server); ok && srv != nil {
			if seen.Load() != srv {
				w.registerServer(srv)
				seen.CompareAndSwap(nil, srv)
			}
		}
		next.ServeHTTP(rw, req)
	})
}

func (w *Web) registerServer(srv *http.Server) {
	primary := w.server.Load()
	if primary == nil {
		// Use net/http's own server rather than changing the response writer
		// or taking ownership of accepted connections (including upgrades).
		if w.server.CompareAndSwap(nil, srv) {
			if w.draining.Load() {
				srv.SetKeepAlivesEnabled(false)
			}
			return
		}
		primary = w.server.Load()
	}
	if primary == srv {
		return
	}
	if snap := w.extraSnapshot.Load(); snap != nil {
		for _, existing := range *snap {
			if existing == srv {
				return
			}
		}
	}
	w.trackExtraServer(srv)
}

func (w *Web) trackExtraServer(srv *http.Server) {
	w.mu.Lock()
	defer w.mu.Unlock()
	for _, existing := range w.extraServers {
		if existing == srv {
			return
		}
	}
	next := make([]*http.Server, len(w.extraServers)+1)
	copy(next, w.extraServers)
	next[len(w.extraServers)] = srv
	w.extraServers = next
	w.extraSnapshot.Store(&next)
	if w.draining.Load() {
		srv.SetKeepAlivesEnabled(false)
	}
}

// OnDrain registers fn to run once when draining begins, or immediately if
// draining has already started.
func (w *Web) OnDrain(fn func()) {
	if w == nil || fn == nil {
		return
	}
	w.mu.Lock()
	already := w.draining.Load()
	if !already {
		w.onDrain = append(w.onDrain, fn)
	}
	w.mu.Unlock()
	if already {
		fn()
	}
}

func (w *Web) begin() {
	w.beginOnce.Do(func() {
		w.mu.Lock()
		w.drainedAt.Store(time.Now().UnixNano())
		w.draining.Store(true)
		hooks := w.onDrain
		w.onDrain = nil
		extras := append([]*http.Server(nil), w.extraServers...)
		w.mu.Unlock()
		for _, fn := range hooks {
			fn()
		}
		// A concurrent first request either publishes the server before this
		// load or observes draining after publishing it.
		if srv := w.server.Load(); srv != nil {
			srv.SetKeepAlivesEnabled(false)
		}
		for _, srv := range extras {
			srv.SetKeepAlivesEnabled(false)
		}
		// Retire web keep-alives before notifying the router. The authenticated
		// control handler acknowledges the hook only after both steps complete.
		if w.sdkDrain != nil {
			close(w.sdkDrain)
		}
	})
}
