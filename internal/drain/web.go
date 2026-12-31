// Package drain retires the cleartext web entrypoint's HTTP/1 keep-alives
// before shutdown and can then signal the embedded router to advise SDK peers.
package drain

import (
	"net/http"
	"sync"
	"sync/atomic"
)

// Web belongs to one web entrypoint. Ingress switches handlers on reload,
// keeping the same underlying net/http server.
type Web struct {
	beginOnce sync.Once
	sdkDrain  chan struct{}
	server    atomic.Pointer[http.Server]
	draining  atomic.Bool

	mu      sync.Mutex
	onDrain []func()
}

// NewWeb creates a single preStop lifetime shared by the configured planes.
func NewWeb(withRouter bool) *Web {
	w := new(Web)
	if withRouter {
		w.sdkDrain = make(chan struct{})
	}
	return w
}

// SDKDrain is nil if either plane or preStop is disabled. Only begin closes it.
func (w *Web) SDKDrain() <-chan struct{} {
	if w == nil {
		return nil
	}
	return w.sdkDrain
}

func (w *Web) Wrap(next http.Handler) http.Handler {
	return http.HandlerFunc(func(rw http.ResponseWriter, req *http.Request) {
		if w.server.Load() == nil {
			// Use net/http's own server rather than changing the response writer
			// or taking ownership of accepted connections (including upgrades).
			if srv, ok := req.Context().Value(http.ServerContextKey).(*http.Server); ok && srv != nil {
				if w.server.CompareAndSwap(nil, srv) && w.draining.Load() {
					srv.SetKeepAlivesEnabled(false)
				}
			}
		}
		next.ServeHTTP(rw, req)
	})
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
		w.draining.Store(true)
		hooks := w.onDrain
		w.onDrain = nil
		w.mu.Unlock()
		for _, fn := range hooks {
			fn()
		}
		// A concurrent first request either publishes the server before this
		// load or observes draining after publishing it.
		if srv := w.server.Load(); srv != nil {
			srv.SetKeepAlivesEnabled(false)
		}
		// Retire web keep-alives before notifying the router. The authenticated
		// control handler acknowledges the hook only after both steps complete.
		if w.sdkDrain != nil {
			close(w.sdkDrain)
		}
	})
}
