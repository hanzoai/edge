// Package drain retires the cleartext web entrypoint's HTTP/1 keep-alives
// before process shutdown. It does not manage the shared ZT router.
package drain

import (
	"net/http"
	"sync/atomic"
)

// Web belongs to one web entrypoint. Ingress switches handlers on reload,
// keeping the same underlying net/http server.
type Web struct {
	server   atomic.Pointer[http.Server]
	draining atomic.Bool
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

func (w *Web) begin() {
	w.draining.Store(true)
	// A concurrent first request either publishes the server before this
	// load or observes draining after publishing it.
	if srv := w.server.Load(); srv != nil {
		srv.SetKeepAlivesEnabled(false)
	}
}
