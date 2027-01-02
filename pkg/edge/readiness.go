package edge

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync/atomic"

	ztrouter "github.com/hanzozt/zt/v2/router"
	"hanzo.ai/ingress/pkg/config/dynamic"
	"hanzo.ai/ingress/pkg/config/static"
	"hanzo.ai/ingress/pkg/ping"
)

// RoutesReadyCheckName is the canonical /readyz check key verifying that
// dynamic ingress routes have been loaded and switched onto the entrypoints.
const RoutesReadyCheckName = "ingress_routes"

var (
	errEdgeDraining          = errors.New("edge draining")
	errRoutesNotLoaded       = errors.New("dynamic ingress routes not yet loaded")
	errZTRouterNotStarted    = errors.New("embedded ZT router not yet started")
	errZTRouterShutDown      = errors.New("embedded ZT router shut down")
	errZTForwarderNotReady   = errors.New("embedded ZT edge forwarder not initialized")
	errZTListenersNotReady   = errors.New("embedded ZT edge listeners not started")
	errZTNoControllerChannel = errors.New("embedded ZT router has no active controller channel")

	probeOKBody       = []byte("OK")
	probeDrainingBody = []byte(`{"status":"draining","reason":"draining"}`)
	probeReadyBody    = []byte(`{"status":"ready"}`)
	probeTextPlain    = []string{"text/plain; charset=utf-8"}
	probeAppJSON      = []string{"application/json"}
	probeNoStore      = []string{"no-store"}
)

// ztRouterInspector is a narrow read-only view over an embedded *ztrouter.Router
// so ZTRouterTracker can be unit-tested deterministically under -race without
// bootstrapping PKI or network listeners.
type ztRouterInspector interface {
	IsShutdown() bool
	HasForwarder() bool
	HasEdgeListeners() bool
	HasActiveController() bool
	RequiredLinksSatisfied(ctx context.Context) error
}

type liveZTRouterInspector struct {
	r *ztrouter.Router
}

func (l liveZTRouterInspector) IsShutdown() bool {
	if l.r == nil {
		return true
	}
	select {
	case <-l.r.GetCloseNotify():
		return true
	default:
		return false
	}
}

func (l liveZTRouterInspector) HasForwarder() bool {
	return l.r != nil && l.r.GetForwarder() != nil
}

func (l liveZTRouterInspector) HasEdgeListeners() bool {
	if l.r == nil {
		return false
	}
	cfg := l.r.GetConfig()
	if cfg != nil && len(cfg.Listeners) == 0 {
		return true
	}
	return len(l.r.GetXgressListeners()) > 0
}

func (l liveZTRouterInspector) HasActiveController() bool {
	if l.r == nil {
		return false
	}
	ctrls := l.r.GetNetworkControllers()
	if ctrls == nil {
		return false
	}
	return len(ctrls.AllResponsiveCtrlChannels()) > 0 || ctrls.AnyValidCtrlChannel() != nil
}

func (l liveZTRouterInspector) RequiredLinksSatisfied(ctx context.Context) error {
	if l.r == nil {
		return errZTRouterNotStarted
	}
	cfg := l.r.GetConfig()
	if cfg == nil || cfg.HealthChecks.LinkCheck.MinLinks <= 0 {
		return nil
	}
	reg := l.r.GetXlinkRegistry()
	if reg == nil {
		return fmt.Errorf("embedded ZT link registry not initialized (need >= %d links)", cfg.HealthChecks.LinkCheck.MinLinks)
	}
	minLinks := cfg.HealthChecks.LinkCheck.MinLinks
	count := 0
	iter := reg.Iter()
	for {
		select {
		case link, ok := <-iter:
			if !ok {
				if count < minLinks {
					return fmt.Errorf("embedded ZT router has %d active links (need >= %d)", count, minLinks)
				}
				return nil
			}
			if link != nil {
				count++
				if count >= minLinks {
					return nil
				}
			}
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

type ztInspectorBox struct {
	insp ztRouterInspector
}

// ZTRouterTracker tracks the in-process embedded ZT router instance and
// implements ping.ZTRouterReporter so /readyz and /ping stay 503 until the
// router's control plane, links, listeners, and edge forwarders are ready.
type ZTRouterTracker struct {
	inspector atomic.Pointer[ztInspectorBox]
	draining  atomic.Bool
}

var _ ping.ZTRouterReporter = (*ZTRouterTracker)(nil)

// SetRouter binds the live embedded *ztrouter.Router once Start() fires.
func (t *ZTRouterTracker) SetRouter(r *ztrouter.Router) {
	if t == nil {
		return
	}
	var insp ztRouterInspector
	if r != nil {
		insp = liveZTRouterInspector{r: r}
	}
	t.setInspector(insp)
}

func (t *ZTRouterTracker) setInspector(insp ztRouterInspector) {
	if insp == nil {
		t.inspector.Store(nil)
		return
	}
	t.inspector.Store(&ztInspectorBox{insp: insp})
}

// ClearRouter detaches the tracked router when the ZT plane stops or restarts.
func (t *ZTRouterTracker) ClearRouter() {
	if t == nil {
		return
	}
	t.setInspector(nil)
}

// MarkDraining immediately fails ZTRouterReady regardless of router state.
func (t *ZTRouterTracker) MarkDraining() {
	if t == nil {
		return
	}
	t.draining.Store(true)
}

// ZTRouterReady implements ping.ZTRouterReporter.
func (t *ZTRouterTracker) ZTRouterReady(ctx context.Context) error {
	if t == nil {
		return errZTRouterNotStarted
	}
	if t.draining.Load() {
		return errEdgeDraining
	}
	box := t.inspector.Load()
	if box == nil || box.insp == nil {
		return errZTRouterNotStarted
	}
	insp := box.insp
	if insp.IsShutdown() {
		return errZTRouterShutDown
	}
	if !insp.HasForwarder() {
		return errZTForwarderNotReady
	}
	if !insp.HasEdgeListeners() {
		return errZTListenersNotReady
	}
	if !insp.HasActiveController() {
		return errZTNoControllerChannel
	}
	return insp.RequiredLinksSatisfied(ctx)
}

// ReadinessGate coordinates startup readiness (dynamic ingress routes +
// embedded ZT router/forwarder plane) and instant drain-before-kill 503
// transitions across /readyz and /ping while keeping /healthz and /livez
// unconditionally live.
type ReadinessGate struct {
	ztEnabled      bool
	zt             *ZTRouterTracker
	requireDynamic atomic.Bool
	routesReady    atomic.Bool
	draining       atomic.Bool
	ping           atomic.Pointer[ping.Handler]
}

// NewReadinessGate creates a readiness coordinator for one Edge runtime.
func NewReadinessGate(ztEnabled bool) *ReadinessGate {
	g := &ReadinessGate{
		ztEnabled: ztEnabled,
	}
	if ztEnabled {
		g.zt = &ZTRouterTracker{}
	}
	return g
}

// ZTRouter returns the embedded ZT router readiness tracker (nil if ZT is disabled).
func (g *ReadinessGate) ZTRouter() *ZTRouterTracker {
	if g == nil {
		return nil
	}
	return g.zt
}

// SetRequireDynamicRoutes configures whether routes readiness must wait for at
// least one non-@internal dynamic route to be applied.
func (g *ReadinessGate) SetRequireDynamicRoutes(required bool) {
	if g == nil {
		return
	}
	g.requireDynamic.Store(required)
}

// MarkRoutesSwitched records that epsTCP.Switch has applied conf.
func (g *ReadinessGate) MarkRoutesSwitched(conf dynamic.Configuration) {
	if g == nil {
		return
	}
	if g.requireDynamic.Load() && !hasNonInternalRoutes(conf) {
		return
	}
	g.routesReady.Store(true)
}

// RoutesReady checks whether dynamic ingress routes have been loaded and switched.
func (g *ReadinessGate) RoutesReady(_ context.Context) error {
	if g == nil {
		return nil
	}
	if g.draining.Load() {
		return errEdgeDraining
	}
	if !g.routesReady.Load() {
		return errRoutesNotLoaded
	}
	return nil
}

// AttachPing binds a hanzo.ai/ingress ping.Handler to this readiness gate,
// registering both ingress_routes and (when ZT is enabled) zt_router checks
// and synchronizing draining state.
func (g *ReadinessGate) AttachPing(p *ping.Handler) {
	if g == nil || p == nil {
		return
	}
	p.RegisterReadinessCheck(RoutesReadyCheckName, g.RoutesReady)
	if g.ztEnabled && g.zt != nil {
		p.RegisterZTRouter(g.zt)
	}
	g.ping.Store(p)
	if g.draining.Load() {
		p.MarkDraining()
	}
}

// MarkDraining immediately flips /readyz to 503 Service Unavailable while
// leaving /ping, /healthz, and /livez returning 200 OK (pure liveness).
func (g *ReadinessGate) MarkDraining() {
	if g == nil {
		return
	}
	g.draining.Store(true)
	if g.zt != nil {
		g.zt.MarkDraining()
	}
	if p := g.ping.Load(); p != nil {
		p.MarkDraining()
	}
}

// IsDraining reports whether draining has started.
func (g *ReadinessGate) IsDraining() bool {
	if g == nil {
		return false
	}
	return g.draining.Load()
}

// WrapProbeHandler wraps the dedicated ping entrypoint HTTP handler so:
//   - /ping, /healthz, and /livez are pure liveness probes (always 200 OK while
//     the process is alive, even during cold start, ZT flap, or graceful drain,
//     so kubelet livenessProbes never kill-loop a warming or draining pod);
//   - /readyz serves deep JSON readiness from ping.Handler.ServeReadyz (503
//     until dynamic ingress routes + embedded ZT router are ready, and
//     immediately 503 on drain/SIGTERM).
func (g *ReadinessGate) WrapProbeHandler(next http.Handler) http.Handler {
	if g == nil {
		return next
	}
	return http.HandlerFunc(func(rw http.ResponseWriter, req *http.Request) {
		if req != nil && req.URL != nil {
			switch req.URL.Path {
			case "/ping", "/healthz", "/livez":
				hdr := rw.Header()
				hdr["Content-Type"] = probeTextPlain
				hdr["Cache-Control"] = probeNoStore
				rw.WriteHeader(http.StatusOK)
				if req.Method != http.MethodHead {
					_, _ = rw.Write(probeOKBody)
				}
				return

			case "/readyz":
				if p := g.ping.Load(); p != nil {
					p.ServeReadyz(rw, req)
					return
				}
				g.serveFallbackReadyz(rw, req)
				return
			}
		}
		next.ServeHTTP(rw, req)
	})
}

func (g *ReadinessGate) checkLocal(ctx context.Context) error {
	if g.draining.Load() {
		return errEdgeDraining
	}
	if err := g.RoutesReady(ctx); err != nil {
		return err
	}
	if g.ztEnabled && g.zt != nil {
		if err := g.zt.ZTRouterReady(ctx); err != nil {
			return err
		}
	}
	return nil
}

func (g *ReadinessGate) serveFallbackReadyz(rw http.ResponseWriter, req *http.Request) {
	hdr := rw.Header()
	hdr["Content-Type"] = probeAppJSON
	hdr["Cache-Control"] = probeNoStore
	if g.draining.Load() {
		rw.WriteHeader(http.StatusServiceUnavailable)
		if req == nil || req.Method != http.MethodHead {
			_, _ = rw.Write(probeDrainingBody)
		}
		return
	}
	if err := g.checkLocal(req.Context()); err != nil {
		rw.WriteHeader(http.StatusServiceUnavailable)
		if req == nil || req.Method != http.MethodHead {
			_, _ = fmt.Fprintf(rw, `{"status":"unready","reason":%q}`, err.Error())
		}
		return
	}
	rw.WriteHeader(http.StatusOK)
	if req == nil || req.Method != http.MethodHead {
		_, _ = rw.Write(probeReadyBody)
	}
}

func hasDynamicProviders(cfg *static.Configuration) bool {
	if cfg == nil || cfg.Providers == nil {
		return false
	}
	p := cfg.Providers
	return p.File != nil ||
		p.KubernetesIngress != nil ||
		p.KubernetesIngressNGINX != nil ||
		p.KubernetesCRD != nil ||
		p.KubernetesGateway != nil ||
		p.Knative != nil ||
		p.QuasarHA != nil ||
		p.Store != nil ||
		len(p.Plugin) > 0
}

func hasNonInternalRoutes(conf dynamic.Configuration) bool {
	if conf.HTTP != nil {
		for name, rt := range conf.HTTP.Routers {
			if rt == nil {
				continue
			}
			if !strings.HasSuffix(name, "@internal") && !strings.HasSuffix(rt.Service, "@internal") {
				return true
			}
		}
	}
	if conf.TCP != nil && len(conf.TCP.Routers) > 0 {
		return true
	}
	if conf.UDP != nil && len(conf.UDP.Routers) > 0 {
		return true
	}
	return false
}
