package edge

import (
	"context"
	"crypto/x509"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"maps"
	"net/http"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/go-acme/lego/v4/challenge"
	gokitmetrics "github.com/go-kit/kit/metrics"
	"github.com/hanzoai/ingress-parser/cli"
	"github.com/rs/zerolog"
	"github.com/rs/zerolog/log"
	"hanzo.ai/edge/internal/drain"
	ingresscmd "hanzo.ai/ingress/cmd"
	tcli "hanzo.ai/ingress/pkg/cli"
	"hanzo.ai/ingress/pkg/config/dynamic"
	"hanzo.ai/ingress/pkg/config/runtime"
	"hanzo.ai/ingress/pkg/config/static"
	"hanzo.ai/ingress/pkg/kms"
	"hanzo.ai/ingress/pkg/middlewares/accesslog"
	"hanzo.ai/ingress/pkg/observability/logs"
	"hanzo.ai/ingress/pkg/observability/metrics"
	"hanzo.ai/ingress/pkg/observability/tracing"
	otypes "hanzo.ai/ingress/pkg/observability/types"
	"hanzo.ai/ingress/pkg/ping"
	"hanzo.ai/ingress/pkg/provider/acme"
	"hanzo.ai/ingress/pkg/provider/aggregator"
	"hanzo.ai/ingress/pkg/provider/builtins"
	"hanzo.ai/ingress/pkg/proxy"
	"hanzo.ai/ingress/pkg/proxy/httputil"
	"hanzo.ai/ingress/pkg/safe"
	"hanzo.ai/ingress/pkg/server"
	"hanzo.ai/ingress/pkg/server/middleware"
	"hanzo.ai/ingress/pkg/server/service"
	"hanzo.ai/ingress/pkg/tcp"
	ingresstls "hanzo.ai/ingress/pkg/tls"
	"hanzo.ai/ingress/pkg/version"
)

func init() {
	if tr, ok := http.DefaultTransport.(*http.Transport); ok {
		tr.Proxy = http.ProxyFromEnvironment
	}
}

// RunIngress embeds hanzo.ai/ingress directly in-process using its exported
// static/dynamic config, Pure-PQ TLS 1.3, hanzo.ai/fabric (*.zt) dialer,
// QuasarHA, ZAP, staticFiles, and goVanity engines with zero duplicated proxy logic.
func RunIngress(ctx context.Context, args []string, logger *slog.Logger) error {
	policy := BackendPolicy{
		StrictZT:          envBool("EDGE_STRICT_ZT", true),
		RequirePQ:         requirePQFromEnv(),
		DenyLoopbackHTTP:  denyLoopbackHTTPFromEnv(),
		AllowHybridCrypto: allowHybridCryptoFromEnv(),
		AllowLegacyCrypto: allowLegacyCryptoFromEnv(),
	}
	return runIngress(ctx, args, logger, configuredWeb(Config{IngressEnabled: true}), NewReadinessGate(false), policy)
}

// RejectedBackend records a dynamic ingress backend quarantined fail-closed by
// BackendPolicy during route config validation/reload.
type RejectedBackend struct {
	Protocol string
	Service  string
	Target   string
	Reason   error
}

// propagateIngressPQEnv passes INGRESS_REQUIRE_PQ, INGRESS_ALLOW_PLAINTEXT_HTTP,
// INGRESS_DENY_LOOPBACK_HTTP, and crypto opt-in env vars through to the
// embedded hanzo.ai/ingress transport layer so both layers enforce the exact
// same Strict Pure-PQ default and explicit opt-in semantics.
func propagateIngressPQEnv(policy BackendPolicy) {
	if policy.RequirePQ {
		_ = os.Setenv("INGRESS_REQUIRE_PQ", "true")
		_ = os.Unsetenv("INGRESS_ALLOW_PLAINTEXT_HTTP")
	} else {
		_ = os.Setenv("INGRESS_REQUIRE_PQ", "false")
		_ = os.Setenv("INGRESS_ALLOW_PLAINTEXT_HTTP", "true")
	}
	if policy.DenyLoopbackHTTP {
		_ = os.Setenv("INGRESS_DENY_LOOPBACK_HTTP", "true")
	}
	if policy.AllowHybridCrypto {
		_ = os.Setenv("HANZO_ALLOW_HYBRID_CRYPTO", "true")
	}
	if policy.AllowLegacyCrypto {
		_ = os.Setenv("HANZO_ALLOW_LEGACY_CRYPTO", "true")
	}
}

// FilterDynamicConfiguration validates all dynamic HTTP/TCP backend targets
// and TLS option curve lists against policy without mutating conf in place.
// Any disallowed backend server (such as a non-loopback plaintext http:// URL
// when RequirePQ is enabled, or a non-*.zt / non-loopback target when StrictZT
// is enabled) and any banned NIST P-256 curve preference (unconditionally, even
// under hybrid/legacy opt-in) is quarantined fail-closed.
func FilterDynamicConfiguration(conf dynamic.Configuration, policy BackendPolicy, logger *slog.Logger) (dynamic.Configuration, []RejectedBackend) {
	hasHTTPServices := conf.HTTP != nil && len(conf.HTTP.Services) > 0
	hasTLSOptions := conf.TLS != nil && len(conf.TLS.Options) > 0
	if !policy.StrictZT && !policy.RequirePQ && !hasHTTPServices && !hasTLSOptions {
		return conf, nil
	}
	if logger == nil {
		logger = slog.Default()
	}
	cp := conf.DeepCopy()
	if cp == nil {
		return conf, nil
	}

	var rejected []RejectedBackend
	if cp.HTTP != nil && len(cp.HTTP.Services) > 0 {
		for _, svcName := range slices.Sorted(maps.Keys(cp.HTTP.Services)) {
			svc := cp.HTTP.Services[svcName]
			if svc == nil || svc.LoadBalancer == nil || len(svc.LoadBalancer.Servers) == 0 {
				continue
			}
			svcPolicy := policy.ForService(svcName)
			kept := make([]dynamic.Server, 0, len(svc.LoadBalancer.Servers))
			for _, srv := range svc.LoadBalancer.Servers {
				if err := svcPolicy.ValidateHTTPBackendURL(srv.URL); err != nil {
					rejected = append(rejected, RejectedBackend{
						Protocol: "http",
						Service:  svcName,
						Target:   srv.URL,
						Reason:   err,
					})
					logger.Error("quarantining disallowed HTTP backend server",
						"service", svcName,
						"url", srv.URL,
						"strict_zt", svcPolicy.StrictZT,
						"require_pq", svcPolicy.RequirePQ,
						"error", err,
					)
					continue
				}
				kept = append(kept, srv)
			}
			if len(kept) == 0 {
				svc.LoadBalancer.Servers = nil
			} else {
				svc.LoadBalancer.Servers = kept
			}
		}
	}

	if policy.StrictZT && cp.TCP != nil && len(cp.TCP.Services) > 0 {
		for _, svcName := range slices.Sorted(maps.Keys(cp.TCP.Services)) {
			svc := cp.TCP.Services[svcName]
			if svc == nil || svc.LoadBalancer == nil || len(svc.LoadBalancer.Servers) == 0 {
				continue
			}
			svcPolicy := policy.ForService(svcName)
			if !svcPolicy.StrictZT {
				continue
			}
			kept := make([]dynamic.TCPServer, 0, len(svc.LoadBalancer.Servers))
			for _, srv := range svc.LoadBalancer.Servers {
				if err := svcPolicy.ValidateTCPBackendAddr(srv.Address); err != nil {
					rejected = append(rejected, RejectedBackend{
						Protocol: "tcp",
						Service:  svcName,
						Target:   srv.Address,
						Reason:   err,
					})
					logger.Error("quarantining disallowed TCP backend server",
						"service", svcName,
						"address", srv.Address,
						"strict_zt", svcPolicy.StrictZT,
						"error", err,
					)
					continue
				}
				kept = append(kept, srv)
			}
			if len(kept) == 0 {
				svc.LoadBalancer.Servers = nil
			} else {
				svc.LoadBalancer.Servers = kept
			}
		}
	}

	// Unconditionally strip banned NIST P-256 curve preferences from dynamic TLS
	// options (even if hybrid or legacy crypto opt-in is enabled).
	if cp.TLS != nil && len(cp.TLS.Options) > 0 {
		for _, optName := range slices.Sorted(maps.Keys(cp.TLS.Options)) {
			opt := cp.TLS.Options[optName]
			if len(opt.CurvePreferences) == 0 {
				continue
			}
			kept := make([]string, 0, len(opt.CurvePreferences))
			for _, curve := range opt.CurvePreferences {
				if IsBannedP256CurveName(curve) {
					err := fmt.Errorf("%w: TLS option %q curve %q", ErrP256Forbidden, optName, curve)
					rejected = append(rejected, RejectedBackend{
						Protocol: "tls",
						Service:  optName,
						Target:   curve,
						Reason:   err,
					})
					logger.Error("stripping unconditionally banned NIST P-256 curve from dynamic TLS option",
						"option", optName,
						"curve", curve,
						"error", err,
					)
					continue
				}
				kept = append(kept, curve)
			}
			opt.CurvePreferences = kept
			cp.TLS.Options[optName] = opt
		}
	}

	return *cp, rejected
}

func runIngress(ctx context.Context, args []string, logger *slog.Logger, web *drain.Web, gate *ReadinessGate, policy BackendPolicy) error {
	tConfig := ingresscmd.NewIngressConfiguration()
	loaders := []cli.ResourceLoader{
		&tcli.DeprecationLoader{},
		&tcli.FileLoader{},
		&tcli.FlagLoader{},
		&tcli.EnvLoader{},
	}

	var runErr error
	c := &cli.Command{
		Name:          "hanzo-edge",
		Description:   "Hanzo Edge — unified ingress, status, and egress plane",
		Configuration: tConfig,
		Resources:     loaders,
		Run: func(_ []string) error {
			runErr = runIngressServer(ctx, &tConfig.Configuration, logger, web, gate, policy)
			return runErr
		},
	}

	// cli.Execute reads os.Args[1:]; preserve caller-supplied args cleanly.
	origArgs := os.Args
	os.Args = append([]string{origArgs[0]}, args...)
	defer func() { os.Args = origArgs }()

	if err := cli.Execute(c); err != nil {
		return err
	}
	return runErr
}

func runIngressServer(ctx context.Context, cfg *static.Configuration, logger *slog.Logger, web *drain.Web, gate *ReadinessGate, policy BackendPolicy) error {
	if logger == nil {
		logger = slog.Default()
	}
	setupIngressLogger(cfg)
	propagateIngressPQEnv(policy)

	cfg.SetEffectiveConfiguration()
	if err := cfg.ValidateConfiguration(); err != nil {
		return fmt.Errorf("validating ingress static config: %w", err)
	}

	if web != nil {
		explicitVal, explicitSet := envBoolState("EDGE_WEB_DRAIN_ENABLED")
		if cfg.EntryPoints["web"] == nil && explicitSet && explicitVal {
			return fmt.Errorf("EDGE_WEB_DRAIN_ENABLED requires the web entrypoint")
		}
		control, err := web.Listen()
		if err != nil {
			if errors.Is(err, drain.ErrUnsupported) {
				logger.Debug("linux abstract preStop control socket unavailable on this platform; using in-process SIGTERM drain")
			} else if explicitSet && explicitVal {
				return fmt.Errorf("starting web drain control: %w", err)
			} else {
				logger.Warn("web drain control socket unavailable; continuing with SIGTERM drain", "error", err)
			}
		} else {
			defer control.Close()
		}
	}
	if gate != nil {
		gate.SetRequireDynamicRoutes(hasDynamicProviders(cfg))
		if cfg.Ping != nil {
			gate.AttachPing(cfg.Ping)
		}
	}
	svr, err := buildIngressServer(ctx, cfg, web, gate, policy, logger)
	if err != nil {
		return err
	}
	if cfg.Ping != nil {
		cfg.Ping.WithContext(ctx)
		if cfg.Ping.RegisterZTCtrlFromEnv() {
			logger.Info("registered ZT controller readiness check for /readyz",
				"check", ping.ZTCtrlCheckName,
				"env", ping.EnvZTCtrlReadyURL,
			)
		}
		if web != nil {
			web.OnDrain(cfg.Ping.MarkDraining)
		}
	}
	if web != nil && gate != nil {
		web.OnDrain(gate.MarkDraining)
	}

	logger.Info("ingress plane started",
		"version", version.Version,
		"strict_zt", policy.StrictZT,
		"require_pq", policy.RequirePQ,
	)
	svr.Start(ctx)
	defer svr.Close()
	svr.Wait()
	logger.Info("ingress plane stopped")
	return nil
}

func setupIngressLogger(cfg *static.Configuration) {
	levelStr := "info"
	if cfg.Log != nil && cfg.Log.Level != "" {
		levelStr = strings.ToLower(cfg.Log.Level)
	}
	lvl, err := zerolog.ParseLevel(levelStr)
	if err != nil {
		lvl = zerolog.InfoLevel
	}
	zerolog.SetGlobalLevel(lvl)
	var w io.Writer = os.Stdout
	if cfg.Log == nil || cfg.Log.Format != "json" {
		w = zerolog.ConsoleWriter{Out: w, TimeFormat: time.RFC3339, NoColor: true}
	}
	log.Logger = zerolog.New(w).With().Timestamp().Logger().Level(lvl)
	zerolog.DefaultContextLogger = &log.Logger
}

func buildIngressServer(ctx context.Context, cfg *static.Configuration, web *drain.Web, gate *ReadinessGate, policy BackendPolicy, logger *slog.Logger) (*server.Server, error) {
	providerAggregator := aggregator.NewProviderAggregator(*cfg.Providers)
	routinesPool := safe.NewPool(ctx)

	if err := providerAggregator.AddProvider(builtins.New(*cfg)); err != nil {
		return nil, err
	}

	seal := loadACMESeal(cfg)
	tlsManager := ingresstls.NewManager(cfg.OCSP)
	routinesPool.GoCtx(tlsManager.Run)

	httpChallengeProvider := acme.NewChallengeHTTP()
	tlsChallengeProvider := acme.NewChallengeTLSALPN()
	if err := providerAggregator.AddProvider(tlsChallengeProvider); err != nil {
		return nil, err
	}
	acmeProviders := initIngressACME(cfg, providerAggregator, tlsManager, httpChallengeProvider, tlsChallengeProvider, routinesPool, seal)

	metricRegistries := registerIngressMetrics(cfg.Metrics)
	var semConv *metrics.SemConvMetricsRegistry
	if cfg.Metrics != nil && cfg.Metrics.OTLP != nil {
		var err error
		semConv, err = metrics.NewSemConvMetricRegistry(ctx, cfg.Metrics.OTLP)
		if err != nil {
			return nil, err
		}
	}
	metricsRegistry := metrics.NewMultiRegistry(metricRegistries)

	var accessLog *accesslog.Handler
	if cfg.AccessLog != nil {
		if h, err := accesslog.NewHandler(ctx, cfg.AccessLog); err == nil {
			accessLog = h
		}
	}
	var tracer *tracing.Tracer
	var tracerCloser io.Closer
	if cfg.Tracing != nil {
		if tr, cl, err := tracing.NewTracing(ctx, cfg.Tracing); err == nil {
			tracer, tracerCloser = tr, cl
		}
	}
	observabilityMgr := middleware.NewObservabilityMgr(*cfg, metricsRegistry, semConv, accessLog, tracer, tracerCloser)

	epsTCP, err := server.NewTCPEntryPoints(cfg.EntryPoints, cfg.HostResolver, metricsRegistry)
	if err != nil {
		return nil, err
	}
	epsUDP, err := server.NewUDPEntryPoints(cfg.EntryPoints)
	if err != nil {
		return nil, err
	}

	if cfg.Spiffe != nil && cfg.Spiffe.WorkloadAPIAddr != "" {
		return nil, fmt.Errorf("SPIFFE workloadAPI over gRPC has been removed; use native Pure-PQ mTLS / ZAP identity")
	}

	transportManager := service.NewTransportManager(nil)
	var proxyBuilder service.ProxyBuilder = httputil.NewProxyBuilder(transportManager, semConv)
	if cfg.Experimental != nil && cfg.Experimental.FastProxy != nil {
		proxyBuilder = proxy.NewSmartBuilder(transportManager, proxyBuilder, *cfg.Experimental.FastProxy)
	}
	dialerManager := tcp.NewDialerManager(nil)

	var acmeHTTP http.Handler
	for _, p := range acmeProviders {
		if p != nil && p.HTTPChallenge != nil {
			acmeHTTP = httpChallengeProvider
			break
		}
	}

	managerFactory := service.NewManagerFactory(*cfg, routinesPool, observabilityMgr, transportManager, proxyBuilder, acmeHTTP)
	routerFactory, err := server.NewRouterFactory(*cfg, managerFactory, tlsManager, observabilityMgr, nil, dialerManager)
	if err != nil {
		return nil, fmt.Errorf("creating ingress router factory: %w", err)
	}

	watcher := server.NewConfigurationWatcher(routinesPool, providerAggregator, defaultEntrypoints(cfg), "internal")
	watcher.AddListener(func(conf dynamic.Configuration) {
		tlsManager.UpdateConfigs(ctx, conf.TLS.Stores, conf.TLS.Options, conf.TLS.Certificates)
		gauge := metricsRegistry.TLSCertsNotAfterTimestampGauge()
		for _, cert := range tlsManager.GetServerCertificates() {
			appendIngressCertMetric(gauge, cert)
		}
	})
	watcher.AddListener(func(_ dynamic.Configuration) {
		metricsRegistry.ConfigReloadsCounter().Add(1)
		metricsRegistry.LastConfigReloadSuccessGauge().Set(float64(time.Now().Unix()))
	})
	watcher.AddListener(func(conf dynamic.Configuration) {
		transportManager.Update(conf.HTTP.ServersTransports)
		proxyBuilder.Update(conf.HTTP.ServersTransports)
		dialerManager.Update(conf.TCP.ServersTransports)
	})
	watcher.AddListener(func(conf dynamic.Configuration) {
		filtered, rejected := FilterDynamicConfiguration(conf, policy, logger)
		if len(rejected) > 0 {
			log.Error().
				Int("rejected_count", len(rejected)).
				Bool("strict_zt", policy.StrictZT).
				Bool("require_pq", policy.RequirePQ).
				Msg("quarantined disallowed dynamic ingress backends (fail-closed)")
		}
		rtConf := runtime.NewConfig(filtered)
		routers, udpRouters := routerFactory.CreateRouters(rtConf)
		pingEP := ""
		if cfg.Ping != nil {
			pingEP = cfg.Ping.EntryPoint
		}
		for epName, rt := range routers {
			if rt == nil {
				continue
			}
			h := rt.GetHTTPHandler()
			if h == nil {
				h = http.NotFoundHandler()
			}
			if gate != nil && (epName == pingEP || epName == "web") {
				h = gate.WrapProbeHandler(h)
			}
			if web != nil && (epName == "web" || cfg.EntryPoints["web"] == nil) {
				h = web.Wrap(h)
			}
			rt.SetHTTPHandler(h)
		}
		epsTCP.Switch(routers)
		epsUDP.Switch(udpRouters)
		if gate != nil {
			gate.MarkRoutesSwitched(filtered)
		}
	})
	if metricsRegistry.IsEpEnabled() || metricsRegistry.IsRouterEnabled() || metricsRegistry.IsSvcEnabled() {
		eps := slices.Collect(maps.Keys(epsTCP))
		watcher.AddListener(func(conf dynamic.Configuration) {
			metrics.OnConfigurationUpdate(conf, eps)
		})
	}
	watcher.AddListener(tlsChallengeProvider.ListenConfiguration)
	for _, p := range acmeProviders {
		watcher.AddListener(p.ListenConfiguration)
	}

	return server.NewServer(routinesPool, epsTCP, epsUDP, watcher, observabilityMgr), nil
}

func loadACMESeal(cfg *static.Configuration) acme.Seal {
	hasACME := false
	for _, r := range cfg.CertificatesResolvers {
		if r.ACME != nil {
			hasACME = true
			break
		}
	}
	if !hasACME {
		return acme.Plain()
	}
	client, err := kms.FromEnv()
	if err != nil || client == nil {
		return acme.Plain()
	}
	var seal *kms.Seal
	if err := kms.Retry(30*time.Second, func(ctx context.Context) error {
		s, err := kms.SealFrom(ctx, client, kms.AccountSeal, os.Getenv("INGRESS_ACME_ADOPT") != "")
		seal = s
		return err
	}); err != nil {
		log.Error().Err(err).Msg("failed loading KMS ACME seal")
		return acme.Plain()
	}
	return seal
}

func initIngressACME(c *static.Configuration, agg *aggregator.ProviderAggregator, tlsMgr *ingresstls.Manager, httpCh, tlsCh challenge.Provider, pool *safe.Pool, seal acme.Seal) []*acme.Provider {
	stores := map[string]acme.Store{}
	var out []*acme.Provider
	for name, r := range c.CertificatesResolvers {
		if r.ACME == nil {
			continue
		}
		if stores[r.ACME.Storage] == nil {
			stores[r.ACME.Storage] = acme.NewLocalStore(r.ACME.Storage, pool, seal)
		}
		p := &acme.Provider{
			Configuration:         r.ACME,
			Store:                 stores[r.ACME.Storage],
			ResolverName:          name,
			HTTPChallengeProvider: httpCh,
			TLSChallengeProvider:  tlsCh,
		}
		if err := agg.AddProvider(p); err != nil {
			log.Error().Err(err).Str("resolver", name).Msg("skipping ACME resolver")
			continue
		}
		p.SetTLSManager(tlsMgr)
		p.SetConfigListenerChan(make(chan dynamic.Configuration))
		out = append(out, p)
	}
	return out
}

func registerIngressMetrics(mc *otypes.Metrics) []metrics.Registry {
	if mc == nil {
		return nil
	}
	var out []metrics.Registry
	if mc.Prometheus != nil {
		l := log.With().Str(logs.MetricsProviderName, "prometheus").Logger()
		if r := metrics.RegisterPrometheus(l.WithContext(context.Background()), mc.Prometheus); r != nil {
			out = append(out, r)
		}
	}
	return out
}

func appendIngressCertMetric(gauge gokitmetrics.Gauge, cert *x509.Certificate) {
	slices.Sort(cert.DNSNames)
	gauge.With("cn", cert.Subject.CommonName, "serial", cert.SerialNumber.String(), "sans", strings.Join(cert.DNSNames, ",")).Set(float64(cert.NotAfter.Unix()))
}

func defaultEntrypoints(cfg *static.Configuration) []string {
	var hasDefaults bool
	for _, ep := range cfg.EntryPoints {
		if ep.AsDefault {
			hasDefaults = true
			break
		}
	}
	var eps []string
	for name, ep := range cfg.EntryPoints {
		if hasDefaults && !ep.AsDefault {
			continue
		}
		proto, err := ep.GetProtocol()
		if err == nil && proto != "udp" && name != static.DefaultInternalEntryPointName {
			eps = append(eps, name)
		}
	}
	slices.Sort(eps)
	return eps
}
