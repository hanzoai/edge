package edge

import (
	"context"
	"crypto/x509"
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

// RunIngress embeds hanzo.ai/ingress directly in-process using its exported
// static/dynamic config, Pure-PQ TLS 1.3, hanzo.ai/fabric (*.zt) dialer,
// QuasarHA, ZAP, staticFiles, and goVanity engines with zero duplicated proxy logic.
func RunIngress(ctx context.Context, args []string, logger *slog.Logger) error {
	return runIngress(ctx, args, logger, configuredWeb(Config{IngressEnabled: true}))
}

func runIngress(ctx context.Context, args []string, logger *slog.Logger, web *drain.Web) error {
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
			runErr = runIngressServer(ctx, &tConfig.Configuration, logger, web)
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

func runIngressServer(ctx context.Context, cfg *static.Configuration, logger *slog.Logger, web *drain.Web) error {
	setupIngressLogger(cfg)
	http.DefaultTransport.(*http.Transport).Proxy = http.ProxyFromEnvironment

	cfg.SetEffectiveConfiguration()
	if err := cfg.ValidateConfiguration(); err != nil {
		return fmt.Errorf("validating ingress static config: %w", err)
	}

	if web != nil {
		if cfg.EntryPoints["web"] == nil {
			return fmt.Errorf("EDGE_WEB_DRAIN_ENABLED requires the web entrypoint")
		}
		control, err := web.Listen()
		if err != nil {
			return fmt.Errorf("starting web drain control: %w", err)
		}
		defer control.Close()
	}
	svr, err := buildIngressServer(ctx, cfg, web)
	if err != nil {
		return err
	}
	if cfg.Ping != nil {
		cfg.Ping.WithContext(ctx)
	}

	logger.Info("ingress plane started", "version", version.Version)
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

func buildIngressServer(ctx context.Context, cfg *static.Configuration, web *drain.Web) (*server.Server, error) {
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
		rtConf := runtime.NewConfig(conf)
		routers, udpRouters := routerFactory.CreateRouters(rtConf)
		if rt := routers["web"]; web != nil && rt != nil {
			h := rt.GetHTTPHandler()
			if h == nil {
				h = http.NotFoundHandler()
			}
			rt.SetHTTPHandler(web.Wrap(h))
		}
		epsTCP.Switch(routers)
		epsUDP.Switch(udpRouters)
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
