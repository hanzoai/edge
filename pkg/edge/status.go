package edge

import (
	"context"
	"fmt"
	"log/slog"
	"net"
	"os"
	"strconv"
	"time"

	"github.com/TwiN/logr"
	statuscfg "hanzo.ai/status/config"
	statusweb "hanzo.ai/status/config/web"
	"hanzo.ai/status/controller"
	statusstorage "hanzo.ai/status/storage"
	"hanzo.ai/status/storage/store"
)

// RunStatus embeds hanzo.ai/status directly in-process with zero duplicated
// prober or UI logic. The status HTTP server is pinned strictly to loopback
// (e.g. 127.0.0.1:8096) so ingress routes status.hanzo.ai locally with zero
// cross-node network hop and zero standalone hanzo-status pods.
func RunStatus(ctx context.Context, configPath, listenAddr string, logger *slog.Logger) error {
	if err := ValidateLoopbackAddr(listenAddr); err != nil {
		return fmt.Errorf("status listen address: %w", err)
	}
	host, portStr, err := net.SplitHostPort(listenAddr)
	if err != nil {
		return err
	}
	port, err := strconv.Atoi(portStr)
	if err != nil || port <= 0 || port > 65535 {
		return fmt.Errorf("invalid status port %q", portStr)
	}

	configureStatusLogging()

	cfg, err := loadStatusConfig(configPath, host, port)
	if err != nil {
		return err
	}
	if err := initStatusStore(cfg); err != nil {
		return err
	}

	server, err := controller.Start(cfg)
	if err != nil {
		store.Get().Close()
		if cfg.Tunneling != nil {
			_ = cfg.Tunneling.Close()
		}
		return fmt.Errorf("starting status server: %w", err)
	}
	logger.Info("status plane started", "listen", listenAddr, "endpoints", len(cfg.Endpoints), "storage", cfg.Storage.Type)

	// Watch for ConfigMap atomic updates every 30s, reloading cleanly in place.
	reloadTicker := time.NewTicker(30 * time.Second)
	defer reloadTicker.Stop()

	for {
		select {
		case <-ctx.Done():
		case <-server.Done():
		case <-reloadTicker.C:
			if !cfg.HasLoadedConfigurationBeenModified() {
				continue
			}
			next, err := loadStatusConfig(configPath, host, port)
			if err == nil {
				err = server.Reload(next, reconcileStatusStore)
			}
			if err != nil {
				if next != nil && next.Tunneling != nil {
					_ = next.Tunneling.Close()
				}
				logger.Error("status reload failed, keeping active config", "error", err)
				continue
			}
			cfg = next
			logger.Info("status plane reloaded", "endpoints", len(cfg.Endpoints))
			continue
		}
		err = server.Close()
		if err := store.Get().Save(); err != nil {
			logger.Warn("status store save on shutdown", "error", err)
		}
		store.Get().Close()
		return err
	}
}

const statusRetry = 30 * time.Second

// retry runs the status plane until ctx is done, waiting between attempts.
func retry(ctx context.Context, logger *slog.Logger, wait time.Duration, run func(context.Context) error) {
	for {
		err := run(ctx)
		if ctx.Err() != nil {
			return
		}
		logger.Error("status stopped, retrying", "error", err, "wait", wait)
		select {
		case <-ctx.Done():
			return
		case <-time.After(wait):
		}
	}
}

func configureStatusLogging() {
	lvl := os.Getenv("GATUS_LOG_LEVEL")
	if parsed, err := logr.LevelFromString(lvl); err == nil {
		logr.SetThreshold(parsed)
		return
	}
	logr.SetThreshold(logr.LevelInfo)
}

func loadStatusConfig(path, host string, port int) (*statuscfg.Config, error) {
	cfg, err := statuscfg.LoadConfiguration(path)
	if err != nil {
		return nil, fmt.Errorf("loading hanzo.ai/status config %q: %w", path, err)
	}
	if cfg.Web == nil {
		cfg.Web = statusweb.GetDefaultConfig()
	}
	// Pin strictly to loopback regardless of YAML web section.
	cfg.Web.Address = host
	cfg.Web.Port = port
	if cfg.Storage == nil {
		cfg.Storage = &statusstorage.Config{Type: statusstorage.TypeMemory}
	}
	if cfg.Storage.Type == "" {
		cfg.Storage.Type = statusstorage.TypeMemory
	}
	if err := cfg.Storage.ValidateAndSetDefaults(); err != nil {
		return nil, fmt.Errorf("validating hanzo.ai/status storage config: %w", err)
	}
	return cfg, nil
}

func initStatusStore(cfg *statuscfg.Config) error {
	if err := store.Initialize(cfg.Storage); err != nil {
		return fmt.Errorf("initializing hanzo.ai/status store: %w", err)
	}
	reconcileStatusStore(cfg)
	return nil
}

func reconcileStatusStore(cfg *statuscfg.Config) {
	keys := make([]string, 0, len(cfg.Endpoints)+len(cfg.ExternalEndpoints))
	for _, ep := range cfg.Endpoints {
		keys = append(keys, ep.Key())
	}
	for _, ee := range cfg.ExternalEndpoints {
		keys = append(keys, ee.Key())
	}
	for _, s := range cfg.Suites {
		for _, ep := range s.Endpoints {
			keys = append(keys, ep.Key())
		}
	}
	store.Get().DeleteAllEndpointStatusesNotInKeys(keys)
}
