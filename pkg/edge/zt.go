package edge

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/hanzozt/transport/v2"
	"github.com/hanzozt/transport/v2/dtls"
	"github.com/hanzozt/transport/v2/tcp"
	"github.com/hanzozt/transport/v2/tls"
	"github.com/hanzozt/transport/v2/transwarp"
	"github.com/hanzozt/transport/v2/transwarptls"
	"github.com/hanzozt/transport/v2/udp"
	"github.com/hanzozt/transport/v2/ws"
	"github.com/hanzozt/transport/v2/wss"
	"github.com/hanzozt/zt/v2/common/build"
	ztversion "github.com/hanzozt/zt/v2/common/version"
	"github.com/hanzozt/zt/v2/controller/quasarha"
	ztrouter "github.com/hanzozt/zt/v2/router"
	"github.com/hanzozt/zt/v2/router/env"
	ztrun "github.com/hanzozt/zt/v2/zt/run"
	"github.com/michaelquigley/pfxlog"
	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"
)

var (
	initZTOnce      sync.Once
	activeZTTracker atomic.Pointer[ZTRouterTracker]
)

type ztRouterLifecycleHook struct{}

func (ztRouterLifecycleHook) OnLifecycleEvent(event ztrouter.LifecycleEvent, r *ztrouter.Router, _ *env.Config) {
	if event != ztrouter.LifecycleEventStart || r == nil {
		return
	}
	if tracker := activeZTTracker.Load(); tracker != nil {
		tracker.SetRouter(r)
	}
}

func initZTRuntime() {
	initZTOnce.Do(func() {
		opts := pfxlog.DefaultOptions().SetTrimPrefix("github.com/hanzozt/").NoColor()
		pfxlog.GlobalInit(logrus.InfoLevel, opts)
		pfxlog.SetFormatter(&logrus.JSONFormatter{TimestampFormat: "2006-01-02T15:04:05.000Z"})

		transport.AddAddressParser(tls.AddressParser{})
		transport.AddAddressParser(dtls.AddressParser{})
		transport.AddAddressParser(tcp.AddressParser{})
		transport.AddAddressParser(transwarp.AddressParser{})
		transport.AddAddressParser(transwarptls.AddressParser{})
		transport.AddAddressParser(udp.AddressParser{})
		transport.AddAddressParser(ws.AddressParser{})
		transport.AddAddressParser(wss.AddressParser{})

		build.InitBuildInfo(ztversion.GetCmdBuildInfo())
		ztrouter.GlobalLifecycleNotifier.AddListener(ztRouterLifecycleHook{})
	})
}

// RunZT embeds github.com/hanzozt/zt/v2 directly in-process as an orthogonal
// Zero Trust fabric plane (always-on local edge router via ZT_EDGE_CONFIG +
// native hanzod Quasar HA active-standby controller via HA_ENDPOINTS), with
// zero duplicated ZT code.
func RunZT(ctx context.Context, logger *slog.Logger) error {
	return runZT(ctx, logger, nil, nil)
}

func runZT(ctx context.Context, logger *slog.Logger, sdkDrain <-chan struct{}, tracker *ZTRouterTracker) error {
	initZTRuntime()
	if logger == nil {
		logger = slog.Default()
	}

	ztHome := strings.TrimSpace(os.Getenv("ZT_HOME"))
	if ztHome == "" {
		return fmt.Errorf("ZT_HOME is required when zt plane is enabled")
	}

	if tracker != nil {
		activeZTTracker.Store(tracker)
		defer func() {
			tracker.ClearRouter()
			activeZTTracker.CompareAndSwap(tracker, nil)
		}()
	}

	logger.Info("zt plane starting",
		"zt_home", ztHome,
		"zt_edge_config", strings.TrimSpace(os.Getenv("ZT_EDGE_CONFIG")),
		"quasar_ha", quasarha.Enabled(),
		"lease_key", firstNonEmpty(os.Getenv("HA_LEASE_KEY"), quasarha.DefaultLeaseKey),
		"node_addr", firstNonEmpty(os.Getenv("HA_NODE_ADDR"), os.Getenv("ZT_CTRL_ADVERTISED_ADDRESS")),
	)

	cmd := &cobra.Command{Use: "controller"}
	cmd.SetContext(ctx)

	opts := ztrun.Options{
		SDKDrain:             sdkDrain,
		DisableSignalHandler: true,
		LogFormatter:         "json",
		CliAgentEnabled:      envBool("EDGE_ZT_CLI_AGENT", true),
	}
	if err := ztrun.Controller(cmd, opts); err != nil && ctx.Err() == nil {
		return err
	}
	logger.Info("zt plane stopped")
	return nil
}
