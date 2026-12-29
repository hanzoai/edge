package edge

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"strings"
	"sync"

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
	ztrun "github.com/hanzozt/zt/v2/zt/run"
	"github.com/michaelquigley/pfxlog"
	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"
)

var initZTOnce sync.Once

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
	})
}

// RunZT embeds github.com/hanzozt/zt/v2 directly in-process as an orthogonal
// Zero Trust fabric plane (always-on local edge router via ZT_EDGE_CONFIG +
// native hanzod Quasar HA active-standby controller via HA_ENDPOINTS), with
// zero duplicated ZT code.
func RunZT(ctx context.Context, logger *slog.Logger) error {
	return runZT(ctx, logger, nil)
}

func runZT(ctx context.Context, logger *slog.Logger, sdkDrain <-chan struct{}) error {
	initZTRuntime()
	if logger == nil {
		logger = slog.Default()
	}

	ztHome := strings.TrimSpace(os.Getenv("ZT_HOME"))
	if ztHome == "" {
		return fmt.Errorf("ZT_HOME is required when zt plane is enabled")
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
		SDKDrain:        sdkDrain,
		LogFormatter:    "json",
		CliAgentEnabled: envBool("EDGE_ZT_CLI_AGENT", true),
	}
	if err := ztrun.Controller(cmd, opts); err != nil && ctx.Err() == nil {
		return err
	}
	logger.Info("zt plane stopped")
	return nil
}
