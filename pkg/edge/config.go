// Package edge composes Hanzo's sovereign edge planes—hanzoai/ingress,
// hanzoai/status, hanzoai/egress, hanzozt/zt, and hanzoai/fabric (*.zt)—into
// a single cloud-agnostic Go 1.27.1 binary with zero external tunnel SDK dependencies.
package edge

import (
	"fmt"
	"os"
	"strings"
)

// Config controls which orthogonal Hanzo edge planes run inside hanzo-edge.
type Config struct {
	// IngressArgs passes CLI args (e.g. --configFile=...) to hanzo.ai/ingress.
	IngressEnabled bool
	IngressArgs    []string

	// Status embeds hanzo.ai/status directly in-process bound strictly to loopback.
	StatusEnabled    bool
	StatusConfigPath string
	StatusListenAddr string // Must be loopback (default 127.0.0.1:8096).

	// Egress embeds github.com/hanzoai/egress directly in-process when enabled.
	EgressEnabled bool
	EgressArgs    []string

	// ZT embeds github.com/hanzozt/zt/v2 directly in-process (always-on node-local
	// edge router + hanzod Quasar HA active-standby controller) when enabled.
	ZTEnabled bool
	ZTHome    string

	// StrictZT enforces fail-closed *.zt / loopback validation on backend URLs.
	StrictZT bool

	// RequirePQ enforces fail-closed zero-plaintext-HTTP validation on dynamic
	// backend URLs and propagates INGRESS_REQUIRE_PQ=true to the embedded
	// ingress plane (EDGE_REQUIRE_PQ / HANZO_ZAP_REQUIRE_PQ / INGRESS_REQUIRE_PQ).
	RequirePQ bool

	// DenyLoopbackHTTP forbids plaintext http:// even to loopback addresses when
	// RequirePQ is enabled (EDGE_DENY_LOOPBACK_HTTP / INGRESS_DENY_LOOPBACK_HTTP).
	DenyLoopbackHTTP bool
}

// ConfigFromEnv builds an edge Config from environment variables and CLI args.
func ConfigFromEnv(args []string) (Config, error) {
	cfg := Config{
		IngressEnabled:   envBool("EDGE_INGRESS_ENABLED", hasConfigFlag(args) || os.Getenv("EDGE_INGRESS_CONFIG") != ""),
		IngressArgs:      args,
		StatusEnabled:    envBool("EDGE_STATUS_ENABLED", firstNonEmpty(os.Getenv("EDGE_STATUS_CONFIG"), os.Getenv("GATUS_CONFIG_PATH")) != ""),
		StatusConfigPath: firstNonEmpty(os.Getenv("EDGE_STATUS_CONFIG"), os.Getenv("GATUS_CONFIG_PATH")),
		StatusListenAddr: firstNonEmpty(os.Getenv("EDGE_STATUS_LISTEN"), "127.0.0.1:8096"),
		EgressEnabled:    envBool("EDGE_EGRESS_ENABLED", false),
		ZTEnabled:        envBool("EDGE_ZT_ENABLED", false),
		ZTHome:           strings.TrimSpace(os.Getenv("ZT_HOME")),
		StrictZT:         envBool("EDGE_STRICT_ZT", true),
		RequirePQ:        requirePQFromEnv(),
		DenyLoopbackHTTP: denyLoopbackHTTPFromEnv(),
	}
	if !hasConfigFlag(cfg.IngressArgs) && os.Getenv("EDGE_INGRESS_CONFIG") != "" {
		cfg.IngressArgs = append([]string{"--configFile=" + os.Getenv("EDGE_INGRESS_CONFIG")}, cfg.IngressArgs...)
	}
	if err := cfg.Validate(); err != nil {
		return Config{}, err
	}
	return cfg, nil
}

// Validate enforces fail-closed security invariants before any plane binds a socket.
func (c Config) Validate() error {
	if !c.IngressEnabled && !c.StatusEnabled && !c.EgressEnabled && !c.ZTEnabled {
		return fmt.Errorf("at least one edge plane (ingress, status, egress, or zt) must be enabled")
	}
	if c.StatusEnabled {
		if strings.TrimSpace(c.StatusConfigPath) == "" {
			return fmt.Errorf("EDGE_STATUS_CONFIG (or GATUS_CONFIG_PATH) is required when status plane is enabled")
		}
		if err := ValidateLoopbackAddr(c.StatusListenAddr); err != nil {
			return fmt.Errorf("status plane listen address must be loopback: %w", err)
		}
	}
	if c.ZTEnabled {
		if strings.TrimSpace(c.ZTHome) == "" && strings.TrimSpace(os.Getenv("ZT_HOME")) == "" {
			return fmt.Errorf("ZT_HOME is required when zt plane is enabled")
		}
	}
	return nil
}

func envBool(key string, fallback bool) bool {
	v := strings.TrimSpace(strings.ToLower(os.Getenv(key)))
	switch v {
	case "1", "true", "yes", "on":
		return true
	case "0", "false", "no", "off":
		return false
	default:
		return fallback
	}
}

func requirePQFromEnv() bool {
	return envBool("EDGE_REQUIRE_PQ", false) ||
		envBool("HANZO_ZAP_REQUIRE_PQ", false) ||
		envBool("INGRESS_REQUIRE_PQ", false)
}

func denyLoopbackHTTPFromEnv() bool {
	return envBool("EDGE_DENY_LOOPBACK_HTTP", false) ||
		envBool("INGRESS_DENY_LOOPBACK_HTTP", false)
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if strings.TrimSpace(v) != "" {
			return strings.TrimSpace(v)
		}
	}
	return ""
}

func hasConfigFlag(args []string) bool {
	for _, a := range args {
		if a == "--configFile" || strings.HasPrefix(a, "--configFile=") || strings.HasPrefix(a, "--configfile=") {
			return true
		}
	}
	return false
}
