// Package edge composes Hanzo's sovereign edge planes—hanzoai/ingress,
// hanzoai/status, hanzoai/egress, hanzozt/zt, and hanzoai/fabric (*.zt)—into
// a single cloud-agnostic Go 1.27.1 binary with zero external tunnel SDK dependencies.
package edge

import (
	"fmt"
	"os"
	"strings"
	"time"
)

// DefaultDrainDelay is the default duration hanzo-edge continues serving
// in-flight HTTP, ZAP, and ZT connections after SIGTERM/SIGINT flips readiness
// to 503 and disables keep-alives.
const DefaultDrainDelay = 15 * time.Second

// EnvDrainDelay overrides DefaultDrainDelay via a Go duration string (e.g. "15s", "0s").
const EnvDrainDelay = "EDGE_DRAIN_DELAY"

// DefaultDrainTimeout is the Stage 1 ceiling waiting for traffic planes
// (ingress and egress) to finish draining in-flight streams before Stage 2
// shuts down infrastructure planes (status and zt).
const DefaultDrainTimeout = 45 * time.Second

// EnvDrainTimeout overrides DefaultDrainTimeout via a positive Go duration string (e.g. "45s").
const EnvDrainTimeout = "EDGE_DRAIN_TIMEOUT"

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
	// backend URLs and propagates INGRESS_REQUIRE_PQ to the embedded ingress
	// plane. Defaults to true (Strict Pure-PQ); disabling requires explicit
	// opt-in via EDGE_ALLOW_PLAINTEXT_HTTP=true, INGRESS_ALLOW_PLAINTEXT_HTTP=true,
	// EDGE_REQUIRE_PQ=false, HANZO_ZAP_REQUIRE_PQ=false, or INGRESS_REQUIRE_PQ=false.
	RequirePQ bool

	// DenyLoopbackHTTP forbids plaintext http:// even to loopback addresses when
	// RequirePQ is enabled (EDGE_DENY_LOOPBACK_HTTP / INGRESS_DENY_LOOPBACK_HTTP).
	DenyLoopbackHTTP bool

	// AllowHybridCrypto opts in to hybrid PQ TLS 1.3 (X25519MLKEM768) in
	// addition to pure MLKEM1024 (HANZO_ALLOW_HYBRID_CRYPTO=true).
	// NIST P-256 remains strictly banned unconditionally.
	AllowHybridCrypto bool

	// AllowLegacyCrypto opts in to non-P256 classical TLS 1.3 curves (X25519,
	// CurveP384) and non-P256 classical certificates (HANZO_ALLOW_LEGACY_CRYPTO=true).
	// NIST P-256 remains strictly banned unconditionally.
	AllowLegacyCrypto bool

	// DrainDelay is the graceful drain window held after SIGTERM/SIGINT flips
	// readiness to 503 before canceling serving planes. Defaults to
	// DefaultDrainDelay (15s) via ConfigFromEnv; zero disables extra wait.
	DrainDelay time.Duration

	// DrainTimeout bounds Stage 1 shutdown waiting for ingress and egress to
	// drain in-flight connections before Stage 2 cancels status and zt.
	// Zero defaults to DefaultDrainTimeout (45s).
	DrainTimeout time.Duration
}

// ConfigFromEnv builds an edge Config from environment variables and CLI args.
func ConfigFromEnv(args []string) (Config, error) {
	drainDelay, err := drainDelayFromEnv()
	if err != nil {
		return Config{}, err
	}
	drainTimeout, err := drainTimeoutFromEnv()
	if err != nil {
		return Config{}, err
	}
	cfg := Config{
		IngressEnabled:    envBool("EDGE_INGRESS_ENABLED", hasConfigFlag(args) || os.Getenv("EDGE_INGRESS_CONFIG") != ""),
		IngressArgs:       args,
		StatusEnabled:     envBool("EDGE_STATUS_ENABLED", firstNonEmpty(os.Getenv("EDGE_STATUS_CONFIG"), os.Getenv("GATUS_CONFIG_PATH")) != ""),
		StatusConfigPath:  firstNonEmpty(os.Getenv("EDGE_STATUS_CONFIG"), os.Getenv("GATUS_CONFIG_PATH")),
		StatusListenAddr:  firstNonEmpty(os.Getenv("EDGE_STATUS_LISTEN"), "127.0.0.1:8096"),
		EgressEnabled:     envBool("EDGE_EGRESS_ENABLED", false),
		ZTEnabled:         envBool("EDGE_ZT_ENABLED", false),
		ZTHome:            strings.TrimSpace(os.Getenv("ZT_HOME")),
		StrictZT:          envBool("EDGE_STRICT_ZT", true),
		RequirePQ:         requirePQFromEnv(),
		DenyLoopbackHTTP:  denyLoopbackHTTPFromEnv(),
		AllowHybridCrypto: allowHybridCryptoFromEnv(),
		AllowLegacyCrypto: allowLegacyCryptoFromEnv(),
		DrainDelay:        drainDelay,
		DrainTimeout:      drainTimeout,
	}
	if !hasConfigFlag(cfg.IngressArgs) && os.Getenv("EDGE_INGRESS_CONFIG") != "" {
		cfg.IngressArgs = append([]string{"--configFile=" + os.Getenv("EDGE_INGRESS_CONFIG")}, cfg.IngressArgs...)
	}
	if err := ValidateZapProtocolEnv(os.Getenv("INGRESS_ZAP_PROTOCOL")); err != nil {
		return Config{}, err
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
	if c.DrainDelay < 0 {
		return fmt.Errorf("%s must not be negative: %v", EnvDrainDelay, c.DrainDelay)
	}
	if c.DrainTimeout < 0 {
		return fmt.Errorf("%s must not be negative: %v", EnvDrainTimeout, c.DrainTimeout)
	}
	return nil
}

func drainDelayFromEnv() (time.Duration, error) {
	raw := strings.TrimSpace(os.Getenv(EnvDrainDelay))
	if raw == "" {
		return DefaultDrainDelay, nil
	}
	d, err := time.ParseDuration(raw)
	if err != nil {
		return 0, fmt.Errorf("invalid %s %q: %w", EnvDrainDelay, raw, err)
	}
	if d < 0 {
		return 0, fmt.Errorf("%s must not be negative: %v", EnvDrainDelay, d)
	}
	return d, nil
}

func drainTimeoutFromEnv() (time.Duration, error) {
	raw := strings.TrimSpace(os.Getenv(EnvDrainTimeout))
	if raw == "" {
		return DefaultDrainTimeout, nil
	}
	d, err := time.ParseDuration(raw)
	if err != nil {
		return 0, fmt.Errorf("invalid %s %q: %w", EnvDrainTimeout, raw, err)
	}
	if d <= 0 {
		return 0, fmt.Errorf("%s must be positive: %v", EnvDrainTimeout, d)
	}
	return d, nil
}

func envBool(key string, fallback bool) bool {
	if val, ok := envBoolState(key); ok {
		return val
	}
	return fallback
}

func envBoolState(key string) (val bool, set bool) {
	v := strings.TrimSpace(strings.ToLower(os.Getenv(key)))
	switch v {
	case "1", "true", "yes", "on":
		return true, true
	case "0", "false", "no", "off":
		return false, true
	default:
		return false, false
	}
}

func requirePQFromEnv() bool {
	if envBool("EDGE_ALLOW_PLAINTEXT_HTTP", false) ||
		envBool("INGRESS_ALLOW_PLAINTEXT_HTTP", false) {
		return false
	}
	for _, key := range []string{"EDGE_REQUIRE_PQ", "HANZO_ZAP_REQUIRE_PQ", "INGRESS_REQUIRE_PQ"} {
		if val, ok := envBoolState(key); ok {
			return val
		}
	}
	return true
}

func allowHybridCryptoFromEnv() bool {
	return envBool("HANZO_ALLOW_HYBRID_CRYPTO", false)
}

func allowLegacyCryptoFromEnv() bool {
	return envBool("HANZO_ALLOW_LEGACY_CRYPTO", false)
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
