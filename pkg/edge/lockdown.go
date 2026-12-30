package edge

import (
	"fmt"
	"net"
	"net/netip"
	"net/url"
	"strings"
)

// ValidateLoopbackAddr verifies that host:port binds strictly to loopback
// (127.0.0.1, ::1, or localhost) with a valid port.
func ValidateLoopbackAddr(addr string) error {
	host, port, err := net.SplitHostPort(strings.TrimSpace(addr))
	if err != nil {
		return fmt.Errorf("invalid host:port %q: %w", addr, err)
	}
	if port == "" {
		return fmt.Errorf("missing port in %q", addr)
	}
	if !isLoopbackHost(host) {
		return fmt.Errorf("non-loopback host %q is forbidden", host)
	}
	return nil
}

// ValidateZTBackendURL enforces the Zero-Trust edge lockdown invariant:
// every backend URL dialed by hanzo-edge MUST target either loopback
// (127.0.0.1 / ::1 / localhost) or the Pure-PQ hanzozt fabric (*.zt / zt://).
// Direct Kubernetes cluster DNS (*.svc.cluster.local), internal hostnames,
// and RFC1918 LAN IPs are rejected fail-closed.
func ValidateZTBackendURL(rawURL string) error {
	s := strings.TrimSpace(rawURL)
	if scheme, host, ok := fastSplitURLSchemeHost(s); ok {
		if hasZTSchemeToken(scheme) {
			return nil
		}
		if isLoopbackHost(host) || hasZTSuffix(host) {
			return nil
		}
		return fmt.Errorf("backend host %q rejected: edge requires loopback or Pure-PQ hanzozt (*.zt / zt://) fabric", strings.ToLower(host))
	}
	u, err := url.Parse(s)
	if err != nil {
		return fmt.Errorf("invalid backend URL %q: %w", rawURL, err)
	}
	if u.Scheme == "" {
		return fmt.Errorf("backend URL %q missing scheme", rawURL)
	}
	host := strings.ToLower(strings.TrimSpace(u.Hostname()))
	if host == "" {
		return fmt.Errorf("backend URL %q missing host", rawURL)
	}
	if hasZTSchemeToken(u.Scheme) {
		return nil
	}
	if isLoopbackHost(host) {
		return nil
	}
	if strings.HasSuffix(host, ".zt") {
		return nil
	}
	return fmt.Errorf("backend host %q rejected: edge requires loopback or Pure-PQ hanzozt (*.zt / zt://) fabric", host)
}

// ValidateZTBackendAddr enforces the Zero-Trust edge lockdown invariant on a
// TCP backend address (host:port or zt://<svc>): every backend dialed MUST
// target loopback or the Pure-PQ hanzozt (*.zt / zt://) fabric.
func ValidateZTBackendAddr(rawAddr string) error {
	s := strings.TrimSpace(rawAddr)
	if s == "" {
		return fmt.Errorf("empty backend address")
	}
	if strings.Contains(s, "://") {
		return ValidateZTBackendURL(s)
	}
	host := s
	if h, _, err := net.SplitHostPort(s); err == nil {
		host = h
	} else {
		host = strings.TrimPrefix(strings.TrimSuffix(s, "]"), "[")
	}
	if isLoopbackHost(host) || hasZTSuffix(host) {
		return nil
	}
	return fmt.Errorf("backend address %q rejected: edge requires loopback or Pure-PQ hanzozt (*.zt / zt://) fabric", strings.ToLower(host))
}

// ValidatePQBackendURL enforces zero-plaintext-HTTP on HTTP backend URLs when
// EDGE_REQUIRE_PQ / HANZO_ZAP_REQUIRE_PQ / INGRESS_REQUIRE_PQ is enabled.
// Allowed targets:
//   - Pure-PQ ZAP schemes (zap+pq://, zap+purepq://, zap+native+pq://, etc., including +zt variants)
//   - HTTPS / WSS (strict PQ TLS 1.3 via hanzo-ingress, including +zt variants)
//   - Strictly loopback HTTP (127.0.0.1 / ::1 / localhost) unless denyLoopbackHTTP is true
//
// Any non-loopback plaintext http://, h2c://, ws://, or zt:// (which normalizes
// to plaintext http://) is rejected fail-closed.
func ValidatePQBackendURL(rawURL string, denyLoopbackHTTP bool) error {
	s := strings.TrimSpace(rawURL)
	var scheme, host string
	if sc, h, ok := fastSplitURLSchemeHost(s); ok {
		scheme, host = sc, h
	} else {
		u, err := url.Parse(s)
		if err != nil {
			return fmt.Errorf("invalid backend URL %q: %w", rawURL, err)
		}
		scheme = u.Scheme
		host = u.Hostname()
	}
	normScheme := strings.ToLower(strings.TrimSpace(scheme))
	if normScheme == "" {
		return fmt.Errorf("backend URL %q missing scheme", rawURL)
	}
	host = strings.ToLower(strings.TrimSpace(host))
	if host == "" {
		return fmt.Errorf("backend URL %q missing host", rawURL)
	}
	if isPQEncryptedScheme(normScheme) {
		return nil
	}
	if (normScheme == "http" || normScheme == "h2c" || normScheme == "ws") &&
		!denyLoopbackHTTP && isLoopbackHost(host) {
		return nil
	}
	return fmt.Errorf("backend URL %q rejected: plaintext scheme %q to host %q forbidden when PQ transport is required (use zap+pq:// or https://)", rawURL, normScheme, host)
}

// BackendPolicy controls fail-closed runtime validation of dynamic ingress
// backend routes in hanzo-edge.
type BackendPolicy struct {
	StrictZT         bool
	RequirePQ        bool
	DenyLoopbackHTTP bool
}

// BackendPolicyFromConfig extracts the ingress backend enforcement policy from cfg.
func BackendPolicyFromConfig(cfg Config) BackendPolicy {
	return BackendPolicy{
		StrictZT:         cfg.StrictZT,
		RequirePQ:        cfg.RequirePQ,
		DenyLoopbackHTTP: cfg.DenyLoopbackHTTP,
	}
}

// ValidateHTTPBackendURL applies enabled StrictZT and RequirePQ invariants to
// an HTTP service backend URL.
func (p BackendPolicy) ValidateHTTPBackendURL(rawURL string) error {
	if p.StrictZT {
		if err := ValidateZTBackendURL(rawURL); err != nil {
			return err
		}
	}
	if p.RequirePQ {
		if err := ValidatePQBackendURL(rawURL, p.DenyLoopbackHTTP); err != nil {
			return err
		}
	}
	return nil
}

// ValidateTCPBackendAddr applies StrictZT validation to a TCP service backend address.
func (p BackendPolicy) ValidateTCPBackendAddr(addr string) error {
	if p.StrictZT {
		if err := ValidateZTBackendAddr(addr); err != nil {
			return err
		}
	}
	return nil
}

func hasZTSchemeToken(scheme string) bool {
	lower := strings.ToLower(strings.TrimSpace(scheme))
	if lower == "zt" {
		return true
	}
	if !strings.Contains(lower, "+") {
		return false
	}
	for _, tok := range strings.Split(lower, "+") {
		if tok == "zt" {
			return true
		}
	}
	return false
}

func stripZTScheme(scheme string) string {
	lower := strings.ToLower(strings.TrimSpace(scheme))
	if !strings.Contains(lower, "+") {
		return lower
	}
	parts := strings.Split(lower, "+")
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		if p != "" && p != "zt" {
			out = append(out, p)
		}
	}
	return strings.Join(out, "+")
}

func isPQEncryptedScheme(scheme string) bool {
	base := stripZTScheme(scheme)
	switch base {
	case "https", "wss", "zap", "zaps", "zap+pq", "zap+purepq", "zap+tls", "zap+native", "zap+native+pq":
		return true
	default:
		return false
	}
}

// fastSplitURLSchemeHost extracts scheme and hostname from clean authority URLs
// without allocating *url.URL. Any URL with control chars, userinfo, brackets,
// or ambiguous syntax falls back to url.Parse.
func fastSplitURLSchemeHost(s string) (scheme, host string, ok bool) {
	idx := strings.Index(s, "://")
	if idx <= 0 {
		return "", "", false
	}
	scheme = s[:idx]
	if !validURLScheme(scheme) {
		return "", "", false
	}
	rest := s[idx+3:]
	// Reject control characters anywhere in the URL.
	for i := 0; i < len(rest); i++ {
		if rest[i] < 0x20 || rest[i] == 0x7f || rest[i] == ' ' {
			return "", "", false
		}
	}
	// Authority ends at '/', '?', or '#'.
	auth := rest
	if i := strings.IndexAny(rest, "/?#"); i >= 0 {
		auth = rest[:i]
	}
	if auth == "" || strings.IndexByte(auth, '@') >= 0 || strings.IndexByte(auth, '[') >= 0 {
		return "", "", false
	}
	host = auth
	if ci := strings.IndexByte(auth, ':'); ci >= 0 {
		port := auth[ci+1:]
		for i := 0; i < len(port); i++ {
			if port[i] < '0' || port[i] > '9' {
				return "", "", false
			}
		}
		host = auth[:ci]
	}
	if host == "" {
		return "", "", false
	}
	return scheme, host, true
}

func validURLScheme(s string) bool {
	c0 := s[0]
	if !((c0 >= 'a' && c0 <= 'z') || (c0 >= 'A' && c0 <= 'Z')) {
		return false
	}
	for i := 1; i < len(s); i++ {
		c := s[i]
		if !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '+' || c == '-' || c == '.') {
			return false
		}
	}
	return true
}

func hasZTSuffix(host string) bool {
	n := len(host)
	return n >= 3 && host[n-3] == '.' && (host[n-2] == 'z' || host[n-2] == 'Z') && (host[n-1] == 't' || host[n-1] == 'T')
}

func isLoopbackHost(host string) bool {
	h := strings.TrimSpace(host)
	if strings.EqualFold(h, "localhost") {
		return true
	}
	addr, err := netip.ParseAddr(h)
	return err == nil && addr.IsLoopback()
}
