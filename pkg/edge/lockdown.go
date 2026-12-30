package edge

import (
	"crypto/ecdh"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"fmt"
	"net"
	"net/netip"
	"net/url"
	"strings"
)

// ErrP256Forbidden is returned unconditionally whenever NIST P-256
// (secp256r1 / tls.CurveP256 / tls.SecP256r1MLKEM768 / elliptic.P256()) is
// configured, offered, or negotiated — even if HANZO_ALLOW_HYBRID_CRYPTO=true
// or HANZO_ALLOW_LEGACY_CRYPTO=true is set.
var ErrP256Forbidden = errors.New("edge: NIST P-256 (secp256r1) is strictly banned unconditionally")

// ErrPurePQRequired is returned when Strict Pure-PQ (the default) rejects a
// hybrid or classical TLS curve or non-ML-DSA certificate without explicit
// HANZO_ALLOW_HYBRID_CRYPTO / HANZO_ALLOW_LEGACY_CRYPTO opt-in.
var ErrPurePQRequired = errors.New("edge: strict pure post-quantum TLS 1.3 (MLKEM1024 + ML-DSA) required")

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
// backend routes and TLS policy in hanzo-edge.
type BackendPolicy struct {
	StrictZT          bool
	RequirePQ         bool
	DenyLoopbackHTTP  bool
	AllowHybridCrypto bool
	AllowLegacyCrypto bool
}

// BackendPolicyFromConfig extracts the ingress backend enforcement policy from cfg.
func BackendPolicyFromConfig(cfg Config) BackendPolicy {
	return BackendPolicy{
		StrictZT:          cfg.StrictZT,
		RequirePQ:         cfg.RequirePQ,
		DenyLoopbackHTTP:  cfg.DenyLoopbackHTTP,
		AllowHybridCrypto: cfg.AllowHybridCrypto,
		AllowLegacyCrypto: cfg.AllowLegacyCrypto,
	}
}

// IsBannedP256Curve reports whether c is NIST P-256 (secp256r1) or a P-256
// hybrid KEM. NIST P-256 is strictly banned unconditionally in all modes.
func IsBannedP256Curve(c tls.CurveID) bool {
	return c == tls.CurveP256 || c == tls.SecP256r1MLKEM768
}

// IsBannedP256CurveName reports whether a curve name alias designates NIST
// P-256 (secp256r1) or a P-256 hybrid KEM.
func IsBannedP256CurveName(name string) bool {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "curvep256", "p256", "p-256", "secp256r1", "prime256v1", "secp256r1mlkem768", "p256mlkem768":
		return true
	default:
		return false
	}
}

// IsBannedP256PublicKey reports whether pub uses NIST P-256 (elliptic.P256() /
// ecdh.P256()).
func IsBannedP256PublicKey(pub any) bool {
	switch k := pub.(type) {
	case *ecdsa.PublicKey:
		return k != nil && k.Curve == elliptic.P256()
	case *ecdh.PublicKey:
		return k != nil && k.Curve() == ecdh.P256()
	default:
		return false
	}
}

func isMLDSACert(cert *x509.Certificate) bool {
	if cert == nil || cert.PublicKeyAlgorithm != x509.MLDSA {
		return false
	}
	switch cert.SignatureAlgorithm {
	case x509.MLDSA44, x509.MLDSA65, x509.MLDSA87:
		return true
	default:
		return false
	}
}

// ValidateTLSCurveName checks a configured curve name against the crypto policy.
// NIST P-256 is unconditionally rejected with ErrP256Forbidden even when
// allowHybrid or allowLegacy is true.
func ValidateTLSCurveName(name string, allowHybrid, allowLegacy bool) error {
	if IsBannedP256CurveName(name) {
		return fmt.Errorf("%w: curve %q", ErrP256Forbidden, name)
	}
	norm := strings.ToLower(strings.TrimSpace(name))
	switch norm {
	case "mlkem1024":
		return nil
	case "x25519mlkem768":
		if allowHybrid || allowLegacy {
			return nil
		}
		return fmt.Errorf("%w: hybrid curve %q requires HANZO_ALLOW_HYBRID_CRYPTO=true", ErrPurePQRequired, name)
	case "x25519", "curvep384", "secp384r1":
		if allowLegacy {
			return nil
		}
		return fmt.Errorf("%w: classical curve %q requires HANZO_ALLOW_LEGACY_CRYPTO=true", ErrPurePQRequired, name)
	default:
		return fmt.Errorf("%w: unsupported curve %q", ErrPurePQRequired, name)
	}
}

// ValidateTLSCurves checks a slice of tls.CurveID values against the crypto
// policy. NIST P-256 is unconditionally rejected with ErrP256Forbidden even
// when allowHybrid or allowLegacy is true.
func ValidateTLSCurves(curves []tls.CurveID, allowHybrid, allowLegacy bool) error {
	for _, c := range curves {
		if IsBannedP256Curve(c) {
			return fmt.Errorf("%w: curve %v", ErrP256Forbidden, c)
		}
		switch c {
		case tls.MLKEM1024:
		case tls.X25519MLKEM768:
			if !allowHybrid && !allowLegacy {
				return fmt.Errorf("%w: hybrid curve %v requires HANZO_ALLOW_HYBRID_CRYPTO=true", ErrPurePQRequired, c)
			}
		case tls.X25519, tls.CurveP384:
			if !allowLegacy {
				return fmt.Errorf("%w: classical curve %v requires HANZO_ALLOW_LEGACY_CRYPTO=true", ErrPurePQRequired, c)
			}
		default:
			return fmt.Errorf("%w: unsupported curve %v", ErrPurePQRequired, c)
		}
	}
	return nil
}

// ValidateCertificate enforces the edge certificate policy. NIST P-256
// (elliptic.P256() / ecdh.P256()) is unconditionally rejected with
// ErrP256Forbidden even when allowHybrid or allowLegacy is true. Under the
// Strict Pure-PQ default (!allowHybrid && !allowLegacy), FIPS 204 ML-DSA is
// required.
func ValidateCertificate(cert *x509.Certificate, allowHybrid, allowLegacy bool) error {
	if cert == nil {
		return fmt.Errorf("%w: nil certificate", ErrPurePQRequired)
	}
	if IsBannedP256PublicKey(cert.PublicKey) {
		return fmt.Errorf("%w: certificate %q uses NIST P-256 (elliptic.P256())", ErrP256Forbidden, cert.Subject.CommonName)
	}
	if !allowHybrid && !allowLegacy && !isMLDSACert(cert) {
		return fmt.Errorf("%w: certificate %q uses %v/%v, want FIPS 204 ML-DSA",
			ErrPurePQRequired, cert.Subject.CommonName, cert.PublicKeyAlgorithm, cert.SignatureAlgorithm)
	}
	return nil
}

// VerifyTLSState validates a negotiated tls.ConnectionState against the edge
// crypto policy. NIST P-256 curves and certificates are strictly banned
// unconditionally even when allowHybrid or allowLegacy is true.
func VerifyTLSState(st *tls.ConnectionState, allowHybrid, allowLegacy bool) error {
	if st == nil {
		return fmt.Errorf("%w: missing TLS connection state", ErrPurePQRequired)
	}
	if IsBannedP256Curve(st.CurveID) {
		return fmt.Errorf("%w: negotiated curve %v", ErrP256Forbidden, st.CurveID)
	}
	for _, cert := range st.PeerCertificates {
		if err := ValidateCertificate(cert, allowHybrid, allowLegacy); err != nil {
			return err
		}
	}
	for _, chain := range st.VerifiedChains {
		for _, cert := range chain {
			if err := ValidateCertificate(cert, allowHybrid, allowLegacy); err != nil {
				return err
			}
		}
	}
	for _, der := range st.LocalCertificate {
		parsed, err := x509.ParseCertificate(der)
		if err != nil {
			return fmt.Errorf("%w: parse local certificate: %v", ErrPurePQRequired, err)
		}
		if err := ValidateCertificate(parsed, allowHybrid, allowLegacy); err != nil {
			return err
		}
	}
	if st.Version != tls.VersionTLS13 {
		return fmt.Errorf("%w: negotiated TLS version 0x%04x, want TLS 1.3", ErrPurePQRequired, st.Version)
	}
	return ValidateTLSCurves([]tls.CurveID{st.CurveID}, allowHybrid, allowLegacy)
}

// CurvePreferencesForPolicy returns the permitted TLS 1.3 curve list for the
// given opt-in flags. Default is Strict Pure-PQ ([tls.MLKEM1024]). NIST P-256
// is NEVER included in any mode.
func CurvePreferencesForPolicy(allowHybrid, allowLegacy bool) []tls.CurveID {
	switch {
	case allowLegacy:
		return []tls.CurveID{tls.MLKEM1024, tls.X25519MLKEM768, tls.X25519, tls.CurveP384}
	case allowHybrid:
		return []tls.CurveID{tls.MLKEM1024, tls.X25519MLKEM768}
	default:
		return []tls.CurveID{tls.MLKEM1024}
	}
}

// HardenTLSConfig returns a cloned *tls.Config enforcing TLS 1.3, the edge
// curve policy (Strict Pure-PQ by default; hybrid/legacy require explicit
// opt-in), and an unconditional NIST P-256 ban on both curves and certificates.
func HardenTLSConfig(base *tls.Config, allowHybrid, allowLegacy bool) (*tls.Config, error) {
	c := base.Clone()
	if c == nil {
		c = &tls.Config{}
	}
	if len(c.CurvePreferences) > 0 {
		for _, cid := range c.CurvePreferences {
			if IsBannedP256Curve(cid) {
				return nil, fmt.Errorf("%w: CurvePreferences contains %v", ErrP256Forbidden, cid)
			}
		}
	}
	for ci, cert := range c.Certificates {
		for i, der := range cert.Certificate {
			parsed, err := x509.ParseCertificate(der)
			if err != nil {
				return nil, fmt.Errorf("%w: parse certificate[%d][%d]: %v", ErrPurePQRequired, ci, i, err)
			}
			if err := ValidateCertificate(parsed, allowHybrid, allowLegacy); err != nil {
				return nil, err
			}
		}
		if len(cert.Certificate) == 0 && cert.Leaf != nil {
			if err := ValidateCertificate(cert.Leaf, allowHybrid, allowLegacy); err != nil {
				return nil, err
			}
		}
	}

	c.MinVersion = tls.VersionTLS13
	c.MaxVersion = tls.VersionTLS13
	c.CurvePreferences = CurvePreferencesForPolicy(allowHybrid, allowLegacy)

	prevVerify := c.VerifyConnection
	c.VerifyConnection = func(cs tls.ConnectionState) error {
		if err := VerifyTLSState(&cs, allowHybrid, allowLegacy); err != nil {
			return err
		}
		if prevVerify != nil {
			return prevVerify(cs)
		}
		return nil
	}
	return c, nil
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
