package edge

import (
	"errors"
	"fmt"
	"net/url"
	"strings"
)

// ErrPlaintextHTTPForbidden is returned fail-closed when Strict Pure-PQ
// transport enforcement is active (the default) and a dynamic backend uses
// non-loopback plaintext HTTP (http://, h2c://, ws://, zt://).
var ErrPlaintextHTTPForbidden = errors.New("edge: plaintext HTTP backend forbidden when PQ transport is required")

// ErrZapHTTPForbidden is returned unconditionally whenever legacy ZAP-HTTP/1.0
// (zap-http://, zaphttp://, zap+http://, or INGRESS_ZAP_PROTOCOL=http/zap-http)
// is configured. Pure Native Binary PQ ZAP (OpRequest 0x82 / OpResponse 0x83 /
// StreamFrame 0x84 over Strict Pure-PQ mTLS 1.3) is the ONLY ZAP transport.
var ErrZapHTTPForbidden = errors.New("edge: legacy ZAP-HTTP/1.0 transport is removed and strictly forbidden; use Pure Native Binary PQ ZAP")

// IsZapHTTPScheme reports whether scheme designates the deleted legacy
// ZAP-HTTP/1.0 transport (zap-http, zaphttp, zap+http, including +zt variants).
func IsZapHTTPScheme(scheme string) bool {
	base := stripZTScheme(scheme)
	switch base {
	case "zap-http", "zaphttp", "zap+http", "zap-http+pq", "zap+http+pq", "zaphttp+pq":
		return true
	default:
		return false
	}
}

// IsNativePQZAPScheme reports whether scheme designates Pure Native Zero-Copy
// Binary PQ ZAP (MsgTypeOpRequest 0x82 / MsgTypeOpResponse 0x83 /
// MsgTypeStreamFrame 0x84 over Strict Pure-PQ mTLS 1.3 ML-KEM-1024 + ML-DSA).
func IsNativePQZAPScheme(scheme string) bool {
	base := stripZTScheme(scheme)
	switch base {
	case "zap", "zaps", "zap+pq", "zap+purepq", "zap+tls", "zap+native", "zap+native+pq":
		return true
	default:
		return false
	}
}

// IsPQHTTPScheme reports whether scheme designates PQ HTTP (https:// or wss://
// over Strict Pure-PQ TLS 1.3 ML-KEM-1024 + ML-DSA — our ONLY HTTP transport,
// zero plaintext http://).
func IsPQHTTPScheme(scheme string) bool {
	base := stripZTScheme(scheme)
	return base == "https" || base == "wss"
}

func extractURLSchemeHost(rawURL string) (scheme, host string, err error) {
	s := strings.TrimSpace(rawURL)
	if sc, h, ok := fastSplitURLSchemeHost(s); ok {
		return asciiLowerIfNeeded(sc), asciiLowerIfNeeded(h), nil
	}
	u, err := url.Parse(s)
	if err != nil {
		return "", "", fmt.Errorf("invalid backend URL %q: %w", rawURL, err)
	}
	return asciiLowerIfNeeded(strings.TrimSpace(u.Scheme)), asciiLowerIfNeeded(strings.TrimSpace(u.Hostname())), nil
}

// ValidateNoZapHTTPURL unconditionally rejects legacy ZAP-HTTP/1.0 backend URLs
// even when RequirePQ or StrictZT is disabled.
func ValidateNoZapHTTPURL(rawURL string) error {
	scheme, host, err := extractURLSchemeHost(rawURL)
	if err != nil {
		return err
	}
	if IsZapHTTPScheme(scheme) {
		return fmt.Errorf("%w: backend URL %q (scheme=%q host=%q)", ErrZapHTTPForbidden, rawURL, scheme, host)
	}
	return nil
}

// ValidateZapProtocolEnv rejects legacy INGRESS_ZAP_PROTOCOL values (such as
// "http", "zap-http", "zaphttp") fail-closed unconditionally. Only empty or
// "native" is permitted.
func ValidateZapProtocolEnv(raw string) error {
	proto := strings.ToLower(strings.TrimSpace(raw))
	if proto == "" || proto == "native" {
		return nil
	}
	return fmt.Errorf("%w: INGRESS_ZAP_PROTOCOL=%q (only native binary PQ ZAP is supported)", ErrZapHTTPForbidden, raw)
}

// ValidatePQBackendURL enforces zero-plaintext-HTTP and zero-ZAP-HTTP on
// dynamic ingress backend URLs:
//
//   - PQ ZAP  (zap://, zap+pq://, zap+purepq://, zap+native://, zap+native+pq://,
//     including +zt variants) -> ALLOWED (Pure Native Binary PQ ZAP over Strict
//     Pure-PQ mTLS 1.3 ML-KEM-1024 + ML-DSA).
//   - PQ HTTP (https://, wss://, including +zt variants) -> ALLOWED (Strict
//     Pure-PQ TLS 1.3 ML-KEM-1024 + ML-DSA, e.g. zt-api / zt-edge-wss).
//   - Loopback HTTP (http://127.0.0.1, http://[::1], http://localhost) ->
//     ALLOWED unless denyLoopbackHTTP is true (e.g. embedded status plane).
//   - Legacy ZAP-HTTP/1.0 (zap-http://, zaphttp://, zap+http://) ->
//     REJECTED FAIL-CLOSED UNCONDITIONALLY (ErrZapHTTPForbidden).
//   - Non-loopback plaintext HTTP (http://, h2c://, ws://, zt://) ->
//     REJECTED FAIL-CLOSED (ErrPlaintextHTTPForbidden).
func ValidatePQBackendURL(rawURL string, denyLoopbackHTTP bool) error {
	normScheme, host, err := extractURLSchemeHost(rawURL)
	if err != nil {
		return err
	}
	if normScheme == "" {
		return fmt.Errorf("backend URL %q missing scheme", rawURL)
	}
	if host == "" {
		return fmt.Errorf("backend URL %q missing host", rawURL)
	}
	if IsZapHTTPScheme(normScheme) {
		return fmt.Errorf("%w: backend URL %q", ErrZapHTTPForbidden, rawURL)
	}
	if IsNativePQZAPScheme(normScheme) || IsPQHTTPScheme(normScheme) {
		return nil
	}
	if (normScheme == "http" || normScheme == "h2c" || normScheme == "ws") &&
		!denyLoopbackHTTP && isLoopbackHost(host) {
		return nil
	}
	return fmt.Errorf("%w: backend URL %q uses plaintext scheme %q to host %q (use zap+pq:// / zap+native+pq:// or PQ https://)",
		ErrPlaintextHTTPForbidden, rawURL, normScheme, host)
}

// IsQuasarHAService reports whether a dynamic ingress service name belongs to
// the trusted in-cluster QuasarHA provider (e.g. "zt-ctrl-api@quasarha",
// "zt-ctrl-plane@quasarha", "pg-zap@quasarha", "pg-rw@quasarha", "kv@quasarha",
// "git-http@quasarha").
//
// QuasarHA routes Pure-PQ TLS/ZAP connections directly to leader-elected pod
// and ClusterIP endpoints (10.42.x.x / 10.43.x.x) in order to bootstrap the
// Zero-Trust control plane itself and fence active HA writers. Those targets
// cannot traverse *.zt before ZT has bootstrapped, so StrictZT host filtering
// exempts @quasarha services while keeping RequirePQ and the unconditional
// ZAP-HTTP/1.0 and NIST P-256 bans enforced.
const quasarHAServiceSuffix = "@quasarha"

func IsQuasarHAService(serviceName string) bool {
	s := strings.TrimSpace(serviceName)
	return len(s) >= len(quasarHAServiceSuffix) &&
		strings.EqualFold(s[len(s)-len(quasarHAServiceSuffix):], quasarHAServiceSuffix)
}

// ForService returns the effective BackendPolicy for the named dynamic
// service. Trusted @quasarha leader-routed services are exempt from StrictZT
// host filtering while retaining RequirePQ, DenyLoopbackHTTP, and the
// unconditional bans on ZAP-HTTP/1.0 and NIST P-256.
func (p BackendPolicy) ForService(serviceName string) BackendPolicy {
	if IsQuasarHAService(serviceName) {
		p.StrictZT = false
	}
	return p
}

// ValidateHTTPBackendURL applies unconditional ZAP-HTTP prohibition plus
// enabled StrictZT and RequirePQ invariants to an HTTP service backend URL
// using a single URL parse.
func (p BackendPolicy) ValidateHTTPBackendURL(rawURL string) error {
	scheme, host, err := extractURLSchemeHost(rawURL)
	if err != nil {
		return err
	}
	if IsZapHTTPScheme(scheme) {
		return fmt.Errorf("%w: backend URL %q (scheme=%q host=%q)", ErrZapHTTPForbidden, rawURL, scheme, host)
	}
	if p.StrictZT {
		if scheme == "" {
			return fmt.Errorf("backend URL %q missing scheme", rawURL)
		}
		if host == "" {
			return fmt.Errorf("backend URL %q missing host", rawURL)
		}
		if !hasZTSchemeToken(scheme) && !isLoopbackHost(host) && !hasZTSuffix(host) {
			return fmt.Errorf("backend host %q rejected: edge requires loopback or Pure-PQ hanzozt (*.zt / zt://) fabric", host)
		}
	}
	if p.RequirePQ {
		if scheme == "" {
			return fmt.Errorf("backend URL %q missing scheme", rawURL)
		}
		if host == "" {
			return fmt.Errorf("backend URL %q missing host", rawURL)
		}
		if IsNativePQZAPScheme(scheme) || IsPQHTTPScheme(scheme) {
			return nil
		}
		if (scheme == "http" || scheme == "h2c" || scheme == "ws") &&
			!p.DenyLoopbackHTTP && isLoopbackHost(host) {
			return nil
		}
		return fmt.Errorf("%w: backend URL %q uses plaintext scheme %q to host %q (use zap+pq:// / zap+native+pq:// or PQ https://)",
			ErrPlaintextHTTPForbidden, rawURL, scheme, host)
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
