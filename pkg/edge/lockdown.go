package edge

import (
	"fmt"
	"net"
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
	u, err := url.Parse(strings.TrimSpace(rawURL))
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
	if u.Scheme == "zt" {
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

func isLoopbackHost(host string) bool {
	h := strings.ToLower(strings.TrimSpace(host))
	if h == "localhost" {
		return true
	}
	ip := net.ParseIP(h)
	return ip != nil && ip.IsLoopback()
}
