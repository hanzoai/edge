package edge

import (
	"crypto/ecdsa"
	"crypto/ed25519"
	"crypto/elliptic"
	"crypto/mldsa"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"errors"
	"io"
	"log/slog"
	"math/big"
	"net"
	"os"
	"sync"
	"testing"
	"time"

	"hanzo.ai/ingress/pkg/config/dynamic"
	ingresstls "hanzo.ai/ingress/pkg/tls"
)

func TestValidatePQBackendURL(t *testing.T) {
	// PQ ZAP (Pure Native Binary PQ ZAP) + PQ HTTP (Strict Pure-PQ https/wss) + loopback HTTP.
	allowed := []string{
		"zap://cloud.zt:9653",
		"zap+pq://cloud.zt:9653",
		"zap+purepq://cloud.zt:9653",
		"zap+pq+zt://cloud:9653",
		"zap+native://gateway.zt:9653",
		"zap+native+pq://gateway.zt:9653",
		"https://s3.zt:9005",
		"https://127.0.0.1:1285",
		"https://127.0.0.1:3023",
		"https://api.hanzo.ai",
		"zt+https://s3:9005",
		"wss://stream.zt:8443",
		"http://127.0.0.1:8096",
		"http://[::1]:8096",
		"http://localhost:8096",
	}
	for _, u := range allowed {
		if err := ValidatePQBackendURL(u, false); err != nil {
			t.Errorf("ValidatePQBackendURL(%q, false) unexpected error: %v", u, err)
		}
	}

	// Differentiate PQ ZAP vs PQ HTTP cleanly.
	if !IsNativePQZAPScheme("zap+pq") || !IsNativePQZAPScheme("zap+native+pq") || IsNativePQZAPScheme("https") || IsNativePQZAPScheme("zap-http") {
		t.Fatal("IsNativePQZAPScheme misclassified scheme")
	}
	if !IsPQHTTPScheme("https") || !IsPQHTTPScheme("wss") || !IsPQHTTPScheme("zt+https") || IsPQHTTPScheme("http") || IsPQHTTPScheme("zap+pq") {
		t.Fatal("IsPQHTTPScheme misclassified scheme")
	}

	// Legacy ZAP-HTTP/1.0 is strictly forbidden unconditionally (even on loopback and even when RequirePQ=false).
	zapHTTPRejected := []string{
		"zap-http://cloud.zt:9653",
		"zaphttp://cloud.zt:9653",
		"zap+http://cloud.zt:9653",
		"zap-http+zt://cloud:9653",
		"zap-http://127.0.0.1:9653",
	}
	for _, u := range zapHTTPRejected {
		if err := ValidatePQBackendURL(u, false); !errors.Is(err, ErrZapHTTPForbidden) {
			t.Errorf("ValidatePQBackendURL(%q, false) = %v, want ErrZapHTTPForbidden", u, err)
		}
		if err := (BackendPolicy{StrictZT: false, RequirePQ: false}).ValidateHTTPBackendURL(u); !errors.Is(err, ErrZapHTTPForbidden) {
			t.Errorf("BackendPolicy(all false).ValidateHTTPBackendURL(%q) = %v, want ErrZapHTTPForbidden", u, err)
		}
	}

	// Non-loopback plaintext HTTP is rejected fail-closed with ErrPlaintextHTTPForbidden.
	plaintextRejected := []string{
		"http://s3-http.zt:9005",
		"http://10.0.0.19:19630",
		"http://explorer-api-lan.lux-mainnet.svc.cluster.local:8090",
		"http://127.0.0.1.evil.com:8096",
		"http://0.0.0.0:8096",
		"zt://s3-http:9005",
		"h2c://10.0.0.19:19630",
		"ws://s3-http.zt:9005",
	}
	for _, u := range plaintextRejected {
		if err := ValidatePQBackendURL(u, false); !errors.Is(err, ErrPlaintextHTTPForbidden) {
			t.Errorf("ValidatePQBackendURL(%q, false) = %v, want ErrPlaintextHTTPForbidden", u, err)
		}
	}
	for _, u := range []string{"://bad", "no-scheme.zt:9005"} {
		if err := ValidatePQBackendURL(u, false); err == nil {
			t.Errorf("ValidatePQBackendURL(%q, false) expected error, got nil", u)
		}
	}

	// denyLoopbackHTTP=true rejects even loopback plaintext HTTP.
	for _, u := range []string{"http://127.0.0.1:8096", "http://[::1]:8096", "http://localhost:8096"} {
		if err := ValidatePQBackendURL(u, true); !errors.Is(err, ErrPlaintextHTTPForbidden) {
			t.Errorf("ValidatePQBackendURL(%q, true) = %v, want ErrPlaintextHTTPForbidden", u, err)
		}
	}
	if err := ValidatePQBackendURL("zap+pq://cloud.zt:9653", true); err != nil {
		t.Errorf("ValidatePQBackendURL(zap+pq, true) unexpected error: %v", err)
	}
	if err := ValidatePQBackendURL("zap+native+pq://cloud.zt:9653", true); err != nil {
		t.Errorf("ValidatePQBackendURL(zap+native+pq, true) unexpected error: %v", err)
	}
	if err := ValidatePQBackendURL("https://s3.zt:9005", true); err != nil {
		t.Errorf("ValidatePQBackendURL(https, true) unexpected error: %v", err)
	}
}

func TestConfigFromEnvRejectsLegacyZapHTTPProtocol(t *testing.T) {
	for _, bad := range []string{"http", "zap-http", "zaphttp", "ZAP-HTTP"} {
		t.Run("reject_"+bad, func(t *testing.T) {
			t.Setenv("EDGE_INGRESS_ENABLED", "true")
			t.Setenv("INGRESS_ZAP_PROTOCOL", bad)
			if _, err := ConfigFromEnv(nil); !errors.Is(err, ErrZapHTTPForbidden) {
				t.Fatalf("INGRESS_ZAP_PROTOCOL=%q expected ErrZapHTTPForbidden, got %v", bad, err)
			}
		})
	}
	for _, okVal := range []string{"", "native", "NATIVE"} {
		t.Run("allow_"+okVal, func(t *testing.T) {
			t.Setenv("EDGE_INGRESS_ENABLED", "true")
			t.Setenv("INGRESS_ZAP_PROTOCOL", okVal)
			if _, err := ConfigFromEnv(nil); err != nil {
				t.Fatalf("INGRESS_ZAP_PROTOCOL=%q unexpected error: %v", okVal, err)
			}
		})
	}
}

func TestFilterDynamicConfiguration_QuarantinesZapHTTPUnconditionally(t *testing.T) {
	conf := dynamic.Configuration{
		HTTP: &dynamic.HTTPConfiguration{
			Services: map[string]*dynamic.Service{
				"legacy-zap-http": {
					LoadBalancer: &dynamic.ServersLoadBalancer{
						Servers: []dynamic.Server{
							{URL: "zap-http://cloud.zt:9653"},
							{URL: "zap+native+pq://cloud.zt:9653"},
						},
					},
				},
			},
		},
	}
	// Even with StrictZT=false and RequirePQ=false, legacy ZAP-HTTP is quarantined fail-closed!
	filtered, rejected := FilterDynamicConfiguration(conf, BackendPolicy{StrictZT: false, RequirePQ: false}, slog.New(slog.NewTextHandler(io.Discard, nil)))
	got := filtered.HTTP.Services["legacy-zap-http"].LoadBalancer.Servers
	if len(got) != 1 || got[0].URL != "zap+native+pq://cloud.zt:9653" {
		t.Fatalf("servers = %+v, want [zap+native+pq://cloud.zt:9653]", got)
	}
	if len(rejected) != 1 || !errors.Is(rejected[0].Reason, ErrZapHTTPForbidden) {
		t.Fatalf("rejected = %+v, want 1 ErrZapHTTPForbidden", rejected)
	}
}

func TestConfigFromEnvRequirePQAndEnvPropagation(t *testing.T) {
	t.Run("DefaultUnsetEnforcesStrictPurePQ", func(t *testing.T) {
		t.Setenv("EDGE_INGRESS_ENABLED", "true")
		t.Setenv("EDGE_REQUIRE_PQ", "")
		t.Setenv("HANZO_ZAP_REQUIRE_PQ", "")
		t.Setenv("INGRESS_REQUIRE_PQ", "")
		t.Setenv("EDGE_ALLOW_PLAINTEXT_HTTP", "")
		t.Setenv("INGRESS_ALLOW_PLAINTEXT_HTTP", "")
		t.Setenv("EDGE_DENY_LOOPBACK_HTTP", "")
		t.Setenv("INGRESS_DENY_LOOPBACK_HTTP", "")
		t.Setenv("HANZO_ALLOW_HYBRID_CRYPTO", "")
		t.Setenv("HANZO_ALLOW_LEGACY_CRYPTO", "")

		cfg, err := ConfigFromEnv([]string{"--configFile=/etc/hanzo-ingress/ingress.yaml"})
		if err != nil {
			t.Fatalf("ConfigFromEnv failed: %v", err)
		}
		if !cfg.RequirePQ {
			t.Fatal("expected cfg.RequirePQ default true when env is unset")
		}
		if !cfg.StrictZT {
			t.Fatal("expected cfg.StrictZT default true")
		}
		if cfg.AllowHybridCrypto || cfg.AllowLegacyCrypto {
			t.Fatalf("expected hybrid/legacy crypto default false, got hybrid=%v legacy=%v", cfg.AllowHybridCrypto, cfg.AllowLegacyCrypto)
		}
		propagateIngressPQEnv(BackendPolicyFromConfig(cfg))
		if got := os.Getenv("INGRESS_REQUIRE_PQ"); got != "true" {
			t.Fatalf("propagateIngressPQEnv did not set INGRESS_REQUIRE_PQ=true, got %q", got)
		}
	})

	for _, optOut := range []struct {
		name string
		env  string
		val  string
	}{
		{"EDGE_ALLOW_PLAINTEXT_HTTP", "EDGE_ALLOW_PLAINTEXT_HTTP", "true"},
		{"INGRESS_ALLOW_PLAINTEXT_HTTP", "INGRESS_ALLOW_PLAINTEXT_HTTP", "true"},
		{"EDGE_REQUIRE_PQ_false", "EDGE_REQUIRE_PQ", "false"},
		{"HANZO_ZAP_REQUIRE_PQ_false", "HANZO_ZAP_REQUIRE_PQ", "false"},
		{"INGRESS_REQUIRE_PQ_false", "INGRESS_REQUIRE_PQ", "false"},
	} {
		t.Run("ExplicitOptIn_"+optOut.name, func(t *testing.T) {
			t.Setenv("EDGE_INGRESS_ENABLED", "true")
			t.Setenv("EDGE_REQUIRE_PQ", "")
			t.Setenv("HANZO_ZAP_REQUIRE_PQ", "")
			t.Setenv("INGRESS_REQUIRE_PQ", "")
			t.Setenv("EDGE_ALLOW_PLAINTEXT_HTTP", "")
			t.Setenv("INGRESS_ALLOW_PLAINTEXT_HTTP", "")
			t.Setenv(optOut.env, optOut.val)

			cfg, err := ConfigFromEnv(nil)
			if err != nil {
				t.Fatalf("ConfigFromEnv failed: %v", err)
			}
			if cfg.RequirePQ {
				t.Fatalf("explicit opt-in %s=%s must set cfg.RequirePQ=false", optOut.env, optOut.val)
			}
			propagateIngressPQEnv(BackendPolicyFromConfig(cfg))
			if os.Getenv("INGRESS_REQUIRE_PQ") != "false" || os.Getenv("INGRESS_ALLOW_PLAINTEXT_HTTP") != "true" {
				t.Fatalf("expected INGRESS_REQUIRE_PQ=false and INGRESS_ALLOW_PLAINTEXT_HTTP=true, got %q / %q",
					os.Getenv("INGRESS_REQUIRE_PQ"), os.Getenv("INGRESS_ALLOW_PLAINTEXT_HTTP"))
			}
		})
	}

	for _, envVar := range []string{"EDGE_REQUIRE_PQ", "HANZO_ZAP_REQUIRE_PQ", "INGRESS_REQUIRE_PQ"} {
		t.Run(envVar, func(t *testing.T) {
			t.Setenv("EDGE_INGRESS_ENABLED", "true")
			t.Setenv("EDGE_REQUIRE_PQ", "")
			t.Setenv("HANZO_ZAP_REQUIRE_PQ", "")
			t.Setenv("INGRESS_REQUIRE_PQ", "")
			t.Setenv("EDGE_ALLOW_PLAINTEXT_HTTP", "")
			t.Setenv("INGRESS_ALLOW_PLAINTEXT_HTTP", "")
			t.Setenv("EDGE_DENY_LOOPBACK_HTTP", "")
			t.Setenv("INGRESS_DENY_LOOPBACK_HTTP", "")
			t.Setenv(envVar, "true")

			cfg, err := ConfigFromEnv([]string{"--configFile=/etc/hanzo-ingress/ingress.yaml"})
			if err != nil {
				t.Fatalf("ConfigFromEnv failed: %v", err)
			}
			if !cfg.RequirePQ {
				t.Fatalf("%s=true did not set cfg.RequirePQ", envVar)
			}
			if !cfg.StrictZT {
				t.Fatal("expected cfg.StrictZT default true")
			}

			// Verify propagation to INGRESS_REQUIRE_PQ for embedded ingress plane.
			t.Setenv("INGRESS_REQUIRE_PQ", "")
			propagateIngressPQEnv(BackendPolicyFromConfig(cfg))
			if got := os.Getenv("INGRESS_REQUIRE_PQ"); got != "true" {
				t.Fatalf("propagateIngressPQEnv did not set INGRESS_REQUIRE_PQ=true, got %q", got)
			}
		})
	}

	t.Run("DenyLoopbackPropagation", func(t *testing.T) {
		t.Setenv("EDGE_INGRESS_ENABLED", "true")
		t.Setenv("EDGE_REQUIRE_PQ", "true")
		t.Setenv("EDGE_ALLOW_PLAINTEXT_HTTP", "")
		t.Setenv("INGRESS_ALLOW_PLAINTEXT_HTTP", "")
		t.Setenv("EDGE_DENY_LOOPBACK_HTTP", "true")
		t.Setenv("INGRESS_REQUIRE_PQ", "")
		t.Setenv("INGRESS_DENY_LOOPBACK_HTTP", "")

		cfg, err := ConfigFromEnv(nil)
		if err != nil {
			t.Fatalf("ConfigFromEnv failed: %v", err)
		}
		if !cfg.RequirePQ || !cfg.DenyLoopbackHTTP {
			t.Fatalf("expected RequirePQ=true and DenyLoopbackHTTP=true, got %+v", cfg)
		}
		propagateIngressPQEnv(BackendPolicyFromConfig(cfg))
		if os.Getenv("INGRESS_REQUIRE_PQ") != "true" || os.Getenv("INGRESS_DENY_LOOPBACK_HTTP") != "true" {
			t.Fatalf("expected INGRESS_REQUIRE_PQ=true and INGRESS_DENY_LOOPBACK_HTTP=true, got %q / %q",
				os.Getenv("INGRESS_REQUIRE_PQ"), os.Getenv("INGRESS_DENY_LOOPBACK_HTTP"))
		}
	})
}

func TestFilterDynamicConfiguration_RequirePQAndStrictZT(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(io.Discard, nil))

	buildSampleConf := func() dynamic.Configuration {
		return dynamic.Configuration{
			HTTP: &dynamic.HTTPConfiguration{
				Services: map[string]*dynamic.Service{
					"s3-plaintext-zt": {
						LoadBalancer: &dynamic.ServersLoadBalancer{
							Servers: []dynamic.Server{
								{URL: "http://s3-http.zt:9005"},
							},
						},
					},
					"lan-plaintext": {
						LoadBalancer: &dynamic.ServersLoadBalancer{
							Servers: []dynamic.Server{
								{URL: "http://10.0.0.19:19630"},
							},
						},
					},
					"k8s-plaintext": {
						LoadBalancer: &dynamic.ServersLoadBalancer{
							Servers: []dynamic.Server{
								{URL: "http://explorer-api-lan.lux-mainnet.svc.cluster.local:8090"},
							},
						},
					},
					"mixed-s3": {
						LoadBalancer: &dynamic.ServersLoadBalancer{
							Servers: []dynamic.Server{
								{URL: "http://s3-http.zt:9005"},
								{URL: "zap+pq://s3.zt:9005"},
							},
						},
					},
					"cloud-zap-pq": {
						LoadBalancer: &dynamic.ServersLoadBalancer{
							Servers: []dynamic.Server{
								{URL: "zap+pq://cloud.zt:9653"},
							},
						},
					},
					"api-https-zt": {
						LoadBalancer: &dynamic.ServersLoadBalancer{
							Servers: []dynamic.Server{
								{URL: "https://api.zt:8443"},
							},
						},
					},
					"external-https": {
						LoadBalancer: &dynamic.ServersLoadBalancer{
							Servers: []dynamic.Server{
								{URL: "https://external.example.com:443"},
							},
						},
					},
					"status-loopback": {
						LoadBalancer: &dynamic.ServersLoadBalancer{
							Servers: []dynamic.Server{
								{URL: "http://127.0.0.1:8096"},
							},
						},
					},
				},
			},
			TCP: &dynamic.TCPConfiguration{
				Services: map[string]*dynamic.TCPService{
					"tcp-zt": {
						LoadBalancer: &dynamic.TCPServersLoadBalancer{
							Servers: []dynamic.TCPServer{{Address: "sql.zt:5432"}},
						},
					},
					"tcp-lan": {
						LoadBalancer: &dynamic.TCPServersLoadBalancer{
							Servers: []dynamic.TCPServer{{Address: "10.0.0.19:5432"}},
						},
					},
				},
			},
		}
	}

	t.Run("StrictZT_And_RequirePQ_Via_EDGE_REQUIRE_PQ", func(t *testing.T) {
		t.Setenv("EDGE_INGRESS_ENABLED", "true")
		t.Setenv("EDGE_STRICT_ZT", "true")
		t.Setenv("EDGE_REQUIRE_PQ", "true")
		t.Setenv("HANZO_ZAP_REQUIRE_PQ", "")
		t.Setenv("INGRESS_REQUIRE_PQ", "")

		cfg, err := ConfigFromEnv(nil)
		if err != nil {
			t.Fatalf("ConfigFromEnv: %v", err)
		}
		policy := BackendPolicyFromConfig(cfg)
		orig := buildSampleConf()

		// Concurrent calls against shared dynamic.Configuration must be race-free
		// and never mutate orig.
		var wg sync.WaitGroup
		for i := 0; i < 8; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				filtered, rejected := FilterDynamicConfiguration(orig, policy, logger)

				// Quarantined services must have 0 servers.
				for _, svc := range []string{"s3-plaintext-zt", "lan-plaintext", "k8s-plaintext", "external-https"} {
					if got := len(filtered.HTTP.Services[svc].LoadBalancer.Servers); got != 0 {
						t.Errorf("service %s should be quarantined (0 servers), got %d: %+v",
							svc, got, filtered.HTTP.Services[svc].LoadBalancer.Servers)
					}
				}
				// Mixed service keeps ONLY the zap+pq:// backend.
				mixed := filtered.HTTP.Services["mixed-s3"].LoadBalancer.Servers
				if len(mixed) != 1 || mixed[0].URL != "zap+pq://s3.zt:9005" {
					t.Errorf("mixed-s3 servers = %+v, want [zap+pq://s3.zt:9005]", mixed)
				}
				// Allowed services remain intact.
				for svc, wantURL := range map[string]string{
					"cloud-zap-pq":    "zap+pq://cloud.zt:9653",
					"api-https-zt":    "https://api.zt:8443",
					"status-loopback": "http://127.0.0.1:8096",
				} {
					srvs := filtered.HTTP.Services[svc].LoadBalancer.Servers
					if len(srvs) != 1 || srvs[0].URL != wantURL {
						t.Errorf("service %s servers = %+v, want [%s]", svc, srvs, wantURL)
					}
				}
				// TCP StrictZT quarantines tcp-lan and keeps tcp-zt.
				if len(filtered.TCP.Services["tcp-lan"].LoadBalancer.Servers) != 0 {
					t.Errorf("tcp-lan should be quarantined under StrictZT")
				}
				if got := filtered.TCP.Services["tcp-zt"].LoadBalancer.Servers; len(got) != 1 || got[0].Address != "sql.zt:5432" {
					t.Errorf("tcp-zt servers = %+v, want [sql.zt:5432]", got)
				}
				// 5 HTTP + 1 TCP = 6 rejected entries.
				if len(rejected) != 6 {
					t.Errorf("rejected count = %d, want 6 (%+v)", len(rejected), rejected)
				}
			}()
		}
		wg.Wait()

		// Original configuration must remain completely untouched.
		if len(orig.HTTP.Services["s3-plaintext-zt"].LoadBalancer.Servers) != 1 {
			t.Fatal("FilterDynamicConfiguration mutated caller's dynamic.Configuration")
		}
	})

	t.Run("RequirePQ_Only_Via_HANZO_ZAP_REQUIRE_PQ", func(t *testing.T) {
		t.Setenv("EDGE_INGRESS_ENABLED", "true")
		t.Setenv("EDGE_STRICT_ZT", "false")
		t.Setenv("EDGE_REQUIRE_PQ", "")
		t.Setenv("HANZO_ZAP_REQUIRE_PQ", "true")
		t.Setenv("INGRESS_REQUIRE_PQ", "")

		cfg, err := ConfigFromEnv(nil)
		if err != nil {
			t.Fatalf("ConfigFromEnv: %v", err)
		}
		policy := BackendPolicyFromConfig(cfg)
		filtered, rejected := FilterDynamicConfiguration(buildSampleConf(), policy, logger)

		// All plaintext non-loopback HTTP servers quarantined; https:// + zap+pq:// + 127.0.0.1:8096 allowed.
		for _, svc := range []string{"s3-plaintext-zt", "lan-plaintext", "k8s-plaintext"} {
			if got := len(filtered.HTTP.Services[svc].LoadBalancer.Servers); got != 0 {
				t.Errorf("HANZO_ZAP_REQUIRE_PQ=true should quarantine %s, got %d servers", svc, got)
			}
		}
		for svc, wantURL := range map[string]string{
			"cloud-zap-pq":    "zap+pq://cloud.zt:9653",
			"api-https-zt":    "https://api.zt:8443",
			"external-https":  "https://external.example.com:443",
			"status-loopback": "http://127.0.0.1:8096",
			"mixed-s3":        "zap+pq://s3.zt:9005",
		} {
			srvs := filtered.HTTP.Services[svc].LoadBalancer.Servers
			if len(srvs) != 1 || srvs[0].URL != wantURL {
				t.Errorf("service %s servers = %+v, want [%s]", svc, srvs, wantURL)
			}
		}
		if len(rejected) != 4 {
			t.Errorf("rejected count = %d, want 4 (%+v)", len(rejected), rejected)
		}
	})

	t.Run("StrictZT_Only_Without_RequirePQ", func(t *testing.T) {
		policy := BackendPolicy{StrictZT: true, RequirePQ: false}
		filtered, _ := FilterDynamicConfiguration(buildSampleConf(), policy, logger)

		// *.zt plaintext HTTP is allowed when RequirePQ=false, while LAN/K8s/external are quarantined.
		if got := len(filtered.HTTP.Services["s3-plaintext-zt"].LoadBalancer.Servers); got != 1 {
			t.Errorf("StrictZT-only should allow http://s3-http.zt:9005, got %d servers", got)
		}
		for _, svc := range []string{"lan-plaintext", "k8s-plaintext", "external-https"} {
			if got := len(filtered.HTTP.Services[svc].LoadBalancer.Servers); got != 0 {
				t.Errorf("StrictZT-only should quarantine %s, got %d servers", svc, got)
			}
		}
	})
}

func TestFilterDynamicConfiguration_QuasarHAStrictZTExemption(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(io.Discard, nil))
	policy := BackendPolicy{StrictZT: true, RequirePQ: true}

	conf := dynamic.Configuration{
		HTTP: &dynamic.HTTPConfiguration{
			Services: map[string]*dynamic.Service{
				"git-http@quasarha": {
					LoadBalancer: &dynamic.ServersLoadBalancer{
						Servers: []dynamic.Server{
							{URL: "zap+native+pq://10.42.0.55:9653"},
						},
					},
				},
				"git-http-plaintext@quasarha": {
					LoadBalancer: &dynamic.ServersLoadBalancer{
						Servers: []dynamic.Server{
							{URL: "http://10.42.0.55:3030"},
							{URL: "zap-http://10.42.0.55:9653"},
						},
					},
				},
				"git-http@file": {
					LoadBalancer: &dynamic.ServersLoadBalancer{
						Servers: []dynamic.Server{
							{URL: "zap+native+pq://10.42.0.55:9653"},
						},
					},
				},
			},
		},
		TCP: &dynamic.TCPConfiguration{
			Services: map[string]*dynamic.TCPService{
				"zt-ctrl-api@quasarha": {
					LoadBalancer: &dynamic.TCPServersLoadBalancer{
						Servers: []dynamic.TCPServer{{Address: "10.42.0.91:1280"}},
					},
				},
				"zt-ctrl-plane@quasarha": {
					LoadBalancer: &dynamic.TCPServersLoadBalancer{
						Servers: []dynamic.TCPServer{{Address: "10.42.0.91:6262"}},
					},
				},
				"pg-zap@quasarha": {
					LoadBalancer: &dynamic.TCPServersLoadBalancer{
						Servers: []dynamic.TCPServer{{Address: "10.43.80.131:9651"}},
					},
				},
				"pg-rw@quasarha": {
					LoadBalancer: &dynamic.TCPServersLoadBalancer{
						Servers: []dynamic.TCPServer{{Address: "10.42.1.12:5432"}},
					},
				},
				"kv@quasarha": {
					LoadBalancer: &dynamic.TCPServersLoadBalancer{
						Servers: []dynamic.TCPServer{{Address: "10.42.2.8:2379"}},
					},
				},
				"pod-tcp@file": {
					LoadBalancer: &dynamic.TCPServersLoadBalancer{
						Servers: []dynamic.TCPServer{{Address: "10.42.0.91:1280"}},
					},
				},
				"clusterip-tcp@kubernetescrd": {
					LoadBalancer: &dynamic.TCPServersLoadBalancer{
						Servers: []dynamic.TCPServer{{Address: "10.43.80.131:9651"}},
					},
				},
				"spoof@quasarha@file": {
					LoadBalancer: &dynamic.TCPServersLoadBalancer{
						Servers: []dynamic.TCPServer{{Address: "10.42.0.91:1280"}},
					},
				},
				"bare-tcp": {
					LoadBalancer: &dynamic.TCPServersLoadBalancer{
						Servers: []dynamic.TCPServer{{Address: "10.43.10.20:5432"}},
					},
				},
			},
		},
	}

	filtered, rejected := FilterDynamicConfiguration(conf, policy, logger)

	// @quasarha bootstrap/leader TCP services MUST be allowed under strict_zt=true.
	for svc, wantAddr := range map[string]string{
		"zt-ctrl-api@quasarha":   "10.42.0.91:1280",
		"zt-ctrl-plane@quasarha": "10.42.0.91:6262",
		"pg-zap@quasarha":        "10.43.80.131:9651",
		"pg-rw@quasarha":         "10.42.1.12:5432",
		"kv@quasarha":            "10.42.2.8:2379",
	} {
		srvs := filtered.TCP.Services[svc].LoadBalancer.Servers
		if len(srvs) != 1 || srvs[0].Address != wantAddr {
			t.Errorf("@quasarha TCP service %s = %+v, want [%s]", svc, srvs, wantAddr)
		}
	}

	// Regular non-quasarha TCP services with pod/ClusterIPs MUST still be rejected under strict_zt=true.
	for _, svc := range []string{"pod-tcp@file", "clusterip-tcp@kubernetescrd", "spoof@quasarha@file", "bare-tcp"} {
		if got := len(filtered.TCP.Services[svc].LoadBalancer.Servers); got != 0 {
			t.Errorf("non-quasarha TCP service %s should be quarantined under strict_zt=true, got %d servers", svc, got)
		}
	}

	// @quasarha HTTP service with native PQ ZAP over pod IP MUST be allowed under strict_zt=true.
	if got := filtered.HTTP.Services["git-http@quasarha"].LoadBalancer.Servers; len(got) != 1 || got[0].URL != "zap+native+pq://10.42.0.55:9653" {
		t.Errorf("git-http@quasarha = %+v, want [zap+native+pq://10.42.0.55:9653]", got)
	}
	// @quasarha HTTP plaintext and ZAP-HTTP MUST still be rejected by RequirePQ / ErrZapHTTPForbidden.
	if got := len(filtered.HTTP.Services["git-http-plaintext@quasarha"].LoadBalancer.Servers); got != 0 {
		t.Errorf("git-http-plaintext@quasarha should still be quarantined by RequirePQ/ZapHTTP, got %d servers", got)
	}
	// Non-quasarha HTTP service targeting pod IP MUST still be rejected under strict_zt=true.
	if got := len(filtered.HTTP.Services["git-http@file"].LoadBalancer.Servers); got != 0 {
		t.Errorf("git-http@file should still be quarantined under strict_zt=true, got %d servers", got)
	}

	// Expected rejections: 2 (git-http-plaintext@quasarha) + 1 (git-http@file) + 4 (non-quasarha TCP) = 7.
	if len(rejected) != 7 {
		t.Errorf("rejected count = %d, want 7 (%+v)", len(rejected), rejected)
	}
}

func makeSelfSignedP256Cert(t *testing.T) (*x509.Certificate, tls.Certificate) {
	t.Helper()
	k, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatalf("generate P-256 key: %v", err)
	}
	tpl := &x509.Certificate{
		SerialNumber: big.NewInt(1),
		Subject:      pkix.Name{CommonName: "p256-banned.test"},
		IPAddresses:  []net.IP{net.ParseIP("127.0.0.1")},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth},
	}
	der, err := x509.CreateCertificate(rand.Reader, tpl, tpl, &k.PublicKey, k)
	if err != nil {
		t.Fatalf("create P-256 cert: %v", err)
	}
	parsed, err := x509.ParseCertificate(der)
	if err != nil {
		t.Fatalf("parse P-256 cert: %v", err)
	}
	return parsed, tls.Certificate{Certificate: [][]byte{der}, PrivateKey: k, Leaf: parsed}
}

func makeSelfSignedEd25519Cert(t *testing.T) (*x509.Certificate, tls.Certificate) {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatalf("generate Ed25519 key: %v", err)
	}
	tpl := &x509.Certificate{
		SerialNumber: big.NewInt(2),
		Subject:      pkix.Name{CommonName: "ed25519.test"},
		IPAddresses:  []net.IP{net.ParseIP("127.0.0.1")},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth},
	}
	der, err := x509.CreateCertificate(rand.Reader, tpl, tpl, pub, priv)
	if err != nil {
		t.Fatalf("create Ed25519 cert: %v", err)
	}
	parsed, err := x509.ParseCertificate(der)
	if err != nil {
		t.Fatalf("parse Ed25519 cert: %v", err)
	}
	return parsed, tls.Certificate{Certificate: [][]byte{der}, PrivateKey: priv, Leaf: parsed}
}

func makeSelfSignedMLDSA65Cert(t *testing.T) (*x509.Certificate, tls.Certificate) {
	t.Helper()
	priv, err := mldsa.GenerateKey(mldsa.MLDSA65())
	if err != nil {
		t.Fatalf("generate ML-DSA-65 key: %v", err)
	}
	tpl := &x509.Certificate{
		SerialNumber: big.NewInt(3),
		Subject:      pkix.Name{CommonName: "mldsa65.test"},
		IPAddresses:  []net.IP{net.ParseIP("127.0.0.1")},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth},
	}
	der, err := x509.CreateCertificate(rand.Reader, tpl, tpl, priv.Public(), priv)
	if err != nil {
		t.Fatalf("create ML-DSA-65 cert: %v", err)
	}
	parsed, err := x509.ParseCertificate(der)
	if err != nil {
		t.Fatalf("parse ML-DSA-65 cert: %v", err)
	}
	return parsed, tls.Certificate{Certificate: [][]byte{der}, PrivateKey: priv, Leaf: parsed}
}

func TestEdgeStrictPurePQDefaultAndUnconditionalP256Ban(t *testing.T) {
	p256Cert, p256Pair := makeSelfSignedP256Cert(t)
	edCert, edPair := makeSelfSignedEd25519Cert(t)
	pqCert, pqPair := makeSelfSignedMLDSA65Cert(t)

	// 1. Default (strict Pure-PQ): only MLKEM1024 + ML-DSA permitted.
	if err := ValidateTLSCurves([]tls.CurveID{tls.MLKEM1024}, false, false); err != nil {
		t.Fatalf("default Pure-PQ rejected MLKEM1024: %v", err)
	}
	if err := ValidateTLSCurves([]tls.CurveID{tls.X25519MLKEM768}, false, false); !errors.Is(err, ErrPurePQRequired) {
		t.Fatalf("default Pure-PQ must reject X25519MLKEM768 with ErrPurePQRequired, got %v", err)
	}
	if err := ValidateTLSCurves([]tls.CurveID{tls.X25519}, false, false); !errors.Is(err, ErrPurePQRequired) {
		t.Fatalf("default Pure-PQ must reject X25519 with ErrPurePQRequired, got %v", err)
	}
	if err := ValidateCertificate(pqCert, false, false); err != nil {
		t.Fatalf("default Pure-PQ rejected ML-DSA-65 cert: %v", err)
	}
	if err := ValidateCertificate(edCert, false, false); !errors.Is(err, ErrPurePQRequired) {
		t.Fatalf("default Pure-PQ must reject Ed25519 cert with ErrPurePQRequired, got %v", err)
	}

	// 2. Hybrid & legacy opt-in permit non-P256 curves/certs, while NIST P-256
	//    remains STRICTLY BANNED UNCONDITIONALLY across all 4 flag combinations.
	for _, tc := range []struct {
		name        string
		allowHybrid bool
		allowLegacy bool
	}{
		{"StrictPurePQ", false, false},
		{"HybridOptIn", true, false},
		{"LegacyOptIn", false, true},
		{"HybridAndLegacyOptIn", true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var wg sync.WaitGroup
			for i := 0; i < 4; i++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					for _, banned := range []tls.CurveID{tls.CurveP256, tls.SecP256r1MLKEM768} {
						if err := ValidateTLSCurves([]tls.CurveID{banned}, tc.allowHybrid, tc.allowLegacy); !errors.Is(err, ErrP256Forbidden) {
							t.Errorf("ValidateTLSCurves(%v, hybrid=%v, legacy=%v) = %v, want ErrP256Forbidden", banned, tc.allowHybrid, tc.allowLegacy, err)
						}
						if _, err := HardenTLSConfig(&tls.Config{CurvePreferences: []tls.CurveID{banned}}, tc.allowHybrid, tc.allowLegacy); !errors.Is(err, ErrP256Forbidden) {
							t.Errorf("HardenTLSConfig(curve=%v) = %v, want ErrP256Forbidden", banned, err)
						}
						if err := VerifyTLSState(&tls.ConnectionState{Version: tls.VersionTLS13, CurveID: banned}, tc.allowHybrid, tc.allowLegacy); !errors.Is(err, ErrP256Forbidden) {
							t.Errorf("VerifyTLSState(curve=%v) = %v, want ErrP256Forbidden", banned, err)
						}
					}
					for _, alias := range []string{"CurveP256", "secp256r1", "P-256", "p256", "SecP256r1MLKEM768"} {
						if err := ValidateTLSCurveName(alias, tc.allowHybrid, tc.allowLegacy); !errors.Is(err, ErrP256Forbidden) {
							t.Errorf("ValidateTLSCurveName(%q) = %v, want ErrP256Forbidden", alias, err)
						}
					}
					if err := ValidateCertificate(p256Cert, tc.allowHybrid, tc.allowLegacy); !errors.Is(err, ErrP256Forbidden) {
						t.Errorf("ValidateCertificate(P-256) = %v, want ErrP256Forbidden", err)
					}
					if _, err := HardenTLSConfig(&tls.Config{Certificates: []tls.Certificate{p256Pair}}, tc.allowHybrid, tc.allowLegacy); !errors.Is(err, ErrP256Forbidden) {
						t.Errorf("HardenTLSConfig(P-256 cert) = %v, want ErrP256Forbidden", err)
					}
					if err := VerifyTLSState(&tls.ConnectionState{
						Version:          tls.VersionTLS13,
						CurveID:          tls.MLKEM1024,
						PeerCertificates: []*x509.Certificate{p256Cert},
					}, tc.allowHybrid, tc.allowLegacy); !errors.Is(err, ErrP256Forbidden) {
						t.Errorf("VerifyTLSState(P-256 peer cert) = %v, want ErrP256Forbidden", err)
					}
					for _, c := range CurvePreferencesForPolicy(tc.allowHybrid, tc.allowLegacy) {
						if IsBannedP256Curve(c) {
							t.Errorf("CurvePreferencesForPolicy(%v, %v) contains banned P-256 curve %v", tc.allowHybrid, tc.allowLegacy, c)
						}
					}
				}()
			}
			wg.Wait()

			// Dynamic TLS options containing P-256 are stripped even under hybrid+legacy opt-in.
			conf := dynamic.Configuration{
				TLS: &dynamic.TLSConfiguration{
					Options: map[string]ingresstls.Options{
						"default": {CurvePreferences: []string{"MLKEM1024", "CurveP256", "secp256r1", "SecP256r1MLKEM768"}},
					},
				},
			}
			policy := BackendPolicy{
				StrictZT:          false,
				RequirePQ:         false,
				AllowHybridCrypto: tc.allowHybrid,
				AllowLegacyCrypto: tc.allowLegacy,
			}
			filtered, rejected := FilterDynamicConfiguration(conf, policy, slog.New(slog.NewTextHandler(io.Discard, nil)))
			gotCurves := filtered.TLS.Options["default"].CurvePreferences
			if len(gotCurves) != 1 || gotCurves[0] != "MLKEM1024" {
				t.Fatalf("FilterDynamicConfiguration kept %v, want [MLKEM1024]", gotCurves)
			}
			if len(rejected) != 3 {
				t.Fatalf("expected 3 rejected P-256 curves, got %d (%+v)", len(rejected), rejected)
			}
		})
	}

	// 3. End-to-end TLS handshake verification under -race:
	//    HardenTLSConfig with legacy+hybrid opt-in connects to X25519+Ed25519
	//    and MLKEM1024+ML-DSA-65, but ALWAYS fails closed against P-256 cert and P-256 KEM!
	startTLSServer := func(cfg *tls.Config) string {
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatalf("listen: %v", err)
		}
		tln := tls.NewListener(ln, cfg)
		go func() {
			for {
				c, err := tln.Accept()
				if err != nil {
					return
				}
				go func(nc net.Conn) {
					defer nc.Close()
					_ = nc.(*tls.Conn).Handshake()
				}(c)
			}
		}()
		t.Cleanup(func() { _ = tln.Close() })
		return ln.Addr().String()
	}

	pqAddr := startTLSServer(&tls.Config{
		Certificates:     []tls.Certificate{pqPair},
		MinVersion:       tls.VersionTLS13,
		CurvePreferences: []tls.CurveID{tls.MLKEM1024},
	})
	edAddr := startTLSServer(&tls.Config{
		Certificates:     []tls.Certificate{edPair},
		MinVersion:       tls.VersionTLS13,
		CurvePreferences: []tls.CurveID{tls.X25519},
	})
	p256CertAddr := startTLSServer(&tls.Config{
		Certificates:     []tls.Certificate{p256Pair},
		MinVersion:       tls.VersionTLS13,
		CurvePreferences: []tls.CurveID{tls.MLKEM1024},
	})
	p256KEMAddr := startTLSServer(&tls.Config{
		Certificates:     []tls.Certificate{edPair},
		MinVersion:       tls.VersionTLS13,
		CurvePreferences: []tls.CurveID{tls.CurveP256},
	})

	strictCli, err := HardenTLSConfig(&tls.Config{InsecureSkipVerify: true}, false, false)
	if err != nil {
		t.Fatalf("HardenTLSConfig strict: %v", err)
	}
	if c, err := tls.Dial("tcp", pqAddr, strictCli); err != nil {
		t.Fatalf("strict Pure-PQ client failed against MLKEM1024+ML-DSA-65 server: %v", err)
	} else {
		_ = c.Close()
	}
	if c, err := tls.Dial("tcp", edAddr, strictCli); err == nil {
		_ = c.Close()
		t.Fatal("strict Pure-PQ client MUST reject X25519+Ed25519 server")
	}

	legacyCli, err := HardenTLSConfig(&tls.Config{InsecureSkipVerify: true}, true, true)
	if err != nil {
		t.Fatalf("HardenTLSConfig legacy: %v", err)
	}
	if c, err := tls.Dial("tcp", edAddr, legacyCli); err != nil {
		t.Fatalf("legacy opt-in client failed against X25519+Ed25519 server: %v", err)
	} else {
		_ = c.Close()
	}
	if c, err := tls.Dial("tcp", p256CertAddr, legacyCli); err == nil {
		_ = c.Close()
		t.Fatal("legacy opt-in client MUST unconditionally reject P-256 cert server")
	} else if !errors.Is(err, ErrP256Forbidden) {
		t.Fatalf("P-256 cert server expected ErrP256Forbidden, got %v", err)
	}
	if c, err := tls.Dial("tcp", p256KEMAddr, legacyCli); err == nil {
		_ = c.Close()
		t.Fatal("legacy opt-in client MUST unconditionally reject CurveP256 KEM server")
	}
}

func TestZTBootstrapDomainPolicy(t *testing.T) {
	policy := BackendPolicy{StrictZT: true, RequirePQ: true}

	allowed := []string{
		"zap+pq://iam.zt.hanzo.ai:9653",
		"zap+native+pq://iam.zt.hanzo.ai:9653",
		"https://edge.zt.hanzo.ai:443",
		"zap+pq://IAM.ZT.HANZO.AI.:9653",
		"zap+pq://cloud.zt:9653",
	}
	for _, u := range allowed {
		if err := policy.ValidateHTTPBackendURL(u); err != nil {
			t.Errorf("ValidateHTTPBackendURL(%q) unexpected error: %v", u, err)
		}
	}

	// Plaintext HTTP and legacy ZAP-HTTP/1.0 remain rejected even on *.zt.hanzo.ai.
	if err := policy.ValidateHTTPBackendURL("http://iam.zt.hanzo.ai:8000"); !errors.Is(err, ErrPlaintextHTTPForbidden) {
		t.Errorf("plaintext http://iam.zt.hanzo.ai:8000 err = %v, want ErrPlaintextHTTPForbidden", err)
	}
	if err := policy.ValidateHTTPBackendURL("zap-http://iam.zt.hanzo.ai:9653"); !errors.Is(err, ErrZapHTTPForbidden) {
		t.Errorf("legacy zap-http://iam.zt.hanzo.ai:9653 err = %v, want ErrZapHTTPForbidden", err)
	}

	// Bare zt.hanzo.ai, arbitrary *.hanzo.ai, cluster DNS, and raw IPs remain rejected under StrictZT.
	rejected := []string{
		"zap+pq://zt.hanzo.ai:9653",
		"zap+pq://api.hanzo.ai:9653",
		"zap+pq://cloud.hanzo.svc.cluster.local:9653",
		"zap+pq://10.42.0.91:9653",
		"zap+pq://.zt.hanzo.ai:9653",
	}
	for _, u := range rejected {
		if err := policy.ValidateHTTPBackendURL(u); err == nil {
			t.Errorf("ValidateHTTPBackendURL(%q) succeeded, want StrictZT rejection", u)
		}
	}

	// End-to-end FilterDynamicConfiguration check: cloud-oidc@file survives while raw IP is quarantined.
	conf := dynamic.Configuration{
		HTTP: &dynamic.HTTPConfiguration{
			Services: map[string]*dynamic.Service{
				"cloud-oidc@file": {
					LoadBalancer: &dynamic.ServersLoadBalancer{
						Servers: []dynamic.Server{{URL: "zap+pq://iam.zt.hanzo.ai:9653"}},
					},
				},
				"rogue-cluster@file": {
					LoadBalancer: &dynamic.ServersLoadBalancer{
						Servers: []dynamic.Server{{URL: "zap+pq://cloud.hanzo.svc.cluster.local:9653"}},
					},
				},
			},
		},
	}
	filtered, rej := FilterDynamicConfiguration(conf, policy, nil)
	if len(filtered.HTTP.Services["cloud-oidc@file"].LoadBalancer.Servers) != 1 {
		t.Fatalf("cloud-oidc@file was quarantined; want 1 server kept, rejected=%+v", rej)
	}
	if len(filtered.HTTP.Services["rogue-cluster@file"].LoadBalancer.Servers) != 0 {
		t.Fatalf("rogue-cluster@file was NOT quarantined")
	}
	if len(rej) != 1 || rej[0].Service != "rogue-cluster@file" {
		t.Fatalf("unexpected rejected list: %+v", rej)
	}
}
