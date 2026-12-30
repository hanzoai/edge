package edge

import (
	"io"
	"log/slog"
	"os"
	"sync"
	"testing"

	"hanzo.ai/ingress/pkg/config/dynamic"
)

func TestValidatePQBackendURL(t *testing.T) {
	allowed := []string{
		"zap+pq://cloud.zt:9653",
		"zap+purepq://cloud.zt:9653",
		"zap+pq+zt://cloud:9653",
		"zap+native+pq://gateway.zt:9653",
		"https://s3.zt:9005",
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

	rejected := []string{
		"http://s3-http.zt:9005",
		"http://10.0.0.19:19630",
		"http://explorer-api-lan.lux-mainnet.svc.cluster.local:8090",
		"http://127.0.0.1.evil.com:8096",
		"http://0.0.0.0:8096",
		"zt://s3-http:9005",
		"h2c://10.0.0.19:19630",
		"ws://s3-http.zt:9005",
		"://bad",
		"no-scheme.zt:9005",
	}
	for _, u := range rejected {
		if err := ValidatePQBackendURL(u, false); err == nil {
			t.Errorf("ValidatePQBackendURL(%q, false) expected error, got nil", u)
		}
	}

	// denyLoopbackHTTP=true rejects even loopback plaintext HTTP.
	for _, u := range []string{"http://127.0.0.1:8096", "http://[::1]:8096", "http://localhost:8096"} {
		if err := ValidatePQBackendURL(u, true); err == nil {
			t.Errorf("ValidatePQBackendURL(%q, true) expected error for denied loopback HTTP", u)
		}
	}
	if err := ValidatePQBackendURL("zap+pq://cloud.zt:9653", true); err != nil {
		t.Errorf("ValidatePQBackendURL(zap+pq, true) unexpected error: %v", err)
	}
	if err := ValidatePQBackendURL("https://s3.zt:9005", true); err != nil {
		t.Errorf("ValidatePQBackendURL(https, true) unexpected error: %v", err)
	}
}

func TestConfigFromEnvRequirePQAndEnvPropagation(t *testing.T) {
	for _, envVar := range []string{"EDGE_REQUIRE_PQ", "HANZO_ZAP_REQUIRE_PQ", "INGRESS_REQUIRE_PQ"} {
		t.Run(envVar, func(t *testing.T) {
			t.Setenv("EDGE_INGRESS_ENABLED", "true")
			t.Setenv("EDGE_REQUIRE_PQ", "")
			t.Setenv("HANZO_ZAP_REQUIRE_PQ", "")
			t.Setenv("INGRESS_REQUIRE_PQ", "")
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
