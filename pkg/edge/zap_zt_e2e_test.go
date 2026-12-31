package edge

import (
	"bufio"
	"context"
	"crypto/mldsa"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/binary"
	"encoding/pem"
	"io"
	"log/slog"
	"math/big"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	gwedge "github.com/hanzoai/gateway/v2/edge"
	"hanzo.ai/ingress/pkg/config/dynamic"
	ingressfabric "hanzo.ai/ingress/pkg/fabric"
	"hanzo.ai/ingress/pkg/server/service"
	zaplib "lux.network/zap"
	zaptransport "zap-proto.io/go/transport"
)

func genEdgeMLDSA65PKI(t *testing.T, dir string) (caFile, cliCertFile, cliKeyFile string, caPool *x509.CertPool, srvPair tls.Certificate) {
	t.Helper()
	caKey, err := mldsa.GenerateKey(mldsa.MLDSA65())
	if err != nil {
		t.Fatalf("gen CA ML-DSA-65: %v", err)
	}
	caTpl := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		Subject:               pkix.Name{CommonName: "edge-test-mldsa65-ca"},
		NotBefore:             time.Now().Add(-time.Hour),
		NotAfter:              time.Now().Add(24 * time.Hour),
		KeyUsage:              x509.KeyUsageCertSign | x509.KeyUsageCRLSign,
		BasicConstraintsValid: true,
		IsCA:                  true,
	}
	caDER, err := x509.CreateCertificate(rand.Reader, caTpl, caTpl, caKey.Public(), caKey)
	if err != nil {
		t.Fatalf("create CA cert: %v", err)
	}
	caCert, err := x509.ParseCertificate(caDER)
	if err != nil {
		t.Fatalf("parse CA cert: %v", err)
	}
	caPEM := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: caDER})
	caFile = filepath.Join(dir, "ca.crt")
	if err := os.WriteFile(caFile, caPEM, 0o600); err != nil {
		t.Fatalf("write CA: %v", err)
	}
	caPool = x509.NewCertPool()
	caPool.AppendCertsFromPEM(caPEM)

	issue := func(cn string, eku x509.ExtKeyUsage) (string, string, tls.Certificate) {
		k, err := mldsa.GenerateKey(mldsa.MLDSA65())
		if err != nil {
			t.Fatalf("gen %s key: %v", cn, err)
		}
		tpl := &x509.Certificate{
			SerialNumber: big.NewInt(time.Now().UnixNano()),
			Subject:      pkix.Name{CommonName: cn},
			DNSNames:     []string{"hanzo-pq-zap.internal", "*.zt", "localhost"},
			IPAddresses:  []net.IP{net.ParseIP("127.0.0.1")},
			NotBefore:    time.Now().Add(-time.Hour),
			NotAfter:     time.Now().Add(24 * time.Hour),
			KeyUsage:     x509.KeyUsageDigitalSignature,
			ExtKeyUsage:  []x509.ExtKeyUsage{eku},
		}
		der, err := x509.CreateCertificate(rand.Reader, tpl, caCert, k.Public(), caKey)
		if err != nil {
			t.Fatalf("create %s cert: %v", cn, err)
		}
		certPEM := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
		keyDER, err := x509.MarshalPKCS8PrivateKey(k)
		if err != nil {
			t.Fatalf("marshal %s key: %v", cn, err)
		}
		keyPEM := pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: keyDER})
		cf := filepath.Join(dir, cn+".crt")
		kf := filepath.Join(dir, cn+".key")
		if err := os.WriteFile(cf, certPEM, 0o600); err != nil {
			t.Fatalf("write %s cert: %v", cn, err)
		}
		if err := os.WriteFile(kf, keyPEM, 0o600); err != nil {
			t.Fatalf("write %s key: %v", cn, err)
		}
		pair, err := tls.X509KeyPair(certPEM, keyPEM)
		if err != nil {
			t.Fatalf("load %s pair: %v", cn, err)
		}
		return cf, kf, pair
	}

	_, _, srvPair = issue("server", x509.ExtKeyUsageServerAuth)
	cliCertFile, cliKeyFile, _ = issue("client", x509.ExtKeyUsageClientAuth)
	return caFile, cliCertFile, cliKeyFile, caPool, srvPair
}

func startEdgeNativeZapServer(t *testing.T, srvTLS *tls.Config, backend string) (string, func()) {
	t.Helper()
	ln, err := tls.Listen("tcp", "127.0.0.1:0", srvTLS)
	if err != nil {
		t.Fatalf("tls.Listen: %v", err)
	}
	var (
		mu    sync.Mutex
		conns = map[net.Conn]struct{}{}
		wg    sync.WaitGroup
	)
	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			mu.Lock()
			conns[c] = struct{}{}
			mu.Unlock()
			wg.Add(1)
			go func(conn net.Conn) {
				defer wg.Done()
				defer func() {
					mu.Lock()
					delete(conns, conn)
					mu.Unlock()
					_ = conn.Close()
				}()
				br := bufio.NewReader(conn)
				for {
					var hdr [4]byte
					if _, err := io.ReadFull(br, hdr[:]); err != nil {
						return
					}
					n := binary.BigEndian.Uint32(hdr[:])
					buf := make([]byte, n)
					if _, err := io.ReadFull(br, buf); err != nil {
						return
					}
					msg, err := zaplib.Parse(buf)
					if err != nil {
						return
					}
					op, err := gwedge.ReadOpRequest(msg)
					if err != nil {
						return
					}
					seenHost := ""
					for _, kv := range op.Headers {
						if kv.Key == "Host" {
							seenHost = kv.Value
							break
						}
					}
					respMsg, err := gwedge.BuildOpResponse(gwedge.OpResponse{
						Status: http.StatusOK,
						Headers: []gwedge.HeaderPair{
							{Key: "X-Backend", Value: backend},
							{Key: "X-Seen-Host", Value: seenHost},
						},
						Payload: []byte(`{"ok":true,"backend":"` + backend + `"}`),
					})
					if err != nil {
						return
					}
					wire := respMsg.Bytes()
					out := make([]byte, 4+len(wire))
					binary.BigEndian.PutUint32(out[:4], uint32(len(wire)))
					copy(out[4:], wire)
					if _, err := conn.Write(out); err != nil {
						return
					}
				}
			}(c)
		}
	}()
	return ln.Addr().String(), func() {
		_ = ln.Close()
		mu.Lock()
		for c := range conns {
			_ = c.Close()
		}
		mu.Unlock()
		wg.Wait()
	}
}

func TestEdgeStrictZT_ZapPQAndZapNativePQ_EndToEndOverMockZT(t *testing.T) {
	caFile, cliCertFile, cliKeyFile, caPool, srvPair := genEdgeMLDSA65PKI(t, t.TempDir())
	srvTLS := zaptransport.PurePQTLSConfig(&tls.Config{
		Certificates: []tls.Certificate{srvPair},
		ClientCAs:    caPool,
		ClientAuth:   tls.RequireAndVerifyClientCert,
	})

	cloudAddr, stopCloud := startEdgeNativeZapServer(t, srvTLS, "cloud")
	defer stopCloud()
	ddsAddr, stopDDS := startEdgeNativeZapServer(t, srvTLS, "dds-zap")
	defer stopDDS()

	routes := map[string]string{
		"cloud":   cloudAddr,
		"dds-zap": ddsAddr,
	}
	var dialMu sync.Mutex
	dialed := map[string]int{}
	restore := ingressfabric.SetDialerForTest(func(ctx context.Context, svc string) (net.Conn, error) {
		dialMu.Lock()
		dialed[svc]++
		dialMu.Unlock()
		return (&net.Dialer{Timeout: 5 * time.Second}).DialContext(ctx, "tcp", routes[svc])
	})
	defer restore()

	// Match production ds/edge env: EDGE_STRICT_ZT=true + ONLY INGRESS_ZAP_TLS_* set.
	t.Setenv("ZAP_TLS_CA", "")
	t.Setenv("ZAP_TLS_CERT", "")
	t.Setenv("ZAP_TLS_KEY", "")
	t.Setenv("ZAP_TLS_SERVER_NAME", "")
	t.Setenv("ZAP_TLS_DIR", "")
	t.Setenv("INGRESS_ZAP_TLS_CA", caFile)
	t.Setenv("INGRESS_ZAP_TLS_CERT", cliCertFile)
	t.Setenv("INGRESS_ZAP_TLS_KEY", cliKeyFile)
	t.Setenv("INGRESS_ZAP_TLS_SERVER_NAME", "hanzo-pq-zap.internal")
	t.Setenv("INGRESS_ZAP_BACKENDS", "zap+purepq://cloud.zt:9653")
	t.Setenv("EDGE_STRICT_ZT", "true")
	t.Setenv("EDGE_INGRESS_ENABLED", "true")

	cfg, err := ConfigFromEnv(nil)
	if err != nil {
		t.Fatalf("ConfigFromEnv: %v", err)
	}
	policy := BackendPolicyFromConfig(cfg)
	propagateIngressPQEnv(policy)

	dyn := dynamic.Configuration{
		HTTP: &dynamic.HTTPConfiguration{
			Services: map[string]*dynamic.Service{
				"cloud-public@file": {
					LoadBalancer: &dynamic.ServersLoadBalancer{
						Servers: []dynamic.Server{{URL: "zap+pq://cloud.zt:9653"}},
					},
				},
				"dds@file": {
					LoadBalancer: &dynamic.ServersLoadBalancer{
						Servers: []dynamic.Server{{URL: "zap+native+pq://dds-zap.zt:9653"}},
					},
				},
			},
		},
	}
	filtered, rejected := FilterDynamicConfiguration(dyn, policy, slog.New(slog.NewTextHandler(io.Discard, nil)))
	if len(rejected) != 0 {
		t.Fatalf("expected 0 rejected backends, got %+v", rejected)
	}
	if len(filtered.HTTP.Services["cloud-public@file"].LoadBalancer.Servers) != 1 ||
		len(filtered.HTTP.Services["dds@file"].LoadBalancer.Servers) != 1 {
		t.Fatalf("expected both zap+pq and zap+native+pq services to survive FilterDynamicConfiguration")
	}

	tm := service.NewTransportManager(nil)
	tm.Update(map[string]*dynamic.ServersTransport{"default@internal": {}})
	rt, err := tm.GetRoundTripper("default@internal")
	if err != nil {
		t.Fatalf("TransportManager.Get: %v", err)
	}

	for _, tc := range []struct {
		url, host, backend string
	}{
		{"zap+pq://cloud.zt:9653/v1/health", "api.hanzo.ai", "cloud"},
		{"zap+native+pq://dds-zap.zt:9653/v1/health", "dds.hanzo.app", "dds-zap"},
	} {
		req, err := http.NewRequestWithContext(t.Context(), http.MethodGet, tc.url, nil)
		if err != nil {
			t.Fatalf("NewRequest(%s): %v", tc.url, err)
		}
		req.Host = tc.host
		resp, err := rt.RoundTrip(req)
		if err != nil {
			t.Fatalf("RoundTrip(%s): %v", tc.url, err)
		}
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("%s status=%d want 200 body=%q", tc.url, resp.StatusCode, string(body))
		}
		if got := resp.Header.Get("X-Backend"); got != tc.backend {
			t.Fatalf("%s X-Backend=%q want %q", tc.url, got, tc.backend)
		}
		if got := resp.Header.Get("X-Seen-Host"); got != tc.host {
			t.Fatalf("%s X-Seen-Host=%q want %q", tc.url, got, tc.host)
		}
	}

	dialMu.Lock()
	defer dialMu.Unlock()
	if dialed["cloud"] == 0 || dialed["dds-zap"] == 0 {
		t.Fatalf("expected mock ZT dials for cloud and dds-zap, got %+v", dialed)
	}
}
