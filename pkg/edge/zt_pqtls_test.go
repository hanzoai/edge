package edge

import (
	"context"
	"crypto/mldsa"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/base64"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"io"
	"math/big"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/fullsailor/pkcs7"
	"github.com/hanzozt/edge-api/rest_util"
	"github.com/hanzozt/identity"
	apis "github.com/hanzozt/sdk-golang/edge-apis"
	sdkzt "github.com/hanzozt/sdk-golang/zt"
	"github.com/hanzozt/transport/v2"
	transporttls "github.com/hanzozt/transport/v2/tls"
	"github.com/hanzozt/zt/v2/common/pqtls"
	"golang.org/x/oauth2"
	"hanzo.ai/fabric"
)

func generateTestMLDSA65PKI(t *testing.T) (caCert *x509.Certificate, caPool *x509.CertPool, caPEM []byte, serverCert *x509.Certificate, serverPriv *mldsa.PrivateKey, serverCertPEM, serverKeyPEM []byte, clientCert *x509.Certificate, clientPriv *mldsa.PrivateKey, clientCertPEM []byte) {
	t.Helper()

	caPriv, err := mldsa.GenerateKey(mldsa.MLDSA65())
	if err != nil {
		t.Fatalf("generate CA key: %v", err)
	}
	caTmpl := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		Subject:               pkix.Name{CommonName: "edge-zt-pq-ca"},
		NotBefore:             time.Now().Add(-time.Hour),
		NotAfter:              time.Now().Add(24 * time.Hour),
		KeyUsage:              x509.KeyUsageCertSign | x509.KeyUsageCRLSign | x509.KeyUsageDigitalSignature,
		BasicConstraintsValid: true,
		IsCA:                  true,
	}
	caDER, err := x509.CreateCertificate(rand.Reader, caTmpl, caTmpl, caPriv.Public(), caPriv)
	if err != nil {
		t.Fatalf("create CA cert: %v", err)
	}
	caCert, err = x509.ParseCertificate(caDER)
	if err != nil {
		t.Fatalf("parse CA cert: %v", err)
	}
	caPool = x509.NewCertPool()
	caPool.AddCert(caCert)
	caPEM = pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: caDER})

	issueLeaf := func(serial int64, cn string, eku []x509.ExtKeyUsage) (*x509.Certificate, *mldsa.PrivateKey, []byte, []byte) {
		priv, err := mldsa.GenerateKey(mldsa.MLDSA65())
		if err != nil {
			t.Fatalf("generate leaf key %s: %v", cn, err)
		}
		tmpl := &x509.Certificate{
			SerialNumber:          big.NewInt(serial),
			Subject:               pkix.Name{CommonName: cn},
			DNSNames:              []string{"localhost", cn},
			IPAddresses:           []net.IP{net.ParseIP("127.0.0.1")},
			NotBefore:             time.Now().Add(-time.Hour),
			NotAfter:              time.Now().Add(24 * time.Hour),
			KeyUsage:              x509.KeyUsageDigitalSignature,
			ExtKeyUsage:           eku,
			BasicConstraintsValid: true,
		}
		der, err := x509.CreateCertificate(rand.Reader, tmpl, caCert, priv.Public(), caPriv)
		if err != nil {
			t.Fatalf("create leaf cert %s: %v", cn, err)
		}
		leaf, err := x509.ParseCertificate(der)
		if err != nil {
			t.Fatalf("parse leaf cert %s: %v", cn, err)
		}
		keyBytes, err := x509.MarshalPKCS8PrivateKey(priv)
		if err != nil {
			t.Fatalf("marshal leaf key %s: %v", cn, err)
		}
		certPEM := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
		keyPEM := pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: keyBytes})
		return leaf, priv, certPEM, keyPEM
	}

	serverCert, serverPriv, serverCertPEM, serverKeyPEM = issueLeaf(2, "127.0.0.1", []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth})
	clientCert, clientPriv, clientCertPEM, _ = issueLeaf(3, "sdk-client", []x509.ExtKeyUsage{x509.ExtKeyUsageClientAuth})
	return
}

func TestEmbeddedZTRouterAndSDKClientPurePQTLSHandshake(t *testing.T) {
	initZTRuntime()

	caCert, caPool, caPEM, serverCert, serverPriv, serverCertPEM, serverKeyPEM, clientCert, clientPriv, clientCertPEM := generateTestMLDSA65PKI(t)

	// Load an identity using the exact PEM config path used by zt/router/env/config_edge.go
	// and wrap it with WrapIdentityWithHybridPQInterop.
	rawID, err := identity.LoadIdentity(identity.Config{
		Cert:       "pem:" + string(serverCertPEM),
		ServerCert: "pem:" + string(serverCertPEM),
		Key:        "pem:" + string(serverKeyPEM),
		CA:         "pem:" + string(caPEM),
	})
	if err != nil {
		t.Fatalf("LoadIdentity: %v", err)
	}
	routerTokenID := identity.NewIdentity(pqtls.WrapIdentityWithHybridPQInterop(rawID))

	// Reserve a free loopback port, then start the transport/v2 tls listener (:3022 path).
	probeLn, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("allocate free port: %v", err)
	}
	addrStr := "tls:" + probeLn.Addr().String()
	hostPort := probeLn.Addr().String()
	_ = probeLn.Close()

	parsedAddr, err := transport.ParseAddress(addrStr)
	if err != nil {
		t.Fatalf("ParseAddress(%q): %v", addrStr, err)
	}

	const proto = "zt-edge"
	tcfg := transport.Configuration{
		transport.KeyProtocol: []string{proto},
	}

	serverCurves := make(chan tls.CurveID, 4)
	closer, err := parsedAddr.Listen("edge-router-pq-test", routerTokenID, func(conn transport.Conn) {
		defer conn.Close()
		if tlsConn, ok := conn.(*transporttls.Connection); ok {
			serverCurves <- tlsConn.Conn.ConnectionState().CurveID
		}
		buf := make([]byte, 4)
		if _, err := io.ReadFull(conn, buf); err == nil {
			_, _ = conn.Write(buf)
		}
	}, tcfg)
	if err != nil {
		t.Fatalf("transport Listen(%s): %v", addrStr, err)
	}
	t.Cleanup(func() { _ = closer.Close() })

	// 1. sdk-golang / transport/v2 client using identity.NewClientTokenIdentityWithPool
	//    (identical to sdk-golang/zt.CtrlClient.GetIdentity()) succeeds and negotiates Pure MLKEM1024.
	clientTokenID := identity.NewClientTokenIdentityWithPool([]*x509.Certificate{clientCert}, clientPriv, caPool)
	cliConn, err := parsedAddr.Dial("sdk-client", clientTokenID, 5*time.Second, tcfg)
	if err != nil {
		t.Fatalf("sdk-golang transport Dial(%s) failed: %v", addrStr, err)
	}
	defer cliConn.Close()

	tlsCliConn, ok := cliConn.(*transporttls.Connection)
	if !ok {
		t.Fatalf("expected *transporttls.Connection, got %T", cliConn)
	}
	cs := tlsCliConn.Conn.ConnectionState()
	if cs.Version != tls.VersionTLS13 {
		t.Fatalf("TLS version = %x, want TLS 1.3 (%x)", cs.Version, tls.VersionTLS13)
	}
	isPQCurve := func(c tls.CurveID) bool {
		return c == tls.MLKEM1024 || c == tls.X25519MLKEM768
	}
	if !isPQCurve(cs.CurveID) {
		t.Fatalf("client negotiated non-PQ CurveID = %v, want MLKEM1024 or X25519MLKEM768", cs.CurveID)
	}
	if _, err := cliConn.Write([]byte("ping")); err != nil {
		t.Fatalf("write over PQ tunnel conn: %v", err)
	}
	reply := make([]byte, 4)
	if _, err := io.ReadFull(cliConn, reply); err != nil {
		t.Fatalf("read over PQ tunnel conn: %v", err)
	}
	if string(reply) != "ping" {
		t.Fatalf("echo = %q, want %q", string(reply), "ping")
	}
	select {
	case srvCurve := <-serverCurves:
		if !isPQCurve(srvCurve) {
			t.Fatalf("server negotiated non-PQ CurveID = %v, want MLKEM1024 or X25519MLKEM768", srvCurve)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for server TLS curve observation")
	}

	// 2. Router :3022 enforces PQ-only key exchange ({MLKEM1024, X25519MLKEM768}):
	//    hybrid PQ interops with WrapIdentityWithHybridPQInterop while classical and
	//    pre-TLS-1.3 clients fail closed.
	cliCertTLS := tls.Certificate{Certificate: [][]byte{clientCert.Raw}, PrivateKey: clientPriv}
	hybConn, err := tls.Dial("tcp", hostPort, &tls.Config{
		ServerName:       "127.0.0.1",
		RootCAs:          caPool,
		Certificates:     []tls.Certificate{cliCertTLS},
		NextProtos:       []string{proto},
		MinVersion:       tls.VersionTLS13,
		MaxVersion:       tls.VersionTLS13,
		CurvePreferences: []tls.CurveID{tls.X25519MLKEM768},
	})
	if err != nil {
		t.Fatalf("expected HybridPQInterop X25519MLKEM768 client to succeed on :3022: %v", err)
	}
	if cs := hybConn.ConnectionState(); cs.CurveID != tls.X25519MLKEM768 {
		_ = hybConn.Close()
		t.Fatalf("hybrid client CurveID = %v, want X25519MLKEM768", cs.CurveID)
	}
	_ = hybConn.Close()

	for _, tc := range []struct {
		name  string
		minV  uint16
		maxV  uint16
		curve tls.CurveID
	}{
		{"X25519", tls.VersionTLS13, tls.VersionTLS13, tls.X25519},
		{"CurveP256", tls.VersionTLS13, tls.VersionTLS13, tls.CurveP256},
		{"TLS12", tls.VersionTLS12, tls.VersionTLS12, tls.X25519},
	} {
		t.Run("reject_"+tc.name, func(t *testing.T) {
			c, err := tls.Dial("tcp", hostPort, &tls.Config{
				ServerName:       "127.0.0.1",
				RootCAs:          caPool,
				Certificates:     []tls.Certificate{cliCertTLS},
				NextProtos:       []string{proto},
				MinVersion:       tc.minV,
				MaxVersion:       tc.maxV,
				CurvePreferences: []tls.CurveID{tc.curve},
			})
			if err == nil {
				_ = c.Close()
				t.Fatalf("expected %s client to be rejected fail-closed on PQ-only router", tc.name)
			}
		})
	}

	// 3. Controller servers:
	//    - ctrlSrv (:1280 xweb-style EnforceHybridPQInterop: MLKEM1024 + X25519MLKEM768)
	//    - strictSrv (strict EnforceStrictPQ: Pure MLKEM1024 only)
	//    Verify BOTH sdkzt.NewContext (with sdk-golang@v1.6.6 7a34be1 BEFORE calling
	//    fabric.EnforcePQTLS) AND fabric.Open / fabric.EnforcePQTLS / fabric.DialContext
	//    succeed cleanly with zero tls: handshake failure.
	p7Bytes, err := pkcs7.DegenerateCertificate(caCert.Raw)
	if err != nil {
		t.Fatalf("DegenerateCertificate: %v", err)
	}
	p7B64 := base64.StdEncoding.EncodeToString(p7Bytes)

	newMockController := func(enforce func(*tls.Config) *tls.Config) (*httptest.Server, *sync.Mutex, *[]tls.CurveID, *[]tls.CurveID) {
		var mu sync.Mutex
		var curves []tls.CurveID
		var authCurves []tls.CurveID
		srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.TLS != nil {
				mu.Lock()
				curves = append(curves, r.TLS.CurveID)
				if strings.HasSuffix(r.URL.Path, "/authenticate") || strings.HasPrefix(r.URL.Path, "/.well-known/") {
					authCurves = append(authCurves, r.TLS.CurveID)
				}
				mu.Unlock()
			}
			if r.URL.Path == "/.well-known/est/cacerts" {
				_, _ = fmt.Fprint(w, p7B64)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			switch r.URL.Path {
			case "/edge/client/v1/version":
				_, _ = fmt.Fprint(w, `{"data":{"version":"v0","capabilities":[]},"meta":{}}`)
			case "/edge/client/v1/authenticate":
				_, _ = fmt.Fprint(w, `{"data":{"id":"s1","token":"session","identity":{"id":"i1","name":"sdk-client"}},"meta":{}}`)
			case "/edge/client/v1/current-api-session/certificates":
				w.WriteHeader(http.StatusCreated)
				_ = json.NewEncoder(w).Encode(map[string]any{
					"data": map[string]any{
						"id":          "c1",
						"cas":         "",
						"certificate": string(clientCertPEM),
					},
					"meta": map[string]any{},
				})
			case "/edge/client/v1/services":
				_, _ = fmt.Fprint(w, `{"data":[],"meta":{"pagination":{"limit":500,"offset":0,"totalCount":0}}}`)
			case "/edge/client/v1/current-identity/edge-routers":
				_, _ = fmt.Fprint(w, `{"data":[],"meta":{}}`)
			case "/edge/client/v1/current-identity/service-updates":
				_, _ = fmt.Fprint(w, `{"data":{"lastChangeAt":"2026-01-01T00:00:00Z"},"meta":{}}`)
			default:
				http.NotFound(w, r)
			}
		}))
		srv.TLS = enforce(&tls.Config{
			NextProtos:   []string{"h2", "http/1.1"},
			Certificates: []tls.Certificate{{Certificate: [][]byte{serverCert.Raw}, PrivateKey: serverPriv}},
		})
		srv.StartTLS()
		return srv, &mu, &curves, &authCurves
	}

	ctrlSrv, ctrlMu, ctrlCurves, authCurves := newMockController(pqtls.EnforceHybridPQInterop)
	defer ctrlSrv.Close()

	strictSrv, strictMu, strictCurves, strictAuthCurves := newMockController(pqtls.EnforceStrictPQ)
	defer strictSrv.Close()

	cas, err := rest_util.GetControllerWellKnownCasWithTlsConfig(ctrlSrv.URL, fabric.NewPurePQTLSConfig(caPool))
	if err != nil {
		t.Fatalf("GetControllerWellKnownCasWithTlsConfig(PurePQ): %v", err)
	}
	if len(cas) == 0 {
		t.Fatal("expected at least 1 CA from controller well-known est")
	}
	if _, err := rest_util.GetControllerWellKnownCasWithTlsConfig(ctrlSrv.URL, fabric.NewPQTLSConfig(caPool)); err != nil {
		t.Fatalf("GetControllerWellKnownCasWithTlsConfig(HybridPQ): %v", err)
	}

	cred := apis.NewCertCredentials([]*x509.Certificate{clientCert}, clientPriv)
	cred.CaPool = caPool

	// 3a. Raw sdkzt.NewContext WITHOUT pre-calling fabric.EnforcePQTLS against Hybrid-PQ
	//     controller (:1280 EnforceHybridPQInterop). Verifies sdk-golang@v1.6.6 (7a34be1)
	//     does not send classical curves in NewTlsAwareHttpTransport before fabric wraps CtrlClt.
	rawHybridZtx, err := sdkzt.NewContext(&sdkzt.Config{
		ZtAPI:       ctrlSrv.URL + "/edge/client/v1",
		Credentials: cred,
	})
	if err != nil {
		t.Fatalf("rawHybrid sdkzt.NewContext: %v", err)
	}
	rawHybridCtrl := rawHybridZtx.(*sdkzt.ContextImpl).CtrlClt
	rawHybridCtrl.SetUseOidc(rawHybridCtrl.API.ControllerSupportsOidc())
	if err := rawHybridZtx.Authenticate(); err != nil {
		rawHybridZtx.Close()
		t.Fatalf("rawHybrid ztx.Authenticate (without fabric.EnforcePQTLS) failed: %v", err)
	}
	rawHybridZtx.Close()

	// 3b. Raw sdkzt.NewContext WITHOUT pre-calling fabric.EnforcePQTLS against Pure-PQ
	//     controller (EnforceStrictPQ: MLKEM1024 only). Must negotiate MLKEM1024 on every request.
	rawStrictZtx, err := sdkzt.NewContext(&sdkzt.Config{
		ZtAPI:       strictSrv.URL + "/edge/client/v1",
		Credentials: cred,
	})
	if err != nil {
		t.Fatalf("rawStrict sdkzt.NewContext: %v", err)
	}
	rawStrictCtrl := rawStrictZtx.(*sdkzt.ContextImpl).CtrlClt
	rawStrictCtrl.SetUseOidc(rawStrictCtrl.API.ControllerSupportsOidc())
	if err := rawStrictZtx.Authenticate(); err != nil {
		rawStrictZtx.Close()
		t.Fatalf("rawStrict ztx.Authenticate (without fabric.EnforcePQTLS) failed: %v", err)
	}
	rawStrictZtx.Close()

	// 3c. sdkzt.NewContext + fabric.EnforcePQTLS against Hybrid-PQ controller.
	ztx, err := sdkzt.NewContext(&sdkzt.Config{
		ZtAPI:       ctrlSrv.URL + "/edge/client/v1",
		Credentials: cred,
	})
	if err != nil {
		t.Fatalf("sdkzt.NewContext: %v", err)
	}
	defer ztx.Close()

	ctrl := ztx.(*sdkzt.ContextImpl).CtrlClt
	ctrl.SetUseOidc(ctrl.API.ControllerSupportsOidc())
	if ctrl.TlsAwareTransport != nil {
		prev := ctrl.TlsAwareTransport.GetTlsClientConfig()
		cfg := fabric.EnforcePQTLS(prev.Clone())
		if cfg.RootCAs == nil {
			cfg.RootCAs = caPool
		}
		ctrl.TlsAwareTransport.SetTlsClientConfig(cfg)
		ctrl.TlsAwareTransport.CloseIdleConnections()
	}

	if err := ztx.Authenticate(); err != nil {
		t.Fatalf("ztx.Authenticate failed: %v", err)
	}

	ctrlMu.Lock()
	after3cCtrl := len(*ctrlCurves)
	after3cAuth := len(*authCurves)
	ctrlMu.Unlock()

	// 3d. Pre-configured Pure-PQ Components (fabric.NewPurePQTLSConfig) negotiates Pure MLKEM1024
	//     on every controller request (version, authenticate).
	pqComp := apis.NewComponentsWithConfig(nil)
	pqComp.TlsAwareTransport.SetTlsClientConfig(fabric.NewPurePQTLSConfig(caPool))
	pqClient := apis.NewClientApiClientWithConfig(&apis.ApiClientConfig{
		ApiUrls:    ctrl.ApiUrls,
		CaPool:     caPool,
		Components: pqComp,
	})
	pqClient.API.ControllerSupportsOidc()
	if _, err := pqClient.Authenticate(cred, nil); err != nil {
		t.Fatalf("pqClient.Authenticate failed: %v", err)
	}

	ctrlMu.Lock()
	after3dCtrl := len(*ctrlCurves)
	ctrlMu.Unlock()

	// 3e. fabric.Open + fabric.DialContext against both EnforceHybridPQInterop and EnforceStrictPQ,
	//     plus fabric.HTTPTransport(nil) PQ-TLS verification.
	tokenSrc := oauth2.StaticTokenSource(&oauth2.Token{AccessToken: "edge-pq-test-jwt"})
	fabHybridZtx, err := fabric.Open(ctrlSrv.URL, tokenSrc, caPool)
	if err != nil {
		t.Fatalf("fabric.Open(HybridPQ): %v", err)
	}
	if err := fabHybridZtx.Authenticate(); err != nil {
		fabHybridZtx.Close()
		t.Fatalf("fabric.Open(HybridPQ).Authenticate: %v", err)
	}
	fabHybridZtx.Close()

	restoreOpener := fabric.SetOpenerForTest(func() (sdkzt.Context, error) {
		return fabric.Open(strictSrv.URL, tokenSrc, caPool)
	})
	t.Cleanup(restoreOpener)

	dialCtx, dialCancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer dialCancel()
	dialConn, dialErr := fabric.DialContext(dialCtx, "missing-svc.zt")
	if dialConn != nil {
		_ = dialConn.Close()
		t.Fatal("expected DialContext(missing-svc.zt) to fail cleanly when controller returns empty services")
	}
	if dialErr == nil || strings.Contains(strings.ToLower(dialErr.Error()), "tls:") {
		t.Fatalf("fabric.DialContext failed with TLS error or nil err: %v", dialErr)
	}

	fabTr := fabric.HTTPTransport(nil)
	if fabTr.TLSClientConfig == nil || fabTr.TLSClientConfig.MinVersion != tls.VersionTLS13 {
		t.Fatalf("fabric.HTTPTransport TLSClientConfig did not enforce TLS 1.3: %+v", fabTr.TLSClientConfig)
	}

	ctrlMu.Lock()
	gotCtrl := append([]tls.CurveID(nil), (*ctrlCurves)...)
	gotAuth := append([]tls.CurveID(nil), (*authCurves)...)
	ctrlMu.Unlock()

	if after3cCtrl < 3 || after3dCtrl <= after3cCtrl || len(gotCtrl) <= after3dCtrl || len(gotAuth) <= after3cAuth {
		t.Fatalf("expected controller TLS handshakes across all phases, got ctrl=%v (after3c=%d after3d=%d) auth=%v (after3c=%d)", gotCtrl, after3cCtrl, after3dCtrl, gotAuth, after3cAuth)
	}
	for _, cid := range gotCtrl {
		if cid != tls.MLKEM1024 && cid != tls.X25519MLKEM768 {
			t.Fatalf("controller CurveID = %v, want PQ KEM (MLKEM1024 or X25519MLKEM768)", cid)
		}
	}
	if gotAuth[0] != tls.MLKEM1024 {
		t.Fatalf("est/cacerts (NewPurePQTLSConfig) CurveID = %v, want Pure MLKEM1024", gotAuth[0])
	}
	for i, cid := range gotCtrl[after3cCtrl:after3dCtrl] {
		if cid != tls.MLKEM1024 {
			t.Fatalf("Pure-PQ client request[%d] CurveID = %v, want Pure MLKEM1024", i, cid)
		}
	}

	strictMu.Lock()
	gotStrict := append([]tls.CurveID(nil), (*strictCurves)...)
	gotStrictAuth := append([]tls.CurveID(nil), (*strictAuthCurves)...)
	strictMu.Unlock()
	if len(gotStrict) < 4 || len(gotStrictAuth) < 3 {
		t.Fatalf("expected strict controller handshakes (raw + fabric.Open), got strict=%v auth=%v", gotStrict, gotStrictAuth)
	}
	for i, cid := range gotStrict {
		if cid != tls.MLKEM1024 {
			t.Fatalf("strict controller request[%d] CurveID = %v, want Pure MLKEM1024", i, cid)
		}
	}

	// Classical client must still be rejected fail-closed by controller :1280.
	if badConn, badErr := tls.Dial("tcp", strings.TrimPrefix(ctrlSrv.URL, "https://"), &tls.Config{
		ServerName:       "127.0.0.1",
		RootCAs:          caPool,
		MinVersion:       tls.VersionTLS13,
		MaxVersion:       tls.VersionTLS13,
		CurvePreferences: []tls.CurveID{tls.X25519},
	}); badErr == nil {
		_ = badConn.Close()
		t.Fatal("expected classical X25519 client to be rejected fail-closed by controller")
	}
}
