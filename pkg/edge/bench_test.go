package edge

import (
	"context"
	stdmldsa "crypto/mldsa"
	"net/http"
	"net/http/httptest"
	"testing"

	gojwt "github.com/golang-jwt/jwt/v5"
)

func BenchmarkValidateZTBackendURL(b *testing.B) {
	urls := []string{
		"zap+pq://cloud.zt:9653",
		"http://127.0.0.1:8096",
		"http://s3-http.zt:9005",
		"zt://edge.zt:8787",
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := ValidateZTBackendURL(urls[i&3]); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkValidateLoopbackAddr(b *testing.B) {
	addrs := []string{"127.0.0.1:8096", "[::1]:8096", "localhost:8096"}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := ValidateLoopbackAddr(addrs[i%len(addrs)]); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkMLDSA65_Verify(b *testing.B) {
	std, err := stdmldsa.GenerateKey(stdmldsa.MLDSA65())
	if err != nil {
		b.Fatal(err)
	}
	pub := std.PublicKey()
	m := gojwt.GetSigningMethod("MLDSA65")
	raw, err := gojwt.NewWithClaims(m, gojwt.MapClaims{"sub": "bench"}).SignedString(std)
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tok, err := gojwt.Parse(raw, func(*gojwt.Token) (any, error) { return pub, nil }, gojwt.WithValidMethods([]string{"MLDSA65"}))
		if err != nil || !tok.Valid {
			b.Fatalf("verify failed: %v", err)
		}
	}
}

func BenchmarkValidateHTTPBackendURL(b *testing.B) {
	policy := BackendPolicy{StrictZT: true, RequirePQ: true}
	urls := []string{
		"zap+pq://cloud.zt:9999",
		"zap+native+pq://gateway.zt:9999",
		"https://s3.zt:9005",
		"http://127.0.0.1:8096",
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := policy.ValidateHTTPBackendURL(urls[i&3]); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkIsQuasarHAService(b *testing.B) {
	names := []string{"pg-zap@quasarha", "git-http@QUASARHA", "cloud@file", "api@kubernetescrd"}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = IsQuasarHAService(names[i&3])
	}
}

func BenchmarkWrapProbeHandlerPing(b *testing.B) {
	gate := NewReadinessGate(true)
	fake := &fakeZTRouterInspector{}
	fake.forwarder.Store(true)
	fake.listeners.Store(true)
	fake.activeController.Store(true)
	gate.ZTRouter().setInspector(fake)

	h := gate.WrapProbeHandler(http.NotFoundHandler())
	req := httptest.NewRequest(http.MethodGet, "/ping", nil)

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		rw := httptest.NewRecorder()
		h.ServeHTTP(rw, req)
		if rw.Code != http.StatusOK {
			b.Fatalf("unexpected code %d", rw.Code)
		}
	}
}

func BenchmarkZTRouterReady(b *testing.B) {
	gate := NewReadinessGate(true)
	fake := &fakeZTRouterInspector{}
	fake.forwarder.Store(true)
	fake.listeners.Store(true)
	fake.activeController.Store(true)
	gate.ZTRouter().setInspector(fake)
	ctx := context.Background()

	b.ReportAllocs()
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			if err := gate.ZTRouter().ZTRouterReady(ctx); err != nil {
				b.Fatal(err)
			}
		}
	})
}
