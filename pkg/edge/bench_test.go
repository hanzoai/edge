package edge

import (
	stdmldsa "crypto/mldsa"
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
