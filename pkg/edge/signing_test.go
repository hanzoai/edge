package edge

import (
	stdmldsa "crypto/mldsa"
	"testing"

	gojwt "github.com/golang-jwt/jwt/v5"
	hanzojwt "github.com/hanzoai/jwt"
	"github.com/hanzozt/zt/v2/controller/jwtsigner"
	luxmldsa "lux.network/crypto/mldsa"
)

// TestMLDSA65ServesBothKeyTypes holds the relay (Lux keys) and the zero-trust
// controller (standard library keys) to one registered method.
func TestMLDSA65ServesBothKeyTypes(t *testing.T) {
	lux, err := luxmldsa.GenerateKey(nil, luxmldsa.MLDSA65)
	if err != nil {
		t.Fatal(err)
	}
	other, err := luxmldsa.GenerateKey(nil, luxmldsa.MLDSA65)
	if err != nil {
		t.Fatal(err)
	}
	std, err := stdmldsa.GenerateKey(stdmldsa.MLDSA65())
	if err != nil {
		t.Fatal(err)
	}
	m := gojwt.GetSigningMethod("MLDSA65")
	for _, tc := range []struct {
		name      string
		sign, pub any
		ok        bool
	}{
		{"lux key", lux, lux.PublicKey, true},
		{"standard library key", std, std.PublicKey(), true},
		{"another lux key", other, lux.PublicKey, false},
		{"lux signature, standard key", lux, std.PublicKey(), false},
		{"standard signature, lux key", std, lux.PublicKey, false},
		{"no key", lux, nil, false},
		{"key of another kind", lux, "MLDSA65", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw, err := gojwt.NewWithClaims(m, gojwt.MapClaims{"sub": "x"}).SignedString(tc.sign)
			if err != nil {
				t.Fatal(err)
			}
			tok, err := gojwt.Parse(raw, func(*gojwt.Token) (any, error) { return tc.pub, nil }, gojwt.WithValidMethods([]string{"MLDSA65"}))
			if got := err == nil && tok.Valid; got != tc.ok {
				t.Fatalf("valid = %v, want %v (err %v)", got, tc.ok, err)
			}
		})
	}
	// The collision this exists for: neither library accepts the other's keys.
	if err := jwtsigner.SigningMethodMLDSA65.Verify("a.b", nil, lux.PublicKey); err != gojwt.ErrInvalidKeyType {
		t.Fatalf("controller method on a lux key: %v", err)
	}
	if err := hanzojwt.SigningMethodMLDSA65.Verify("a.b", nil, std.PublicKey()); err == nil {
		t.Fatal("relay method accepted a standard library key")
	}
}
