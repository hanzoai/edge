package edge

import (
	gojwt "github.com/golang-jwt/jwt/v5"
	hanzojwt "github.com/hanzoai/jwt"
	"github.com/hanzozt/zt/v2/controller/jwtsigner"
	luxmldsa "lux.network/crypto/mldsa"
)

// mldsa65 verifies and signs FIPS 204 ML-DSA-65 tokens for every plane in this
// process. golang-jwt keeps one signing method per algorithm name, and both the
// zero-trust controller and hanzoai/jwt register "MLDSA65" for their own key
// types, so whichever package initialised last would reject the other's keys.
// The key type selects the implementation; no key is accepted by both.
type mldsa65 struct{}

func init() {
	gojwt.RegisterSigningMethod(jwtsigner.AlgMLDSA65, func() gojwt.SigningMethod { return mldsa65{} })
}

func (mldsa65) Alg() string { return jwtsigner.AlgMLDSA65 }

func (mldsa65) Verify(signingString string, sig []byte, key any) error {
	if _, ok := key.(*luxmldsa.PublicKey); ok {
		return hanzojwt.SigningMethodMLDSA65.Verify(signingString, sig, key)
	}
	return jwtsigner.SigningMethodMLDSA65.Verify(signingString, sig, key)
}

func (mldsa65) Sign(signingString string, key any) ([]byte, error) {
	if _, ok := key.(*luxmldsa.PrivateKey); ok {
		return hanzojwt.SigningMethodMLDSA65.Sign(signingString, key)
	}
	return jwtsigner.SigningMethodMLDSA65.Sign(signingString, key)
}
