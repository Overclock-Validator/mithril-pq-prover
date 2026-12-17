// Package qots prototypes the single-byte primitive in section III of
// Deterministic QUASI. The caller must use fresh independent secrets per signature.
package qots

import (
	"crypto/sha256"
	"crypto/subtle"
)

type digits [4]byte
type profile struct {
	name     string
	lengths  []byte
	residual [256]digits
	words    int
}

func baseline() profile {
	p := profile{name: "paper", lengths: []byte{255, 255}, words: 256}
	for b := range p.residual {
		p.residual[b] = digits{byte(255 - b), byte(b)}
	}
	return p
}

// Assign bytes to the first 256 residual vectors in ascending lexicographic order.
func constantSum(name string, lengths []byte, total int) profile {
	p := profile{name: name, lengths: lengths}
	var visit func(int, int, digits)
	visit = func(i, left int, v digits) {
		if i == len(lengths) {
			if left == 0 {
				if p.words < 256 {
					p.residual[p.words] = v
				}
				p.words++
			}
			return
		}
		for j := 0; j <= min(int(lengths[i]), left); j++ {
			v[i] = byte(j)
			visit(i+1, left-j, v)
		}
	}
	visit(0, total, digits{})
	if p.words < 256 {
		panic("insufficient codewords")
	}
	return p
}

var profiles = []profile{baseline(), constantSum("three", []byte{19, 19, 19}, 22), constantSum("four", []byte{7, 7, 8, 8}, 10)}

func chain(value [32]byte, steps byte) [32]byte {
	for range steps {
		value = sha256.Sum256(value[:])
	}
	return value
}

func (p *profile) size() int { return sha256.Size * len(p.lengths) }

// All three fields use raw, ordered 32-byte chain values. No profile tag is
// serialized here; the caller must bind the profile to the verification key.
func (p *profile) publicKey(sk, pk []byte) {
	if len(sk) != p.size() || len(pk) != p.size() {
		panic("incorrect key buffer length")
	}
	for i, steps := range p.lengths {
		end := chain([32]byte(sk[i*32:]), steps)
		copy(pk[i*32:], end[:])
	}
}

func (p *profile) sign(b byte, sk, sig []byte) {
	if len(sk) != p.size() || len(sig) != p.size() {
		panic("incorrect signing buffer length")
	}
	for i, length := range p.lengths {
		node := chain([32]byte(sk[32*i:]), length-p.residual[b][i])
		copy(sig[32*i:], node[:])
	}
}

func (p *profile) verify(b byte, pk, sig []byte) bool {
	if len(pk) != p.size() || len(sig) != p.size() {
		return false
	}
	ok := 1
	for i := range p.lengths {
		end := chain([32]byte(sig[i*32:]), p.residual[b][i])
		ok &= subtle.ConstantTimeCompare(end[:], pk[i*32:(i+1)*32])
	}
	return ok == 1
}
