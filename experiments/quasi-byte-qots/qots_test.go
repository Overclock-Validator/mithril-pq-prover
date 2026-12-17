package qots

import (
	"crypto/rand"
	"encoding/csv"
	"encoding/hex"
	"fmt"
	"os"
	"testing"
	"time"
)

func TestAllBytes(t *testing.T) {
	for j, p := range profiles {
		expected := []int{256, 258, 258}[j]
		if p.words != expected {
			t.Fatal(p.name, p.words)
		}
		wantSign := []int{255, 35, 20}[j]
		wantVerify := []int{255, 22, 10}[j]
		for b, v := range p.residual {
			ss, vv := 0, 0
			for i, length := range p.lengths {
				if v[i] > length {
					t.Fatal("out-of-range digit", b)
				}
				vv += int(v[i])
				ss += int(length - v[i])
			}
			if vv != wantVerify || ss != wantSign {
				t.Fatal("hash count", b)
			}
			if j == 0 && v != (digits{byte(255 - b), byte(b)}) {
				t.Fatal("paper encoding", b)
			}
			sk := make([]byte, p.size())
			rand.Read(sk)
			pk := make([]byte, p.size())
			sig := make([]byte, p.size())
			p.publicKey(sk, pk)
			p.sign(byte(b), sk, sig)
			for other, w := range p.residual {
				if p.verify(byte(other), pk, sig) != (b == other) {
					t.Fatal("acceptance", p.name, b, other)
				}
				if b == other {
					continue
				}
				larger, smaller := false, false
				for i := range p.lengths {
					larger = larger || w[i] > v[i]
					smaller = smaller || w[i] < v[i]
				}
				if !larger || !smaller {
					t.Fatal("comparable codewords", b, other)
				}
			}
			for i := range p.lengths {
				sig[32*i] ^= 1
				if p.verify(byte(b), pk, sig) {
					t.Fatal("corrupt signature")
				}
				sig[32*i] ^= 1
				pk[32*i] ^= 1
				if p.verify(byte(b), pk, sig) {
					t.Fatal("corrupt public key")
				}
				pk[32*i] ^= 1
			}
			for _, n := range []int{0, p.size() - 1, p.size() + 1} {
				data := make([]byte, n)
				copy(data, sig)
				if p.verify(byte(b), pk, data) || p.verify(byte(b), data, sig) {
					t.Fatal("malformed length")
				}
			}
		}
	}
}

// Fixed, public test-only seeds. The independent oracle uses Python hashlib.
func TestVectors(t *testing.T) {
	f, err := os.Open("vectors.csv")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	rows, err := csv.NewReader(f).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	for n, r := range rows[1:] {
		p := profiles[n/3]
		var b int
		fmt.Sscan(r[1], &b)
		sk, _ := hex.DecodeString(r[2])
		pk := make([]byte, p.size())
		sig := make([]byte, p.size())
		p.publicKey(sk, pk)
		p.sign(byte(b), sk, sig)
		if r[0] != p.name || hex.EncodeToString(pk) != r[3] || hex.EncodeToString(sig) != r[4] {
			t.Fatal("oracle mismatch", n)
		}
	}
	if len(rows) != 10 {
		t.Fatal("missing vectors")
	}
}

// Measure serial batches of fresh OTS instances. Each byte occurs equally
// often. Random seed generation, allocation and codebook setup are untimed.
func TestMeasure(t *testing.T) {
	if os.Getenv("QOTS_TIME") != "1" {
		t.Skip("set QOTS_TIME=1 for timings")
	}
	const n = 8192
	orders := [][]int{{0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}, {1, 0, 2}, {0, 2, 1}}
	for trial := -1; trial < len(orders); trial++ {
		order := orders[max(0, trial)]
		for _, idx := range order {
			p := &profiles[idx]
			size := p.size()
			sk := make([]byte, n*size)
			rand.Read(sk)
			pk := make([]byte, len(sk))
			sig := make([]byte, len(sk))
			start := time.Now()
			for i := range n {
				k := i * size
				p.publicKey(sk[k:k+size], pk[k:k+size])
			}
			keyTime := time.Since(start)
			start = time.Now()
			for i := range n {
				k := i * size
				p.sign(byte(i), sk[k:k+size], sig[k:k+size])
			}
			signTime := time.Since(start)
			start = time.Now()
			for i := range n {
				k := i * size
				if !p.verify(byte(i), pk[k:k+size], sig[k:k+size]) {
					t.Fatal(i)
				}
			}
			verifyTime := time.Since(start)
			if trial >= 0 {
				fmt.Printf("RESULT,%d,%s,%d,%d,%d,%d\n", trial+1, p.name, n, keyTime.Nanoseconds(), signTime.Nanoseconds(), verifyTime.Nanoseconds())
			}
		}
	}
}
