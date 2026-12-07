# Deterministic QUASI single-byte QOTS experiment

The three-chain profile is a good first upstream option for native verification. It saves roughly 9.32 µs of the paper baseline's 10.37 µs per verification on this machine for 32 extra signature bytes. A fourth chain saves a further 0.58 µs and costs another 32 bytes. Four chains merit consideration when verifier work, including potentially proved verification, is the binding constraint.

## Profile definition

A chain length counts hash applications from an independently sampled secret to a verification-key endpoint. The residual digit counts hashes remaining at verification. For a residual vector r and lengths L, sign by revealing H^(L[i]−r[i])(sk[i]) in chain order. Verify by applying H^r[i] to each component and comparing every endpoint. We used SHA-256 with 32-byte chain values. The paper specifies a generic fixed-length H. Baseline residuals are (255−byte, byte), reproducing the paper's ordering. For each alternative, sort the bounded constant-sum vectors lexicographically starting at zero, assign bytes 0–255 to the first 256, and leave the last two unused. The verifier derives the vector from the byte. It never accepts a vector from the signer.

| Chain lengths | Residual sum | Available vectors | Endpoint derivation hashes | Sign hashes | Verify hashes | Signature bytes | Raw verification key bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| 255, 255 | 255 | 256 | 510 | 255 | 255 | 64 | 64 |
| 19, 19, 19 | 22 | 258 | 57 | 35 | 22 | 96 | 96 |
| 7, 7, 8, 8 | 10 | 258 | 30 | 20 | 10 | 128 | 128 |

Independent counting gives C(24,2) − 3 C(4,2) = 258 in the three-chain case. In the four-chain case it gives C(13,3) − 2 C(5,3) − 2 C(4,3) = 258. All counts are independent of the byte. The Go prototype constructs a lookup table once at initialization. There is no search at signing or verification.

## Native benchmark

Apple M4 Pro, macOS arm64, Darwin 24.6.0, Go 1.25.5 standard-library SHA-256, GOMAXPROCS=1, no core affinity. Six batches per profile after one discarded warmup batch. The six orders cover all profile permutations. Each batch contains 8,192 independent one-time keys and all byte values equally often. Columns are medians of batch mean microseconds per operation, followed by observed min–max where shown. Timed operations use preallocated wire buffers, without cached chain intermediates, parallel chains or SIMD batching across signatures. Endpoint derivation starts with the secret values already sampled. Signature generation includes byte mapping. Verification includes wire-length and endpoint checks on valid signatures. Timing covers neither random-key sampling nor QUASI encoding, networking, Merkle authentication or SNARK proving.

| Profile | Derive endpoints µs | Sign µs (range) | Verify µs (range) |
|---|---:|---:|---:|
| Paper | 20.770 | 10.412 (10.174–24.342) | 10.369 (10.278–22.245) |
| Three chains | 2.358 | 1.473 (1.452–2.194) | 1.048 (0.912–1.396) |
| Four chains | 1.235 | 0.851 (0.812–0.906) | 0.466 (0.441–0.519) |

The fourth round included unusually slow batches on this unpinned workstation. All six are retained. Speedups quoted are ratios of median batch means.

## Correctness and contribution scope

For each profile, tests signed all 256 byte values with independent one-time keys and checked each signature against all 256 messages, accepting exactly its own byte. They checked digit bounds, fixed work, pairwise incomparability, malformed lengths, and a one-bit mutation of every signature component and verification-key endpoint. Nine independent Python hashlib fixtures cover bytes 0, 127 and 255 in all profiles. These fixtures contain public test-only secrets.

For any distinct equal-sum vectors, at least one residual must increase and another must decrease. Thus using only forward chain iteration from the revealed values cannot translate a valid signature on one byte into one on a different byte. As in section III, the computational argument also requires resistance to finding an earlier node or an alternative path to the same endpoint. Tests are functional evidence. Concrete security under the chosen hash instantiation, many keys/targets and quantum adversaries needs cryptographic review. Each key signs at most one byte once. Bind profile, chain order and mapping to the registered verification key or authenticated protocol version. A Merkle-based deployment should commit to the profile and ordered endpoints in its leaf encoding.

For a 94-party deployment with f=31 and a 63-share attestation, the bare QOTS component grows from 4,032 to 6,048 or 8,064 bytes, excluding identities, authentication paths and other protocol fields. Published raw verification-key material also grows by one or two hash values per signer. The signer count, assigned byte and coordinate-coverage argument stay the same. These timings are from a standalone reproduction of the paper's one-byte primitive. An upstream proposal should include the wire specification, vectors and benchmark, preserve the two-chain profile for constrained links and measure full qCombine/qVerify or the target proving circuit before choosing a default. Constant-sum Winternitz encodings have prior art. The contribution here is the concrete QUASI parameterization and its measured trade-off.

[Deterministic QUASI, sections III and IX](https://arxiv.org/html/2612.06526v1#S3) · [Zhang, Cui and Yu, constant-sum Winternitz](https://eprint.iacr.org/2023/850)

## Reproduction

Run from this directory with Go 1.25 or newer.

```sh
python3 vectors.py
go test -count=1 -v
GOMAXPROCS=1 QOTS_TIME=1 go test -count=1 -v
```

[Implementation](qots.go) · [Tests and benchmark](qots_test.go) · [Independent vectors](vectors.csv) · [Raw timing batches in nanoseconds](run.txt)
