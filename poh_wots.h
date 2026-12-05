#ifndef POH_WOTS_H
#define POH_WOTS_H

#include <stdint.h>
#include <stddef.h>

/* =========================================================================
 * PoH-Indexed BLAKE3 WOTS+C Parameters (True >= 128-bit Codeword Entropy)
 *
 * Profile 1 (SOL-PQ-FAST, default):
 *   b=3, W=8, L=48, TARGET_SUM=210, H=16 (65,536 slots ~= 7.3h)
 *   Codeword entropy: 133.62 bits (>= 128 bits)
 *   Avg grind tries:  1,332 (~2 us on AVX-512)
 *   Verifier hashes:  126 chain + 13 leaf + 16 Merkle + 1 msg = 156 comps
 *   Signature size:   1,032 B (fits Solana 1,232 B MTU!)
 *   Public key size:  32 B (16 B PK.seed || 16 B PK.root)
 *
 * Profile 2 (SOL-PQ-COMPACT):
 *   b=4, W=16, L=35, TARGET_SUM=330, H=16 (65,536 slots ~= 7.3h)
 *   Codeword entropy: 129.48 bits (>= 128 bits)
 *   Avg grind tries:  1,471 (~2 us on AVX-512)
 *   Verifier hashes:  195 chain + 10 leaf + 16 Merkle + 1 msg = 222 comps
 *   Signature size:   824 B (408 B headroom inside Solana 1,232 B MTU!)
 *   Public key size:  32 B (16 B PK.seed || 16 B PK.root)
 * ========================================================================= */

#ifndef POH_WOTS_PROFILE
#define POH_WOTS_PROFILE 1
#endif

#ifndef WOTS_TREE_H
#define WOTS_TREE_H 16
#endif

#define WOTS_N 16u /* 128-bit NIST Level 1 node size */
#define WOTS_NUM_LEAVES (1u << WOTS_TREE_H)

#if POH_WOTS_PROFILE == 1
  #define WOTS_PROFILE_NAME "SOL-PQ-FAST (W=8, L=48, S=210)"
  #define WOTS_PROFILE_ID   1u
  #define WOTS_B            3u
  #define WOTS_W            8u
  #define WOTS_L            48u
  #define WOTS_TARGET_SUM   210u
#elif POH_WOTS_PROFILE == 2
  #define WOTS_PROFILE_NAME "SOL-PQ-COMPACT (W=16, L=35, S=330)"
  #define WOTS_PROFILE_ID   2u
  #define WOTS_B            4u
  #define WOTS_W            16u
  #define WOTS_L            35u
  #define WOTS_TARGET_SUM   330u
#elif POH_WOTS_PROFILE == 3
  #define WOTS_PROFILE_NAME "SOL-PQ-ULTRA64 (W=64, L=24, S=945)"
  #define WOTS_PROFILE_ID   3u
  #define WOTS_B            6u
  #define WOTS_W            64u
  #define WOTS_L            24u
  #define WOTS_TARGET_SUM   945u
#elif POH_WOTS_PROFILE == 4
  #define WOTS_PROFILE_NAME "SOL-PQ-COMPACT32 (W=32, L=28, S=540)"
  #define WOTS_PROFILE_ID   4u
  #define WOTS_B            5u
  #define WOTS_W            32u
  #define WOTS_L            28u
  #define WOTS_TARGET_SUM   540u
#else
  #error "POH_WOTS_PROFILE must be 1 (FAST), 2 (COMPACT), 3 (ULTRA64), or 4 (COMPACT32)"
#endif

/* Domain separation type tags */
#define WOTS_TAG_PRF    0x01u
#define WOTS_TAG_CHAIN  0x02u
#define WOTS_TAG_LEAF   0x03u
#define WOTS_TAG_MERKLE 0x04u
#define WOTS_TAG_DIGEST 0x05u

/* Public key: 32 bytes (exact Ed25519 drop-in size!) */
typedef struct {
    uint8_t seed[WOTS_N]; /* 128-bit per-tree randomizer (multi-target protection) */
    uint8_t root[WOTS_N]; /* 128-bit Merkle root */
} poh_wots_pk_t;

/* Secret key seed + precomputed Merkle tree (all 2^(H+1)-1 nodes)
 * Heap-allocated tree: for H=16, 131,071 * 16B = 2.0 MB! */
typedef struct {
    uint8_t sk_seed[32];
    poh_wots_pk_t pk;
    uint8_t *tree_nodes; /* flat 1-indexed binary heap: root at index 1, leaves at [N..2N-1] */
} poh_wots_sk_t;

/* Packed wire signature:
 *   FAST (H=16):    8 + 48*16 + 16*16 = 1,032 B
 *   COMPACT (H=16): 8 + 35*16 + 16*16 =   824 B */
typedef struct __attribute__((packed)) {
    uint32_t leaf_idx;
    uint32_t rho;
    uint8_t  wots_nodes[WOTS_L][WOTS_N];
    uint8_t  auth_path[WOTS_TREE_H][WOTS_N];
} poh_wots_sig_t;

/* Batch verification item (supports arbitrary distinct PKs and messages!) */
typedef struct {
    const poh_wots_pk_t  *pk;
    const uint8_t        *msg;
    size_t                msg_len;
    const poh_wots_sig_t *sig;
} poh_wots_verify_item_t;

/* Build tree_key (8 x uint32_t) from 16-byte PK.seed */
void poh_wots_make_tree_key(const uint8_t pk_seed[WOTS_N], uint32_t out_key[8]);

/* Keygen: builds full Merkle tree of 2^WOTS_TREE_H leaves using AVX-512
 * (+ optional multi-threading with num_threads >= 1). Returns 0 on success. */
int poh_wots_keygen(
    poh_wots_sk_t *sk,
    const uint8_t sk_seed[32],
    const uint8_t pk_seed[WOTS_N],
    int num_threads
);

void poh_wots_sk_free(poh_wots_sk_t *sk);

/* Sign message at PoH-derived leaf_idx using 16-way AVX-512 nonce grinding.
 * Returns 0 on success (and optionally writes grind_tries). */
int poh_wots_sign(
    const poh_wots_sk_t *sk,
    uint32_t leaf_idx,
    const uint8_t *msg,
    size_t msg_len,
    poh_wots_sig_t *sig,
    uint32_t *out_grind_tries
);

/* Scalar reference verifier (for differential testing) */
int poh_wots_verify_scalar(
    const poh_wots_pk_t *pk,
    const uint8_t *msg,
    size_t msg_len,
    const poh_wots_sig_t *sig
);

/* Fast single-signature AVX-512 verifier (sorted chain scheduling) */
int poh_wots_verify_one(
    const poh_wots_pk_t *pk,
    const uint8_t *msg,
    size_t msg_len,
    const poh_wots_sig_t *sig
);

/* Ultra-fast 100%-lane-utilized bucket-packed AVX-512 batch verifier.
 * Writes 1 (valid) or 0 (invalid) to results[i] for each i in [0..count-1].
 * Returns total number of valid signatures. Supports multi-threading! */
size_t poh_wots_verify_batch(
    const poh_wots_verify_item_t *items,
    size_t count,
    uint8_t *results,
    int num_threads
);

#endif /* POH_WOTS_H */
