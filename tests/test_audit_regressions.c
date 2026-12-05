/* ============================================================================
 * tests/test_audit_regressions.c
 * Native C regression test (CPU-reference tested) for:
 *   1. Canonical verifier-controlled security profile enforcement
 *      (mithril_protocol_profile.h) — 15 positive & negative checks.
 *   2. Standard BLAKE3 scalar + streaming multi-chunk leaf hashing
 *      (outputs hex digests for independent verification against official
 *      Rust blake3 crate in test_security_profile_and_blake3.py).
 * ============================================================================ */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <assert.h>
#include "mithril_protocol_profile.h"

/* Scalar BLAKE3 reference extracted cleanly from blake3_avx512.h */
#include "tests/b3_scalar_extract.h"

typedef struct { uint32_t cv[8]; uint32_t stack[8][8]; int stack_len; } scalar_wl_t;

static void scalar_wl_init(scalar_wl_t *st) {
    static const uint32_t iv[8] = {B3_IV0,B3_IV1,B3_IV2,B3_IV3,B3_IV4,B3_IV5,B3_IV6,B3_IV7};
    memcpy(st->cv, iv, 32); st->stack_len = 0;
}

/* Exact per-lane state machine of b3_wide_leaf_feed_4blk_16x */
static void scalar_wl_feed_4blk(scalar_wl_t *st, const uint8_t blk256[256], int c, int n_chunks) {
    static const uint32_t iv[8] = {B3_IV0,B3_IV1,B3_IV2,B3_IV3,B3_IV4,B3_IV5,B3_IV6,B3_IV7};
    const int is_single_chunk = (n_chunks <= 4);
    const int chunk_start_c   = ((c & 3) == 0);
    const int is_last_c       = (c == n_chunks - 1);
    const int chunk_end_c     = ((c & 3) == 3) || is_last_c;
    const uint64_t ctr        = (uint64_t)(c >> 2);
    uint32_t out16[16];
    if (chunk_start_c) memcpy(st->cv, iv, 32);
    for (int k = 0; k < 4; k++) {
        uint32_t m[16]; memcpy(m, blk256 + 64 * k, 64);
        uint32_t fl = 0;
        if (k == 0 && chunk_start_c) fl = B3_CHUNK_START;
        if (k == 3 && chunk_end_c)   fl = B3_CHUNK_END | (is_single_chunk ? B3_ROOT : 0u);
        b3_compress_scalar(st->cv, m, ctr, 64, fl, out16);
        memcpy(st->cv, out16, 32);
    }
    if (!is_single_chunk && chunk_end_c) {
        if (!is_last_c) {
            uint64_t total_chunks = ctr + 1ULL;
            while ((total_chunks & 1ULL) == 0ULL) {
                uint32_t pm[16]; st->stack_len--;
                memcpy(pm, st->stack[st->stack_len], 32); memcpy(pm + 8, st->cv, 32);
                b3_compress_scalar(iv, pm, 0ULL, 64, B3_PARENT, out16);
                memcpy(st->cv, out16, 32); total_chunks >>= 1;
            }
            memcpy(st->stack[st->stack_len++], st->cv, 32);
        } else {
            while (st->stack_len > 1) {
                uint32_t pm[16]; st->stack_len--;
                memcpy(pm, st->stack[st->stack_len], 32); memcpy(pm + 8, st->cv, 32);
                b3_compress_scalar(iv, pm, 0ULL, 64, B3_PARENT, out16);
                memcpy(st->cv, out16, 32);
            }
            uint32_t rm[16]; memcpy(rm, st->stack[0], 32); memcpy(rm + 8, st->cv, 32);
            b3_compress_scalar(iv, rm, 0ULL, 64, B3_PARENT | B3_ROOT, out16);
            memcpy(st->cv, out16, 32);
        }
    }
}

static void test_canonical_security_profile(void) {
    mithril_canonical_hdr_t h; memset(&h, 0, sizeof(h));
    h.wire_version = MITHRIL_WIRE_RS32_V1;
    h.field_bits = 256; h.base_field_bits = 128; h.commit_field_bits = 32;
    h.hash_id = MITHRIL_HASH_BLAKE3_STD; h.digest_bytes = 32;
    h.n_hashes = 8192; h.log_interleave = 0; h.log_k = 14; h.log_rs = 16; h.leaf_bytes = 768;
    h.n_fri_trees = 2; h.fri_arities[0] = 8; h.fri_arities[1] = 8; h.fri_arities[2] = 1; h.fri_arities[3] = 1;
    h.k_final = 128; h.n_queries = 156; h.pow_bits = 20; h.wl_mode = 0; h.rs_mode = 3;
    memset(h.public_stmt_hash, 0xA5, 32);

    mithril_protocol_profile_t p; memset(&p, 0, sizeof(p));
    p.expected_wire_version = h.wire_version;
    p.expected_field_bits = h.field_bits; p.expected_base_field_bits = h.base_field_bits;
    p.expected_commit_field_bits = h.commit_field_bits; p.expected_hash_id = h.hash_id;
    p.expected_digest_bytes = h.digest_bytes; p.expected_n_hashes = h.n_hashes;
    p.expected_log_interleave = h.log_interleave; p.expected_log_k = h.log_k;
    p.expected_log_rs = h.log_rs; p.expected_leaf_bytes = h.leaf_bytes;
    p.expected_n_fri_trees = h.n_fri_trees;
    for (int i = 0; i < 4; i++) p.expected_fri_arities[i] = h.fri_arities[i];
    p.expected_k_final = h.k_final;
    p.min_n_queries = 156; p.max_n_queries = 256; p.min_pow_bits = 20;
    p.expected_wl_mode = 0; p.expected_rs_mode = 3;
    memcpy(p.expected_public_stmt_hash, h.public_stmt_hash, 32);

    int err = 0;
    /* 1. Exact valid match */
    assert(mithril_profile_validate_hdr(&h, &p, &err) == 1);
    /* 2. Stronger proof (>= queries, >= pow) accepted */
    mithril_canonical_hdr_t h2 = h; h2.n_queries = 200; h2.pow_bits = 24;
    assert(mithril_profile_validate_hdr(&h2, &p, &err) == 1);
    /* 3. NULL profile rejected */
    assert(mithril_profile_validate_hdr(&h, NULL, &err) == 0 && err == MITHRIL_ERR_PROFILE_INVALID);
    /* 4. Wire version mismatch */
    h2 = h; h2.wire_version = 99;
    assert(mithril_profile_validate_hdr(&h2, &p, &err) == 0 && err == MITHRIL_ERR_VERSION_MISMATCH);
    /* 5. Field width mismatch */
    h2 = h; h2.field_bits = 128;
    assert(mithril_profile_validate_hdr(&h2, &p, &err) == 0 && err == MITHRIL_ERR_CRYPTO_MISMATCH);
    /* 6. Hash construction mismatch */
    h2 = h; h2.hash_id = MITHRIL_HASH_GROSTL_P512;
    assert(mithril_profile_validate_hdr(&h2, &p, &err) == 0 && err == MITHRIL_ERR_CRYPTO_MISMATCH);
    /* 7. Digest width mismatch */
    h2 = h; h2.digest_bytes = 16;
    assert(mithril_profile_validate_hdr(&h2, &p, &err) == 0 && err == MITHRIL_ERR_CRYPTO_MISMATCH);
    /* 8. Leaf geometry mismatch */
    h2 = h; h2.leaf_bytes = 1536;
    assert(mithril_profile_validate_hdr(&h2, &p, &err) == 0 && err == MITHRIL_ERR_GEOMETRY_MISMATCH);
    /* 9. FRI arity schedule mismatch */
    h2 = h; h2.fri_arities[1] = 4;
    assert(mithril_profile_validate_hdr(&h2, &p, &err) == 0 && err == MITHRIL_ERR_GEOMETRY_MISMATCH);
    /* 10. Query count downgrade (1 < 156) */
    h2 = h; h2.n_queries = 1;
    assert(mithril_profile_validate_hdr(&h2, &p, &err) == 0 && err == MITHRIL_ERR_SECURITY_DOWNGRADE);
    /* 11. PoW downgrade (0 < 20) */
    h2 = h; h2.pow_bits = 0;
    assert(mithril_profile_validate_hdr(&h2, &p, &err) == 0 && err == MITHRIL_ERR_SECURITY_DOWNGRADE);
    /* 12. Malformed/unsupported enum (rs_mode=2, wl_mode=9, n_queries=0, n_queries=999) */
    h2 = h; h2.rs_mode = 2; assert(mithril_profile_validate_hdr(&h2, &p, &err) == 0 && err == 102);
    h2 = h; h2.wl_mode = 9; assert(mithril_profile_validate_hdr(&h2, &p, &err) == 0 && err == 102);
    h2 = h; h2.n_queries = 0; assert(mithril_profile_validate_hdr(&h2, &p, &err) == 0 && err == 102);
    h2 = h; h2.n_queries = 999; assert(mithril_profile_validate_hdr(&h2, &p, &err) == 0 && err == 102);
    /* 13. Statement type mismatch */
    h2 = h; h2.wl_mode = 1;
    assert(mithril_profile_validate_hdr(&h2, &p, &err) == 0 && err == MITHRIL_ERR_STMT_RS_MISMATCH);
    /* 14. Ring-switch mode mismatch */
    h2 = h; h2.rs_mode = 4;
    assert(mithril_profile_validate_hdr(&h2, &p, &err) == 0 && err == MITHRIL_ERR_STMT_RS_MISMATCH);
    /* 15. Public statement digest mismatch */
    h2 = h; h2.public_stmt_hash[0] ^= 1u;
    assert(mithril_profile_validate_hdr(&h2, &p, &err) == 0 && err == MITHRIL_ERR_STMT_RS_MISMATCH);
    /* 16. Explicit 116-byte little-endian wire encode/decode (padding & endianness independent) */
    uint8_t wire116[MITHRIL_CANONICAL_HDR_WIRE_BYTES];
    mithril_canonical_hdr_encode_le(&h, wire116);
    assert(wire116[0] == (uint8_t)(h.wire_version & 0xFFu));
    assert(wire116[4] == (uint8_t)(h.field_bits & 0xFFu) && wire116[5] == (uint8_t)((h.field_bits >> 8) & 0xFFu));
    mithril_canonical_hdr_t h_dec; memset(&h_dec, 0xCC, sizeof(h_dec));
    mithril_canonical_hdr_decode_le(wire116, &h_dec);
    assert(mithril_profile_validate_hdr(&h_dec, &p, &err) == 1);
    assert(memcmp(h_dec.public_stmt_hash, h.public_stmt_hash, 32) == 0);

    printf("[PASS] Canonical security profile enforcement (16/16 positive, negative & LE-wire checks)\n");
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--hash-stdin") == 0) {
        /* Read raw bytes from stdin, print b3_hash_std hex (and if len is multiple of 256, also print streaming wide-leaf hex) */
        size_t cap = 65536, len = 0;
        uint8_t *buf = (uint8_t *)malloc(cap);
        size_t n;
        while ((n = fread(buf + len, 1, cap - len, stdin)) > 0) {
            len += n;
            if (len == cap) { cap *= 2; buf = (uint8_t *)realloc(buf, cap); }
        }
        uint8_t d_std[32]; b3_hash_std(buf, len, d_std, 32);
        for (int i = 0; i < 32; i++) printf("%02x", d_std[i]);
        if (len > 0 && (len % 256u) == 0) {
            int nc = (int)(len / 256u);
            scalar_wl_t st; scalar_wl_init(&st);
            for (int c = 0; c < nc; c++) scalar_wl_feed_4blk(&st, buf + (size_t)c * 256u, c, nc);
            uint8_t d_wl[32]; memcpy(d_wl, st.cv, 32);
            printf(" ");
            for (int i = 0; i < 32; i++) printf("%02x", d_wl[i]);
        }
        printf("\n");
        free(buf);
        return 0;
    }

    test_canonical_security_profile();

    /* Verify outer Mithril Merkle parent (B3_PARENT without B3_ROOT) is strictly domain-separated from standard BLAKE3(left || right) */
    uint8_t lr[64]; for (int i = 0; i < 64; i++) lr[i] = (uint8_t)(i + 1);
    uint8_t d_std[32], d_merkle_parent[32];
    b3_hash_std(lr, 64, d_std, 32);
    {
        static const uint32_t iv[8] = {B3_IV0,B3_IV1,B3_IV2,B3_IV3,B3_IV4,B3_IV5,B3_IV6,B3_IV7};
        uint32_t m[16], out16[16]; memcpy(m, lr, 64);
        b3_compress_scalar(iv, m, 0ULL, 64, B3_PARENT, out16);
        memcpy(d_merkle_parent, out16, 32);
    }
    assert(memcmp(d_std, d_merkle_parent, 32) != 0);
    printf("[PASS] Outer Mithril Merkle parent (B3_PARENT) is strictly domain-separated from standard BLAKE3(64B)\n");
    return 0;
}
