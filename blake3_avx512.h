#ifndef POH_WOTS_BLAKE3_AVX512_H
#define POH_WOTS_BLAKE3_AVX512_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <immintrin.h>

/* Official BLAKE3 IV & Domain Flags */
#define B3_IV0 0x6A09E667u
#define B3_IV1 0xBB67AE85u
#define B3_IV2 0x3C6EF372u
#define B3_IV3 0xA54FF53Au
#define B3_IV4 0x510E527Fu
#define B3_IV5 0x9B05688Cu
#define B3_IV6 0x1F83D9ABu
#define B3_IV7 0x5BE0CD19u

#define B3_CHUNK_START         (1u << 0)
#define B3_CHUNK_END           (1u << 1)
#define B3_PARENT              (1u << 2)
#define B3_ROOT                (1u << 3)
#define B3_KEYED_HASH          (1u << 4)
#define B3_DERIVE_KEY_CONTEXT  (1u << 5)
#define B3_DERIVE_KEY_MATERIAL (1u << 6)

#define B3_SINGLE_KEYED_FLAGS  (B3_KEYED_HASH | B3_CHUNK_START | B3_CHUNK_END | B3_ROOT)

static inline uint32_t b3_rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

static inline uint32_t b3_load32(const void *src) {
    uint32_t w;
    memcpy(&w, src, 4);
    return w;
}

static inline void b3_store32(void *dst, uint32_t w) {
    memcpy(dst, &w, 4);
}

/* =========================================================================
 * Scalar Reference BLAKE3 Compression & Streaming (Verified against vectors)
 * ========================================================================= */

#define B3_G_SCALAR(a, b, c, d, mx, my) do { \
    (a) = (a) + (b) + (mx);                  \
    (d) = b3_rotr32((d) ^ (a), 16);          \
    (c) = (c) + (d);                         \
    (b) = b3_rotr32((b) ^ (c), 12);          \
    (a) = (a) + (b) + (my);                  \
    (d) = b3_rotr32((d) ^ (a), 8);           \
    (c) = (c) + (d);                         \
    (b) = b3_rotr32((b) ^ (c), 7);           \
} while (0)

#define B3_ROUND_SCALAR(v, m) do { \
    B3_G_SCALAR(v[0], v[4], v[8],  v[12], m[0],  m[1]);  \
    B3_G_SCALAR(v[1], v[5], v[9],  v[13], m[2],  m[3]);  \
    B3_G_SCALAR(v[2], v[6], v[10], v[14], m[4],  m[5]);  \
    B3_G_SCALAR(v[3], v[7], v[11], v[15], m[6],  m[7]);  \
    B3_G_SCALAR(v[0], v[5], v[10], v[15], m[8],  m[9]);  \
    B3_G_SCALAR(v[1], v[6], v[11], v[12], m[10], m[11]); \
    B3_G_SCALAR(v[2], v[7], v[8],  v[13], m[12], m[13]); \
    B3_G_SCALAR(v[3], v[4], v[9],  v[14], m[14], m[15]); \
} while (0)

static inline void b3_permute_scalar(uint32_t m[16]) {
    static const uint8_t P[16] = {2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8};
    uint32_t t[16];
    for (int i = 0; i < 16; i++) t[i] = m[P[i]];
    memcpy(m, t, 64);
}

static inline void b3_compress_scalar(
    const uint32_t cv[8],
    const uint32_t block_words[16],
    uint64_t counter,
    uint32_t block_len,
    uint32_t flags,
    uint32_t out[16]
) {
    uint32_t v[16] = {
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        B3_IV0, B3_IV1, B3_IV2, B3_IV3,
        (uint32_t)counter, (uint32_t)(counter >> 32), block_len, flags
    };
    uint32_t m[16];
    memcpy(m, block_words, 64);

    B3_ROUND_SCALAR(v, m); b3_permute_scalar(m);
    B3_ROUND_SCALAR(v, m); b3_permute_scalar(m);
    B3_ROUND_SCALAR(v, m); b3_permute_scalar(m);
    B3_ROUND_SCALAR(v, m); b3_permute_scalar(m);
    B3_ROUND_SCALAR(v, m); b3_permute_scalar(m);
    B3_ROUND_SCALAR(v, m); b3_permute_scalar(m);
    B3_ROUND_SCALAR(v, m);

    for (int i = 0; i < 8; i++) {
        out[i]     = v[i] ^ v[i + 8];
        out[i + 8] = v[i + 8] ^ cv[i];
    }
}

static inline void b3_hash_generic(
    const uint32_t key_words[8],
    uint32_t base_flags,
    const uint8_t *msg,
    size_t msg_len,
    uint8_t *out,
    size_t out_len
) {
    uint32_t cv_stack[54][8];
    int stack_len = 0;
    uint64_t chunk_counter = 0;
    size_t pos = 0;

    if (msg_len <= 1024) {
        uint32_t cv[8];
        memcpy(cv, key_words, 32);
        size_t rem = msg_len;
        size_t off = 0;
        int first = 1;
        do {
            uint32_t blk[16] = {0};
            uint32_t take = (rem > 64) ? 64u : (uint32_t)rem;
            if (take > 0) memcpy(blk, msg + off, take);
            uint32_t fl = base_flags;
            if (first) fl |= B3_CHUNK_START;
            if (rem <= 64) {
                fl |= B3_CHUNK_END | B3_ROOT;
                uint32_t out_blk[16];
                uint64_t out_ctr = 0;
                size_t written = 0;
                while (written < out_len) {
                    b3_compress_scalar(cv, blk, out_ctr, take, fl, out_blk);
                    size_t cp = out_len - written;
                    if (cp > 64) cp = 64;
                    memcpy(out + written, out_blk, cp);
                    written += cp;
                    out_ctr++;
                }
                return;
            }
            uint32_t out_blk[16];
            b3_compress_scalar(cv, blk, 0, take, fl, out_blk);
            memcpy(cv, out_blk, 32);
            off += take;
            rem -= take;
            first = 0;
        } while (1);
    }

    while (pos < msg_len) {
        size_t chunk_len = msg_len - pos;
        if (chunk_len > 1024) chunk_len = 1024;
        uint32_t cv[8];
        memcpy(cv, key_words, 32);
        size_t coff = 0;
        while (coff < chunk_len) {
            uint32_t blk[16] = {0};
            uint32_t take = (chunk_len - coff > 64) ? 64u : (uint32_t)(chunk_len - coff);
            memcpy(blk, msg + pos + coff, take);
            uint32_t fl = base_flags;
            if (coff == 0) fl |= B3_CHUNK_START;
            if (coff + take == chunk_len) fl |= B3_CHUNK_END;
            uint32_t out_blk[16];
            b3_compress_scalar(cv, blk, chunk_counter, take, fl, out_blk);
            memcpy(cv, out_blk, 32);
            coff += take;
        }
        pos += chunk_len;
        chunk_counter++;

        if (pos < msg_len) {
            uint64_t total_chunks = chunk_counter;
            while ((total_chunks & 1u) == 0u) {
                uint32_t parent_blk[16];
                memcpy(parent_blk, cv_stack[stack_len - 1], 32);
                memcpy(parent_blk + 8, cv, 32);
                stack_len--;
                uint32_t out_blk[16];
                b3_compress_scalar(key_words, parent_blk, 0, 64, base_flags | B3_PARENT, out_blk);
                memcpy(cv, out_blk, 32);
                total_chunks >>= 1;
            }
            memcpy(cv_stack[stack_len++], cv, 32);
        } else {
            uint32_t right_cv[8];
            memcpy(right_cv, cv, 32);
            while (stack_len > 1) {
                uint32_t parent_blk[16];
                memcpy(parent_blk, cv_stack[stack_len - 1], 32);
                memcpy(parent_blk + 8, right_cv, 32);
                stack_len--;
                uint32_t out_blk[16];
                b3_compress_scalar(key_words, parent_blk, 0, 64, base_flags | B3_PARENT, out_blk);
                memcpy(right_cv, out_blk, 32);
            }
            uint32_t root_blk[16];
            memcpy(root_blk, cv_stack[0], 32);
            memcpy(root_blk + 8, right_cv, 32);
            uint64_t out_ctr = 0;
            size_t written = 0;
            while (written < out_len) {
                uint32_t out_blk[16];
                b3_compress_scalar(key_words, root_blk, out_ctr, 64, base_flags | B3_PARENT | B3_ROOT, out_blk);
                size_t cp = out_len - written;
                if (cp > 64) cp = 64;
                memcpy(out + written, out_blk, cp);
                written += cp;
                out_ctr++;
            }
        }
    }
}

static inline void b3_hash_std(const uint8_t *msg, size_t msg_len, uint8_t *out, size_t out_len) {
    static const uint32_t iv[8] = {B3_IV0,B3_IV1,B3_IV2,B3_IV3,B3_IV4,B3_IV5,B3_IV6,B3_IV7};
    b3_hash_generic(iv, 0u, msg, msg_len, out, out_len);
}

static inline void b3_keyed_hash_scalar(
    const uint32_t key_words[8],
    const uint8_t *msg,
    size_t msg_len,
    uint8_t *out,
    size_t out_len
) {
    b3_hash_generic(key_words, B3_KEYED_HASH, msg, msg_len, out, out_len);
}

/* =========================================================================
 * AVX-512 16-Way Parallel BLAKE3 Engine (Zen 5 Hyper-Tuned)
 *
 * Key Zen 5 optimizations:
 *   1. Always-inline specialized 32B / 48B / 64B zero-word-pruned kernels
 *   2. Optional vpshufb for rot16/rot8 (-DB3_USE_VPSHUFB=1) to split load
 *      between shift ports and shuffle ports on Zen 5!
 *   3. Round 6 dead-op elimination (skip final b-rotations on 16B output)
 *   4. Zero-copy direct-register 16x16B <-> 4xZMM pack/unpack transposes
 * ========================================================================= */

#define B3_ADD(x, y) _mm512_add_epi32((x), (y))
#define B3_XOR(x, y) _mm512_xor_si512((x), (y))
#define B3_ROR12(x)  _mm512_ror_epi32((x), 12)
#define B3_ROR7(x)   _mm512_ror_epi32((x), 7)

#ifdef B3_USE_VPSHUFB
  #define B3_DECL_ROT_MASKS \
    const __m512i _b3_r16 = _mm512_set4_epi32(0x0D0C0F0E, 0x09080B0A, 0x05040706, 0x01000302); \
    const __m512i _b3_r8  = _mm512_set4_epi32(0x0C0F0E0D, 0x080B0A09, 0x04070605, 0x00030201);
  #define B3_ROR16(x) _mm512_shuffle_epi8((x), _b3_r16)
  #define B3_ROR8(x)  _mm512_shuffle_epi8((x), _b3_r8)
#else
  #define B3_DECL_ROT_MASKS
  #define B3_ROR16(x) _mm512_ror_epi32((x), 16)
  #define B3_ROR8(x)  _mm512_ror_epi32((x), 8)
#endif

#define B3_G_FF(a, b, c, d, mx, my) do { \
    a = B3_ADD(B3_ADD(a, b), mx);        \
    d = B3_ROR16(B3_XOR(d, a));          \
    c = B3_ADD(c, d);                    \
    b = B3_ROR12(B3_XOR(b, c));          \
    a = B3_ADD(B3_ADD(a, b), my);        \
    d = B3_ROR8(B3_XOR(d, a));           \
    c = B3_ADD(c, d);                    \
    b = B3_ROR7(B3_XOR(b, c));           \
} while (0)

#define B3_G_FZ(a, b, c, d, mx) do {     \
    a = B3_ADD(B3_ADD(a, b), mx);        \
    d = B3_ROR16(B3_XOR(d, a));          \
    c = B3_ADD(c, d);                    \
    b = B3_ROR12(B3_XOR(b, c));          \
    a = B3_ADD(a, b);                    \
    d = B3_ROR8(B3_XOR(d, a));           \
    c = B3_ADD(c, d);                    \
    b = B3_ROR7(B3_XOR(b, c));           \
} while (0)

#define B3_G_ZF(a, b, c, d, my) do {     \
    a = B3_ADD(a, b);                    \
    d = B3_ROR16(B3_XOR(d, a));          \
    c = B3_ADD(c, d);                    \
    b = B3_ROR12(B3_XOR(b, c));          \
    a = B3_ADD(B3_ADD(a, b), my);        \
    d = B3_ROR8(B3_XOR(d, a));           \
    c = B3_ADD(c, d);                    \
    b = B3_ROR7(B3_XOR(b, c));           \
} while (0)

#define B3_G_ZZ(a, b, c, d) do {         \
    a = B3_ADD(a, b);                    \
    d = B3_ROR16(B3_XOR(d, a));          \
    c = B3_ADD(c, d);                    \
    b = B3_ROR12(B3_XOR(b, c));          \
    a = B3_ADD(a, b);                    \
    d = B3_ROR8(B3_XOR(d, a));           \
    c = B3_ADD(c, d);                    \
    b = B3_ROR7(B3_XOR(b, c));           \
} while (0)

/* Round-6 diagonal G variants when only v0..v3 & v8..v11 (16B output) are live:
 * skips dead final `b = ror7(b ^ c)`! */
#define B3_G_FF_LAST16(a, b, c, d, mx, my) do { \
    a = B3_ADD(B3_ADD(a, b), mx);               \
    d = B3_ROR16(B3_XOR(d, a));                 \
    c = B3_ADD(c, d);                           \
    b = B3_ROR12(B3_XOR(b, c));                 \
    a = B3_ADD(B3_ADD(a, b), my);               \
    d = B3_ROR8(B3_XOR(d, a));                  \
    c = B3_ADD(c, d);                           \
} while (0)

#define B3_G_FZ_LAST16(a, b, c, d, mx) do {     \
    a = B3_ADD(B3_ADD(a, b), mx);               \
    d = B3_ROR16(B3_XOR(d, a));                 \
    c = B3_ADD(c, d);                           \
    b = B3_ROR12(B3_XOR(b, c));                 \
    a = B3_ADD(a, b);                           \
    d = B3_ROR8(B3_XOR(d, a));                  \
    c = B3_ADD(c, d);                           \
} while (0)

#define B3_G_ZF_LAST16(a, b, c, d, my) do {     \
    a = B3_ADD(a, b);                           \
    d = B3_ROR16(B3_XOR(d, a));                 \
    c = B3_ADD(c, d);                           \
    b = B3_ROR12(B3_XOR(b, c));                 \
    a = B3_ADD(B3_ADD(a, b), my);               \
    d = B3_ROR8(B3_XOR(d, a));                  \
    c = B3_ADD(c, d);                           \
} while (0)

#define B3_G_ZZ_LAST16(a, b, c, d) do {         \
    a = B3_ADD(a, b);                           \
    d = B3_ROR16(B3_XOR(d, a));                 \
    c = B3_ADD(c, d);                           \
    b = B3_ROR12(B3_XOR(b, c));                 \
    a = B3_ADD(a, b);                           \
    d = B3_ROR8(B3_XOR(d, a));                  \
    c = B3_ADD(c, d);                           \
} while (0)

/* -------------------------------------------------------------------------
 * Kernel 1: 16-way BLAKE3 compression for 32-byte input (m[8..15] == 0)
 * Outputs first 16 bytes (4 x __m512i: out0..out3).
 * ALWAYS INLINED into tight chain loops -> ZERO call spills!
 * ------------------------------------------------------------------------- */
static inline __attribute__((always_inline)) void b3_compress_16x_32B_out16(
    const __m512i cv[8],
    __m512i m0, __m512i m1, __m512i m2, __m512i m3,
    __m512i m4, __m512i m5, __m512i m6, __m512i m7,
    uint32_t flags,
    __m512i *o0, __m512i *o1, __m512i *o2, __m512i *o3
) {
    B3_DECL_ROT_MASKS
    __m512i v0  = cv[0], v1  = cv[1], v2  = cv[2], v3  = cv[3];
    __m512i v4  = cv[4], v5  = cv[5], v6  = cv[6], v7  = cv[7];
    __m512i v8  = _mm512_set1_epi32((int)B3_IV0);
    __m512i v9  = _mm512_set1_epi32((int)B3_IV1);
    __m512i v10 = _mm512_set1_epi32((int)B3_IV2);
    __m512i v11 = _mm512_set1_epi32((int)B3_IV3);
    __m512i v12 = _mm512_setzero_si512();
    __m512i v13 = _mm512_setzero_si512();
    __m512i v14 = _mm512_set1_epi32(32);
    __m512i v15 = _mm512_set1_epi32((int)flags);

    /* Round 0 */
    B3_G_FF(v0, v4, v8,  v12, m0, m1);
    B3_G_FF(v1, v5, v9,  v13, m2, m3);
    B3_G_FF(v2, v6, v10, v14, m4, m5);
    B3_G_FF(v3, v7, v11, v15, m6, m7);
    B3_G_ZZ(v0, v5, v10, v15);
    B3_G_ZZ(v1, v6, v11, v12);
    B3_G_ZZ(v2, v7, v8,  v13);
    B3_G_ZZ(v3, v4, v9,  v14);

    /* Round 1 */
    B3_G_FF(v0, v4, v8,  v12, m2, m6);
    B3_G_FZ(v1, v5, v9,  v13, m3);
    B3_G_FF(v2, v6, v10, v14, m7, m0);
    B3_G_FZ(v3, v7, v11, v15, m4);
    B3_G_FZ(v0, v5, v10, v15, m1);
    B3_G_ZF(v1, v6, v11, v12, m5);
    B3_G_ZZ(v2, v7, v8,  v13);
    B3_G_ZZ(v3, v4, v9,  v14);

    /* Round 2 */
    B3_G_FF(v0, v4, v8,  v12, m3, m4);
    B3_G_ZZ(v1, v5, v9,  v13);
    B3_G_ZF(v2, v6, v10, v14, m2);
    B3_G_FZ(v3, v7, v11, v15, m7);
    B3_G_FF(v0, v5, v10, v15, m6, m5);
    B3_G_ZF(v1, v6, v11, v12, m0);
    B3_G_ZZ(v2, v7, v8,  v13);
    B3_G_ZF(v3, v4, v9,  v14, m1);

    /* Round 3 */
    B3_G_ZF(v0, v4, v8,  v12, m7);
    B3_G_ZZ(v1, v5, v9,  v13);
    B3_G_ZF(v2, v6, v10, v14, m3);
    B3_G_ZZ(v3, v7, v11, v15);
    B3_G_FF(v0, v5, v10, v15, m4, m0);
    B3_G_ZF(v1, v6, v11, v12, m2);
    B3_G_FZ(v2, v7, v8,  v13, m5);
    B3_G_FF(v3, v4, v9,  v14, m1, m6);

    /* Round 4 */
    B3_G_ZZ(v0, v4, v8,  v12);
    B3_G_ZZ(v1, v5, v9,  v13);
    B3_G_ZZ(v2, v6, v10, v14);
    B3_G_ZZ(v3, v7, v11, v15);
    B3_G_FF(v0, v5, v10, v15, m7, m2);
    B3_G_FF(v1, v6, v11, v12, m5, m3);
    B3_G_FF(v2, v7, v8,  v13, m0, m1);
    B3_G_FF(v3, v4, v9,  v14, m6, m4);

    /* Round 5 */
    B3_G_ZZ(v0, v4, v8,  v12);
    B3_G_ZF(v1, v5, v9,  v13, m5);
    B3_G_ZZ(v2, v6, v10, v14);
    B3_G_ZF(v3, v7, v11, v15, m1);
    B3_G_ZF(v0, v5, v10, v15, m3);
    B3_G_FZ(v1, v6, v11, v12, m0);
    B3_G_FF(v2, v7, v8,  v13, m2, m6);
    B3_G_FF(v3, v4, v9,  v14, m4, m7);

    /* Round 6 (skip dead b-rotations in diagonal half-round) */
    B3_G_ZZ(v0, v4, v8,  v12);
    B3_G_FF(v1, v5, v9,  v13, m5, m0);
    B3_G_FZ(v2, v6, v10, v14, m1);
    B3_G_ZF(v3, v7, v11, v15, m6);
    B3_G_ZZ_LAST16(v0, v5, v10, v15);
    B3_G_FZ_LAST16(v1, v6, v11, v12, m2);
    B3_G_FF_LAST16(v2, v7, v8,  v13, m3, m4);
    B3_G_FZ_LAST16(v3, v4, v9,  v14, m7);

    *o0 = B3_XOR(v0, v8);
    *o1 = B3_XOR(v1, v9);
    *o2 = B3_XOR(v2, v10);
    *o3 = B3_XOR(v3, v11);
}

/* -------------------------------------------------------------------------
 * Kernel 2: 16-way BLAKE3 compression for 48-byte input (m[12..15] == 0)
 * Used for Merkle parent nodes: left(16B) || right(16B) || meta(16B).
 * ------------------------------------------------------------------------- */
static inline __attribute__((always_inline)) void b3_compress_16x_48B_out16(
    const __m512i cv[8],
    __m512i m0, __m512i m1, __m512i m2,  __m512i m3,
    __m512i m4, __m512i m5, __m512i m6,  __m512i m7,
    __m512i m8, __m512i m9, __m512i m10, __m512i m11,
    uint32_t flags,
    __m512i *o0, __m512i *o1, __m512i *o2, __m512i *o3
) {
    B3_DECL_ROT_MASKS
    __m512i v0  = cv[0], v1  = cv[1], v2  = cv[2], v3  = cv[3];
    __m512i v4  = cv[4], v5  = cv[5], v6  = cv[6], v7  = cv[7];
    __m512i v8  = _mm512_set1_epi32((int)B3_IV0);
    __m512i v9  = _mm512_set1_epi32((int)B3_IV1);
    __m512i v10 = _mm512_set1_epi32((int)B3_IV2);
    __m512i v11 = _mm512_set1_epi32((int)B3_IV3);
    __m512i v12 = _mm512_setzero_si512();
    __m512i v13 = _mm512_setzero_si512();
    __m512i v14 = _mm512_set1_epi32(48);
    __m512i v15 = _mm512_set1_epi32((int)flags);

    /* Round 0 */
    B3_G_FF(v0, v4, v8,  v12, m0,  m1);
    B3_G_FF(v1, v5, v9,  v13, m2,  m3);
    B3_G_FF(v2, v6, v10, v14, m4,  m5);
    B3_G_FF(v3, v7, v11, v15, m6,  m7);
    B3_G_FF(v0, v5, v10, v15, m8,  m9);
    B3_G_FF(v1, v6, v11, v12, m10, m11);
    B3_G_ZZ(v2, v7, v8,  v13);
    B3_G_ZZ(v3, v4, v9,  v14);

    /* Round 1 */
    B3_G_FF(v0, v4, v8,  v12, m2, m6);
    B3_G_FF(v1, v5, v9,  v13, m3, m10);
    B3_G_FF(v2, v6, v10, v14, m7, m0);
    B3_G_FZ(v3, v7, v11, v15, m4);
    B3_G_FF(v0, v5, v10, v15, m1, m11);
    B3_G_ZF(v1, v6, v11, v12, m5);
    B3_G_FZ(v2, v7, v8,  v13, m9);
    B3_G_ZF(v3, v4, v9,  v14, m8);

    /* Round 2 */
    B3_G_FF(v0, v4, v8,  v12, m3, m4);
    B3_G_FZ(v1, v5, v9,  v13, m10);
    B3_G_ZF(v2, v6, v10, v14, m2);
    B3_G_FZ(v3, v7, v11, v15, m7);
    B3_G_FF(v0, v5, v10, v15, m6, m5);
    B3_G_FF(v1, v6, v11, v12, m9, m0);
    B3_G_FZ(v2, v7, v8,  v13, m11);
    B3_G_FF(v3, v4, v9,  v14, m8, m1);

    /* Round 3 */
    B3_G_FF(v0, v4, v8,  v12, m10, m7);
    B3_G_ZF(v1, v5, v9,  v13, m9);
    B3_G_ZF(v2, v6, v10, v14, m3);
    B3_G_ZZ(v3, v7, v11, v15);
    B3_G_FF(v0, v5, v10, v15, m4, m0);
    B3_G_FF(v1, v6, v11, v12, m11, m2);
    B3_G_FF(v2, v7, v8,  v13, m5, m8);
    B3_G_FF(v3, v4, v9,  v14, m1, m6);

    /* Round 4 */
    B3_G_ZZ(v0, v4, v8,  v12);
    B3_G_FF(v1, v5, v9,  v13, m9, m11);
    B3_G_ZF(v2, v6, v10, v14, m10);
    B3_G_ZF(v3, v7, v11, v15, m8);
    B3_G_FF(v0, v5, v10, v15, m7, m2);
    B3_G_FF(v1, v6, v11, v12, m5, m3);
    B3_G_FF(v2, v7, v8,  v13, m0, m1);
    B3_G_FF(v3, v4, v9,  v14, m6, m4);

    /* Round 5 */
    B3_G_FZ(v0, v4, v8,  v12, m9);
    B3_G_FF(v1, v5, v9,  v13, m11, m5);
    B3_G_FZ(v2, v6, v10, v14, m8);
    B3_G_ZF(v3, v7, v11, v15, m1);
    B3_G_ZF(v0, v5, v10, v15, m3);
    B3_G_FF(v1, v6, v11, v12, m0, m10);
    B3_G_FF(v2, v7, v8,  v13, m2, m6);
    B3_G_FF(v3, v4, v9,  v14, m4, m7);

    /* Round 6 */
    B3_G_FZ(v0, v4, v8,  v12, m11);
    B3_G_FF(v1, v5, v9,  v13, m5, m0);
    B3_G_FF(v2, v6, v10, v14, m1, m9);
    B3_G_FF(v3, v7, v11, v15, m8, m6);
    B3_G_ZF_LAST16(v0, v5, v10, v15, m10);
    B3_G_FZ_LAST16(v1, v6, v11, v12, m2);
    B3_G_FF_LAST16(v2, v7, v8,  v13, m3, m4);
    B3_G_FZ_LAST16(v3, v4, v9,  v14, m7);

    *o0 = B3_XOR(v0, v8);
    *o1 = B3_XOR(v1, v9);
    *o2 = B3_XOR(v2, v10);
    *o3 = B3_XOR(v3, v11);
}

/* -------------------------------------------------------------------------
 * Kernel 3: Full 64-byte 16-way BLAKE3 compression (outputs 8 x __m512i = 32B)
 * ------------------------------------------------------------------------- */
static inline __attribute__((always_inline)) void b3_compress_16x_ctr_out32(
    const __m512i cv[8],
    const __m512i m[16],
    uint64_t counter,
    uint32_t block_len,
    uint32_t flags,
    __m512i out[8]
) {
    B3_DECL_ROT_MASKS
    __m512i v0  = cv[0], v1  = cv[1], v2  = cv[2], v3  = cv[3];
    __m512i v4  = cv[4], v5  = cv[5], v6  = cv[6], v7  = cv[7];
    __m512i v8  = _mm512_set1_epi32((int)B3_IV0);
    __m512i v9  = _mm512_set1_epi32((int)B3_IV1);
    __m512i v10 = _mm512_set1_epi32((int)B3_IV2);
    __m512i v11 = _mm512_set1_epi32((int)B3_IV3);
    __m512i v12 = _mm512_set1_epi32((int)(uint32_t)counter);
    __m512i v13 = _mm512_set1_epi32((int)(uint32_t)(counter >> 32));
    __m512i v14 = _mm512_set1_epi32((int)block_len);
    __m512i v15 = _mm512_set1_epi32((int)flags);

    /* Round 0 */
    B3_G_FF(v0, v4, v8,  v12, m[0],  m[1]);
    B3_G_FF(v1, v5, v9,  v13, m[2],  m[3]);
    B3_G_FF(v2, v6, v10, v14, m[4],  m[5]);
    B3_G_FF(v3, v7, v11, v15, m[6],  m[7]);
    B3_G_FF(v0, v5, v10, v15, m[8],  m[9]);
    B3_G_FF(v1, v6, v11, v12, m[10], m[11]);
    B3_G_FF(v2, v7, v8,  v13, m[12], m[13]);
    B3_G_FF(v3, v4, v9,  v14, m[14], m[15]);

    /* Round 1 */
    B3_G_FF(v0, v4, v8,  v12, m[2],  m[6]);
    B3_G_FF(v1, v5, v9,  v13, m[3],  m[10]);
    B3_G_FF(v2, v6, v10, v14, m[7],  m[0]);
    B3_G_FF(v3, v7, v11, v15, m[4],  m[13]);
    B3_G_FF(v0, v5, v10, v15, m[1],  m[11]);
    B3_G_FF(v1, v6, v11, v12, m[12], m[5]);
    B3_G_FF(v2, v7, v8,  v13, m[9],  m[14]);
    B3_G_FF(v3, v4, v9,  v14, m[15], m[8]);

    /* Round 2 */
    B3_G_FF(v0, v4, v8,  v12, m[3],  m[4]);
    B3_G_FF(v1, v5, v9,  v13, m[10], m[12]);
    B3_G_FF(v2, v6, v10, v14, m[13], m[2]);
    B3_G_FF(v3, v7, v11, v15, m[7],  m[14]);
    B3_G_FF(v0, v5, v10, v15, m[6],  m[5]);
    B3_G_FF(v1, v6, v11, v12, m[9],  m[0]);
    B3_G_FF(v2, v7, v8,  v13, m[11], m[15]);
    B3_G_FF(v3, v4, v9,  v14, m[8],  m[1]);

    /* Round 3 */
    B3_G_FF(v0, v4, v8,  v12, m[10], m[7]);
    B3_G_FF(v1, v5, v9,  v13, m[12], m[9]);
    B3_G_FF(v2, v6, v10, v14, m[14], m[3]);
    B3_G_FF(v3, v7, v11, v15, m[13], m[15]);
    B3_G_FF(v0, v5, v10, v15, m[4],  m[0]);
    B3_G_FF(v1, v6, v11, v12, m[11], m[2]);
    B3_G_FF(v2, v7, v8,  v13, m[5],  m[8]);
    B3_G_FF(v3, v4, v9,  v14, m[1],  m[6]);

    /* Round 4 */
    B3_G_FF(v0, v4, v8,  v12, m[12], m[13]);
    B3_G_FF(v1, v5, v9,  v13, m[9],  m[11]);
    B3_G_FF(v2, v6, v10, v14, m[15], m[10]);
    B3_G_FF(v3, v7, v11, v15, m[14], m[8]);
    B3_G_FF(v0, v5, v10, v15, m[7],  m[2]);
    B3_G_FF(v1, v6, v11, v12, m[5],  m[3]);
    B3_G_FF(v2, v7, v8,  v13, m[0],  m[1]);
    B3_G_FF(v3, v4, v9,  v14, m[6],  m[4]);

    /* Round 5 */
    B3_G_FF(v0, v4, v8,  v12, m[9],  m[14]);
    B3_G_FF(v1, v5, v9,  v13, m[11], m[5]);
    B3_G_FF(v2, v6, v10, v14, m[8],  m[12]);
    B3_G_FF(v3, v7, v11, v15, m[15], m[1]);
    B3_G_FF(v0, v5, v10, v15, m[13], m[3]);
    B3_G_FF(v1, v6, v11, v12, m[0],  m[10]);
    B3_G_FF(v2, v7, v8,  v13, m[2],  m[6]);
    B3_G_FF(v3, v4, v9,  v14, m[4],  m[7]);

    /* Round 6 */
    B3_G_FF(v0, v4, v8,  v12, m[11], m[15]);
    B3_G_FF(v1, v5, v9,  v13, m[5],  m[0]);
    B3_G_FF(v2, v6, v10, v14, m[1],  m[9]);
    B3_G_FF(v3, v7, v11, v15, m[8],  m[6]);
    B3_G_FF(v0, v5, v10, v15, m[14], m[10]);
    B3_G_FF(v1, v6, v11, v12, m[2],  m[12]);
    B3_G_FF(v2, v7, v8,  v13, m[3],  m[4]);
    B3_G_FF(v3, v4, v9,  v14, m[7],  m[13]);

    out[0] = B3_XOR(v0, v8);
    out[1] = B3_XOR(v1, v9);
    out[2] = B3_XOR(v2, v10);
    out[3] = B3_XOR(v3, v11);
    out[4] = B3_XOR(v4, v12);
    out[5] = B3_XOR(v5, v13);
    out[6] = B3_XOR(v6, v14);
    out[7] = B3_XOR(v7, v15);
}

static inline __attribute__((always_inline)) void b3_compress_16x_full_out32(
    const __m512i cv[8],
    const __m512i m[16],
    uint32_t block_len,
    uint32_t flags,
    __m512i out[8]
) {
    b3_compress_16x_ctr_out32(cv, m, 0ULL, block_len, flags, out);
}

/* Standard multi-chunk BLAKE3 streaming state for 16-way leaves whose total size
 * is n_chunks * 256 bytes (exact match to b3_hash_std for ALL leaf sizes, including
 * 768 B, 1,536 B, 6,144 B, and 24,576 B). */
typedef struct {
    __m512i cv[8];
    __m512i stack[8][8]; /* up to 2^8 = 256 chunks = 256 KiB per leaf */
    int     stack_len;
} b3_wide_leaf_16x_t;

static inline void b3_wide_leaf_init_16x(b3_wide_leaf_16x_t *st) {
    st->cv[0] = _mm512_set1_epi32((int)B3_IV0); st->cv[1] = _mm512_set1_epi32((int)B3_IV1);
    st->cv[2] = _mm512_set1_epi32((int)B3_IV2); st->cv[3] = _mm512_set1_epi32((int)B3_IV3);
    st->cv[4] = _mm512_set1_epi32((int)B3_IV4); st->cv[5] = _mm512_set1_epi32((int)B3_IV5);
    st->cv[6] = _mm512_set1_epi32((int)B3_IV6); st->cv[7] = _mm512_set1_epi32((int)B3_IV7);
    st->stack_len = 0;
}

static inline void b3_wide_leaf_feed_4blk_16x(
    b3_wide_leaf_16x_t *st,
    const __m512i m0[16], const __m512i m1[16], const __m512i m2[16], const __m512i m3[16],
    int c, int n_chunks
) {
    const __m512i iv[8] = {
        _mm512_set1_epi32((int)B3_IV0), _mm512_set1_epi32((int)B3_IV1),
        _mm512_set1_epi32((int)B3_IV2), _mm512_set1_epi32((int)B3_IV3),
        _mm512_set1_epi32((int)B3_IV4), _mm512_set1_epi32((int)B3_IV5),
        _mm512_set1_epi32((int)B3_IV6), _mm512_set1_epi32((int)B3_IV7)
    };
    const int is_single_chunk = (n_chunks <= 4);
    const int chunk_start_c   = ((c & 3) == 0);
    const int is_last_c       = (c == n_chunks - 1);
    const int chunk_end_c     = ((c & 3) == 3) || is_last_c;
    const uint64_t ctr        = (uint64_t)(c >> 2);

    if (chunk_start_c) {
        for (int i = 0; i < 8; i++) st->cv[i] = iv[i];
    }
    uint32_t fl0 = chunk_start_c ? B3_CHUNK_START : 0u;
    uint32_t fl3 = chunk_end_c ? (B3_CHUNK_END | (is_single_chunk ? B3_ROOT : 0u)) : 0u;
    b3_compress_16x_ctr_out32(st->cv, m0, ctr, 64, fl0, st->cv);
    b3_compress_16x_ctr_out32(st->cv, m1, ctr, 64, 0u,  st->cv);
    b3_compress_16x_ctr_out32(st->cv, m2, ctr, 64, 0u,  st->cv);
    b3_compress_16x_ctr_out32(st->cv, m3, ctr, 64, fl3, st->cv);

    if (!is_single_chunk && chunk_end_c) {
        if (!is_last_c) {
            uint64_t total_chunks = ctr + 1ULL;
            while ((total_chunks & 1ULL) == 0ULL) {
                __m512i pm[16];
                st->stack_len--;
                for (int i = 0; i < 8; i++) { pm[i] = st->stack[st->stack_len][i]; pm[8 + i] = st->cv[i]; }
                b3_compress_16x_ctr_out32(iv, pm, 0ULL, 64, B3_PARENT, st->cv);
                total_chunks >>= 1;
            }
            for (int i = 0; i < 8; i++) st->stack[st->stack_len][i] = st->cv[i];
            st->stack_len++;
        } else {
            while (st->stack_len > 1) {
                __m512i pm[16];
                st->stack_len--;
                for (int i = 0; i < 8; i++) { pm[i] = st->stack[st->stack_len][i]; pm[8 + i] = st->cv[i]; }
                b3_compress_16x_ctr_out32(iv, pm, 0ULL, 64, B3_PARENT, st->cv);
            }
            __m512i rm[16];
            for (int i = 0; i < 8; i++) { rm[i] = st->stack[0][i]; rm[8 + i] = st->cv[i]; }
            b3_compress_16x_ctr_out32(iv, rm, 0ULL, 64, B3_PARENT | B3_ROOT, st->cv);
        }
    }
}


/* =========================================================================
 * Fast 16x4 AVX-512 Matrix Transpose (AoS 16 x 16B <-> SoA 4 x __m512i)
 * ========================================================================= */
static inline __attribute__((always_inline)) void b3_transpose4_to_soa4(
    __m512i r0, __m512i r1, __m512i r2, __m512i r3,
    __m512i *w0, __m512i *w1, __m512i *w2, __m512i *w3
) {
    __m512i t0 = _mm512_unpacklo_epi32(r0, r1);
    __m512i t1 = _mm512_unpackhi_epi32(r0, r1);
    __m512i t2 = _mm512_unpacklo_epi32(r2, r3);
    __m512i t3 = _mm512_unpackhi_epi32(r2, r3);

    __m512i u0 = _mm512_unpacklo_epi64(t0, t2);
    __m512i u1 = _mm512_unpackhi_epi64(t0, t2);
    __m512i u2 = _mm512_unpacklo_epi64(t1, t3);
    __m512i u3 = _mm512_unpackhi_epi64(t1, t3);

    const __m512i idx = _mm512_setr_epi32(
        0, 4, 8, 12,  1, 5, 9, 13,  2, 6, 10, 14,  3, 7, 11, 15
    );
    *w0 = _mm512_permutexvar_epi32(idx, u0);
    *w1 = _mm512_permutexvar_epi32(idx, u1);
    *w2 = _mm512_permutexvar_epi32(idx, u2);
    *w3 = _mm512_permutexvar_epi32(idx, u3);
}

static inline __attribute__((always_inline)) void b3_aos16_to_soa4(
    const uint8_t in[16][16],
    __m512i *w0, __m512i *w1, __m512i *w2, __m512i *w3
) {
    __m512i r0 = _mm512_loadu_si512((const void *)in[0]);
    __m512i r1 = _mm512_loadu_si512((const void *)in[4]);
    __m512i r2 = _mm512_loadu_si512((const void *)in[8]);
    __m512i r3 = _mm512_loadu_si512((const void *)in[12]);
    b3_transpose4_to_soa4(r0, r1, r2, r3, w0, w1, w2, w3);
}

static inline __attribute__((always_inline)) __m512i b3_pack4_128(
    const void *p0, const void *p1, const void *p2, const void *p3
) {
    __m128i a0 = _mm_loadu_si128((const __m128i *)p0);
    __m128i a1 = _mm_loadu_si128((const __m128i *)p1);
    __m128i a2 = _mm_loadu_si128((const __m128i *)p2);
    __m128i a3 = _mm_loadu_si128((const __m128i *)p3);
    __m512i r = _mm512_castsi128_si512(a0);
    r = _mm512_inserti32x4(r, a1, 1);
    r = _mm512_inserti32x4(r, a2, 2);
    r = _mm512_inserti32x4(r, a3, 3);
    return r;
}

static inline __attribute__((always_inline)) void b3_soa4_to_aos4zmm(
    __m512i w0, __m512i w1, __m512i w2, __m512i w3,
    __m512i *u0, __m512i *u1, __m512i *u2, __m512i *u3
) {
    const __m512i idx = _mm512_setr_epi32(
        0, 4, 8, 12,  1, 5, 9, 13,  2, 6, 10, 14,  3, 7, 11, 15
    );
    __m512i p0 = _mm512_permutexvar_epi32(idx, w0);
    __m512i p1 = _mm512_permutexvar_epi32(idx, w1);
    __m512i p2 = _mm512_permutexvar_epi32(idx, w2);
    __m512i p3 = _mm512_permutexvar_epi32(idx, w3);

    __m512i t0 = _mm512_unpacklo_epi32(p0, p1);
    __m512i t1 = _mm512_unpackhi_epi32(p0, p1);
    __m512i t2 = _mm512_unpacklo_epi32(p2, p3);
    __m512i t3 = _mm512_unpackhi_epi32(p2, p3);

    *u0 = _mm512_unpacklo_epi64(t0, t2);
    *u1 = _mm512_unpackhi_epi64(t0, t2);
    *u2 = _mm512_unpacklo_epi64(t1, t3);
    *u3 = _mm512_unpackhi_epi64(t1, t3);
}

static inline __attribute__((always_inline)) void b3_soa4_to_aos16(
    __m512i w0, __m512i w1, __m512i w2, __m512i w3,
    uint8_t out[16][16]
) {
    __m512i u0, u1, u2, u3;
    b3_soa4_to_aos4zmm(w0, w1, w2, w3, &u0, &u1, &u2, &u3);
    _mm512_storeu_si512((void *)out[0],  u0);
    _mm512_storeu_si512((void *)out[4],  u1);
    _mm512_storeu_si512((void *)out[8],  u2);
    _mm512_storeu_si512((void *)out[12], u3);
}

static inline void b3_broadcast_key(const uint32_t key[8], __m512i cv[8]) {
    for (int i = 0; i < 8; i++) cv[i] = _mm512_set1_epi32((int)key[i]);
}

static inline void b3_aos16_keys_to_soa8(const uint32_t keys[16][8], __m512i cv[8]) {
    uint8_t lo[16][16], hi[16][16];
    for (int i = 0; i < 16; i++) {
        memcpy(lo[i], &keys[i][0], 16);
        memcpy(hi[i], &keys[i][4], 16);
    }
    b3_aos16_to_soa4(lo, &cv[0], &cv[1], &cv[2], &cv[3]);
    b3_aos16_to_soa4(hi, &cv[4], &cv[5], &cv[6], &cv[7]);
}

#endif /* POH_WOTS_BLAKE3_AVX512_H */
