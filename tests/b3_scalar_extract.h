#ifndef POH_WOTS_BLAKE3_AVX512_H
#define POH_WOTS_BLAKE3_AVX512_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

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

#endif
