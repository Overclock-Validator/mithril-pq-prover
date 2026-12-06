/* Portable logical parity tiles for comparing full CPU proofs. Each group of
 * four 64-bit words is a K=256 tile. No tensor fragment or device emulation. */
enum { O1_K_WORDS = N_POLYS * 2048 / 64 };
typedef uint64_t o1_row_bits[O1_K_WORDS];

static void o1_pack_weights(const p1_fe_t *weights, o1_row_bits planes[256]) {
    _Static_assert(sizeof(p1_fe_t) == 32, "requires the RS32 256-bit field");
    memset(planes, 0, 256 * sizeof(*planes));
    for (int k = 0; k < N_POLYS * 2048; k++) {
        uint64_t limbs[4];
        memcpy(limbs, &weights[k], sizeof(limbs));
        for (int word = 0; word < 4; word++) {
            for (int bit = 0; bit < 64; bit++) {
                uint64_t v = (limbs[word] >> bit) & 1u;
                planes[64 * word + bit][k / 64] |= v << (k % 64);
            }
        }
    }
}

static void o1_project_half(const uint8_t *const polys[N_POLYS], unsigned high,
                            int half, const o1_row_bits wbits[256],
                            p1_fe_t tmp[64]) {
    o1_row_bits witness[64] = {0};
    for (int p = 0; p < N_POLYS; p++) {
        for (unsigned u = 0; u < 2048; u++) {
            unsigned k = 2048 * p + u;
            size_t offset = ((size_t)high * 2048 + u) * 16 + half * 8;
            uint64_t row;
            memcpy(&row, polys[p] + offset, sizeof(row));
            for (int l = 0; l < 64; l++)
                witness[l][k / 64] |= ((row >> l) & 1u) << (k % 64);
        }
    }
    for (int l = 0; l < 64; l++) {
        uint64_t limbs[4] = {0};
        for (int i = 0; i < 256; i++) {
            uint64_t raw = 0;
            for (int k = 0; k < O1_K_WORDS; k++)
                raw ^= wbits[i][k] & witness[l][k];
            limbs[i / 64] |= (uint64_t)__builtin_parityll(raw) << (i % 64);
        }
        memcpy(&tmp[l], limbs, sizeof(limbs));
    }
}
