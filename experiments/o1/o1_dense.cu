// A is [256][6144/32] packed uint32; B is [blocks][128][6144/32].
// Y is [blocks][128][16] little-endian uint16 limbs, in native field order.
// Launch one warp per block, grid (16 field tiles, 16 witness tiles, blocks).
extern "C" __global__ void o1_dense(const unsigned *a, const unsigned *b,
                                    unsigned short *y) {
    const unsigned lane = threadIdx.x;
    const unsigned group = lane / 4;
    const unsigned sub = lane % 4;
    const unsigned row = blockIdx.x * 16 + group;
    const unsigned column = blockIdx.y * 8 + group;
    constexpr unsigned words = 6144 / 32;
    const unsigned *b_col = b + (blockIdx.z * 128 + column) * words;
    int counts[4] = {};
    for (unsigned k = sub; k < words; k += 4) {
        const unsigned low = a[row * words + k];
        const unsigned high = a[(row + 8) * words + k];
        asm("mma.sync.aligned.m16n8k128.row.col.s32.b1.b1.s32.and.popc "
            "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
            : "+r"(counts[0]), "+r"(counts[1]), "+r"(counts[2]), "+r"(counts[3])
            : "r"(low), "r"(high), "r"(b_col[k]));
    }
    for (unsigned j = 0; j < 2; ++j) {
        unsigned low = __ballot_sync(0xffffffffu, counts[j] & 1);
        unsigned high = __ballot_sync(0xffffffffu, counts[2 + j] & 1);
        if (group == 0) {
            unsigned limb = 0;
            for (unsigned bit = 0; bit < 8; ++bit) {
                unsigned src = 4 * bit + sub;
                limb |= ((low >> src) & 1u) << bit;
                limb |= ((high >> src) & 1u) << (bit + 8);
            }
            unsigned witness = blockIdx.y * 8 + 2 * sub + j;
            y[(blockIdx.z * 128 + witness) * 16 + blockIdx.x] = limb;
        }
    }
}
