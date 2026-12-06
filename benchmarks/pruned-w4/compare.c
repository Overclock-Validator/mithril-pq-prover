#include <time.h>
#include "mithril_sig_batch.h"

static double milliseconds(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return 1000.0 * now.tv_sec + now.tv_nsec / 1e6;
}

/* Compile the direct arm with main's W4 header preincluded. Fixture generation
 * and buffer layout are shared so all arms consume the same signatures. */
static int direct_pack(const pw4_dp_t *dp, const mithril_tx_sig_t *txs,
                       unsigned count, uint8_t *out, unsigned rows) {
    const size_t stride = PW4_VERIFY_PERMS * 64u;
    for (unsigned i = 0; i < count; i++) {
        const mithril_tx_sig_t *tx = &txs[i];
        uint8_t (*blocks)[64] = (uint8_t (*)[64])(out + i * stride);
        uint32_t perms = 0;
        if (!pw4_verify_and_extract_witness(dp, tx->pk_seed, tx->pk_root, tx->leaf_idx,
                tx->salt, tx->tx_id, tx->sig, blocks, &perms) || perms != PW4_VERIFY_PERMS)
            return 0;
    }
    memset(out + count * stride, 0, rows * 64u - count * stride);
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    const int nt = atoi(argv[1]); /* 0 selects the direct control */
    const unsigned rows = 16384, count = rows / PW4_VERIFY_PERMS;
    pw4_dp_t *dp = malloc(sizeof(*dp));
    mithril_tx_sig_t *txs = calloc(count, sizeof(*txs));
    uint8_t *out = malloc(rows * 64u);
    if (!dp || !txs || !out) return 1;
    pw4_dp_init(dp);
    if (!mithril_batch_keygen_and_sign_mt(dp, txs, count, 8, 0x20261205ULL ^ rows)) return 1;
    for (int i = 0; i < 12; i++) {
        memset(out, 0xff, rows * 64u);
        double start = milliseconds();
        int ok = nt ? mithril_batch_verify_and_pack_mt(dp, txs, count, rows, out, nt, NULL)
                    : direct_pack(dp, txs, count, out, rows);
        double end = milliseconds();
        if (!ok) return 1;
        /* Compare against the same canonical trace after each timed call. */
        if (!mithril_audit_packed_witness(dp, txs, count, out, rows)) return 1;
        printf("%d,%.6f,%.6f\n", i, end / 1000.0, end - start);
    }
    int ok = mithril_export_witness_file(argv[2], out, rows);
    free(out);
    free(txs);
    free(dp);
    return ok ? 0 : 1;
}
