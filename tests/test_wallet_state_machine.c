/* ============================================================================
 * tests/test_wallet_state_machine.c
 *
 * SCOPE CLASSIFICATION: State-Machine Unit Test (Stubbed WOTS+C Crypto)
 *   This test exercises the hardened poh_protocol.c wallet state machine
 *   natively on any CPU without AVX-512 WOTS+C or live SLH-DSA hardware keys.
 *   It is explicitly DISTINCT from full end-to-end wallet integration testing
 *   (test_poh_wots.c with real OpenSSL 3.5+ SLH-DSA-SHA2-128s + WOTS+C).
 *
 * Tests 8 state-machine invariants:
 *   1. Pre-first-signature backup rollback + >60s wall-clock wait -> REFUSED
 *   2. >150-slot drift backup rollback + >60s wall-clock wait -> REFUSED
 *   3. Pre-sign durable reservation ceiling enforcement (POH_ERR_RESERVATION_EXCEEDED)
 *   4. Lease-backed recovery (poh_wallet_recover_auto with durable ceiling)
 *   5. Automatic fresh-session rotation (poh_wallet_recover_auto without durable ceiling)
 *   6. Crash-consistency: mid-sign crypto failure still burns slot watermark
 *   7. Same-slot concurrent / fee-bump retry -> REFUSED (POH_ERR_FEE_BUMP_SAME_SLOT)
 *   8. Shrinking durable reservation ceiling -> REFUSED (POH_ERR_STALE_OR_SAME_SLOT)
 * ============================================================================ */
#include <stdio.h>
#include <string.h>
#include <assert.h>
#include "poh_protocol.h"

static int g_inject_sign_failure = 0;

int poh_wots_keygen(poh_wots_sk_t *sk, const uint8_t sk_seed[32], const uint8_t pk_seed[WOTS_N], int nt) {
    (void)nt; (void)pk_seed; memset(sk, 0, sizeof(*sk));
    memcpy(sk->sk_seed, sk_seed, 32);
    return 0;
}
void poh_wots_sk_free(poh_wots_sk_t *sk) { (void)sk; }
int poh_wots_sign(const poh_wots_sk_t *sk, uint32_t leaf_idx, const uint8_t *msg, size_t msg_len, poh_wots_sig_t *sig, uint32_t *out_ctr) {
    (void)sk; (void)msg; (void)msg_len; (void)out_ctr;
    if (g_inject_sign_failure) return -1;
    memset(sig, 0, sizeof(*sig)); sig->leaf_idx = leaf_idx; return 0;
}
int poh_wots_verify_one(const poh_wots_pk_t *pk, const uint8_t *msg, size_t msg_len, const poh_wots_sig_t *sig) {
    (void)pk; (void)msg; (void)msg_len; (void)sig; return 1;
}

int main(void) {
    poh_wallet_t w;
    uint8_t sk1[32] = {1}, pk1[WOTS_N] = {2}, sk2[32] = {3}, pk2[WOTS_N] = {4};
    uint8_t msg[8] = {0xAA};
    uint64_t out_slot = 0; poh_wots_sig_t sig;

    assert(poh_wallet_init(&w, 1, 100000, sk1, pk1, 1) == 0);

    /* 1. Pre-first-signature backup rollback + >60s wall-clock wait -> REFUSED */
    poh_wallet_t pre_sig_bk = w;
    assert(poh_wallet_sign_tx(&w, 100001, 0, msg, sizeof(msg), &out_slot, &sig) == POH_OK);
    poh_wallet_mark_restored(&pre_sig_bk, 1000000ULL);
    assert(poh_wallet_complete_recovery(&pre_sig_bk, 1061000ULL, 0, 0) == POH_ERR_SESSION_ROTATION_REQUIRED);
    assert(poh_wallet_sign_tx(&pre_sig_bk, 100001, 0, msg, sizeof(msg), &out_slot, &sig) == POH_ERR_BACKUP_ROLLBACK_LOCKED);

    /* 2. >150-slot drift backup rollback + >60s wall-clock wait -> REFUSED */
    poh_wallet_t stale_bk = w;
    assert(poh_wallet_sign_tx(&w, 100500, 0, msg, sizeof(msg), &out_slot, &sig) == POH_OK);
    poh_wallet_mark_restored(&stale_bk, 1000000ULL);
    assert(poh_wallet_complete_recovery(&stale_bk, 1061000ULL, 0, 0) == POH_ERR_SESSION_ROTATION_REQUIRED);
    assert(poh_wallet_sign_tx(&stale_bk, 100500, 0, msg, sizeof(msg), &out_slot, &sig) == POH_ERR_BACKUP_ROLLBACK_LOCKED);

    /* 3 & 8. Durable reservation ceiling enforcement before signing + monotonic ceiling */
    assert(poh_wallet_reserve_durable_ceiling(&w, 100510) == POH_OK);
    assert(poh_wallet_reserve_durable_ceiling(&w, 100505) == POH_ERR_STALE_OR_SAME_SLOT); /* cannot shrink! */
    assert(poh_wallet_sign_tx(&w, 100511, 0, msg, sizeof(msg), &out_slot, &sig) == POH_ERR_RESERVATION_EXCEEDED);
    assert(poh_wallet_sign_tx(&w, 100510, 0, msg, sizeof(msg), &out_slot, &sig) == POH_OK);

    /* 4. Lease-backed recovery (poh_wallet_recover_auto with durable ceiling 100510) */
    int rotated = -1;
    assert(poh_wallet_recover_auto(&stale_bk, 1061000ULL, 1, 100510, 99, 100600, sk2, pk2, 1, &rotated) == POH_OK);
    assert(rotated == 0);
    assert(poh_wallet_sign_tx(&stale_bk, 100510, 0, msg, sizeof(msg), &out_slot, &sig) == POH_ERR_STALE_OR_SAME_SLOT);
    assert(poh_wallet_reserve_durable_ceiling(&stale_bk, 100520) == POH_OK);
    assert(poh_wallet_sign_tx(&stale_bk, 100511, 0, msg, sizeof(msg), &out_slot, &sig) == POH_OK);

    /* 5. Automatic fresh-session rotation when no durable reservation exists */
    /* Same device_id must be rejected! */
    assert(poh_wallet_recover_auto(&pre_sig_bk, 1061000ULL, 0, 0, 1, 100600, sk2, pk2, 1, &rotated) == POH_ERR_SESSION_ROTATION_REQUIRED);
    /* Fresh device_id=2 rotates cleanly */
    assert(poh_wallet_recover_auto(&pre_sig_bk, 1061000ULL, 0, 0, 2, 100600, sk2, pk2, 1, &rotated) == POH_OK);
    assert(rotated == 1 && pre_sig_bk.device_id == 2 && pre_sig_bk.recovery_cleared == 1);
    assert(poh_wallet_sign_tx(&pre_sig_bk, 100600, 0, msg, sizeof(msg), &out_slot, &sig) == POH_OK);

    /* 6. Crash-consistency: mid-sign failure STILL burns the slot watermark! */
    g_inject_sign_failure = 1;
    assert(poh_wallet_sign_tx(&pre_sig_bk, 100601, 0, msg, sizeof(msg), &out_slot, &sig) == POH_ERR_CRYPTO);
    g_inject_sign_failure = 0;
    assert(poh_wallet_sign_tx(&pre_sig_bk, 100601, 0, msg, sizeof(msg), &out_slot, &sig) == POH_ERR_STALE_OR_SAME_SLOT);
    assert(poh_wallet_sign_tx(&pre_sig_bk, 100602, 0, msg, sizeof(msg), &out_slot, &sig) == POH_OK);

    /* 7. Same-slot concurrent / fee-bump retry -> REFUSED */
    assert(poh_wallet_sign_tx(&pre_sig_bk, 100602, 1, msg, sizeof(msg), &out_slot, &sig) == POH_ERR_FEE_BUMP_SAME_SLOT);

    printf("[PASS] Wallet state-machine unit test (8/8 checks; stubbed WOTS+C crypto)\n");
    return 0;
}
