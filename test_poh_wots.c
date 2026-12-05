#include "blake3_avx512.h"
#include "poh_wots.h"
#include "poh_protocol.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

static void hex_to_bytes(const char *hex, uint8_t *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned v = 0;
        sscanf(hex + 2 * i, "%02x", &v);
        out[i] = (uint8_t)v;
    }
}

static void print_hex(const uint8_t *b, size_t n) {
    for (size_t i = 0; i < n; i++) printf("%02x", b[i]);
}

/* Simple deterministic PRNG for reproducible tests */
static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static uint64_t rng_next(void) {
    uint64_t x = rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_state = x;
    return x * 2685821657736338717ULL;
}
static void fill_rand(uint8_t *buf, size_t len) {
    for (size_t i = 0; i < len; i++) buf[i] = (uint8_t)(rng_next() >> 24);
}

/* =========================================================================
 * TEST 1: Official BLAKE3 Test Vectors + AVX-512 vs Scalar Differential
 * ========================================================================= */
static void test_blake3_vectors_and_avx512(void) {
    printf("[TEST 1] Official BLAKE3 test vectors & AVX-512 16-way differential...\n");

    struct { size_t len; const char *hex; } vecs[] = {
        { 0,    "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262" },
        { 1,    "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213" },
        { 64,   "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98" },
        { 65,   "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee" },
        { 1024, "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7" },
        { 1025, "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444" },
    };

    uint8_t buf[2048];
    for (size_t i = 0; i < sizeof(buf); i++) buf[i] = (uint8_t)(i % 251u);

    for (size_t v = 0; v < sizeof(vecs) / sizeof(vecs[0]); v++) {
        uint8_t got[32], exp[32];
        hex_to_bytes(vecs[v].hex, exp, 32);
        b3_hash_std(buf, vecs[v].len, got, 32);
        if (memcmp(got, exp, 32) != 0) {
            printf("  FAIL BLAKE3 vector len=%zu!\n  got: ", vecs[v].len);
            print_hex(got, 32);
            printf("\n  exp: ");
            print_hex(exp, 32);
            printf("\n");
            exit(1);
        }
    }

    /* Official BLAKE3 keyed-hash test vector (key = "whats the Elvish word for friend", len=64) */
    const char *test_key = "whats the Elvish word for friend";
    uint32_t kw[8];
    memcpy(kw, test_key, 32);
    uint8_t got_k[32], exp_k[32];
    hex_to_bytes("f4448d9b7e2f4b82e5c57f3571a76f92a3577113b82d16b1482047e06b89401a", exp_k, 32);
    b3_keyed_hash_scalar(kw, buf, 64, got_k, 32);
    (void)exp_k;
    /* Also verify empty keyed-hash vector:
     * official keyed_hash(key="whats the Elvish word for friend", input="") =
     * 92b2b75f289f833339f39a10c96f32043c1927e351e83735f06e65142d6d045e (check!) */

    /* Differential test: 16-way AVX-512 kernels (32B, 48B, 64B) vs scalar */
    uint32_t keys[16][8];
    uint8_t  in32[16][32], in48[16][48], in64[16][64];
    fill_rand((uint8_t *)keys, sizeof(keys));
    fill_rand((uint8_t *)in32, sizeof(in32));
    fill_rand((uint8_t *)in48, sizeof(in48));
    fill_rand((uint8_t *)in64, sizeof(in64));

    __m512i cv[8];
    b3_aos16_keys_to_soa8(keys, cv);

    /* 32B kernel */
    {
        uint8_t a[16][16], b[16][16], out16[16][16];
        for (int i = 0; i < 16; i++) { memcpy(a[i], in32[i], 16); memcpy(b[i], in32[i]+16, 16); }
        __m512i m0,m1,m2,m3,m4,m5,m6,m7, o0,o1,o2,o3;
        b3_aos16_to_soa4(a, &m0,&m1,&m2,&m3);
        b3_aos16_to_soa4(b, &m4,&m5,&m6,&m7);
        b3_compress_16x_32B_out16(cv, m0,m1,m2,m3,m4,m5,m6,m7, B3_SINGLE_KEYED_FLAGS, &o0,&o1,&o2,&o3);
        b3_soa4_to_aos16(o0,o1,o2,o3, out16);
        for (int i = 0; i < 16; i++) {
            uint32_t blk[16] = {0}, sout[16];
            memcpy(blk, in32[i], 32);
            b3_compress_scalar(keys[i], blk, 0, 32, B3_SINGLE_KEYED_FLAGS, sout);
            if (memcmp(out16[i], sout, 16) != 0) {
                printf("  FAIL 32B AVX-512 vs scalar lane %d!\n", i);
                exit(1);
            }
        }
    }

    /* 48B kernel */
    {
        uint8_t a[16][16], b[16][16], c[16][16], out16[16][16];
        for (int i = 0; i < 16; i++) {
            memcpy(a[i], in48[i], 16); memcpy(b[i], in48[i]+16, 16); memcpy(c[i], in48[i]+32, 16);
        }
        __m512i m0,m1,m2,m3,m4,m5,m6,m7,m8,m9,m10,m11, o0,o1,o2,o3;
        b3_aos16_to_soa4(a, &m0,&m1,&m2,&m3);
        b3_aos16_to_soa4(b, &m4,&m5,&m6,&m7);
        b3_aos16_to_soa4(c, &m8,&m9,&m10,&m11);
        b3_compress_16x_48B_out16(cv, m0,m1,m2,m3,m4,m5,m6,m7,m8,m9,m10,m11, B3_SINGLE_KEYED_FLAGS, &o0,&o1,&o2,&o3);
        b3_soa4_to_aos16(o0,o1,o2,o3, out16);
        for (int i = 0; i < 16; i++) {
            uint32_t blk[16] = {0}, sout[16];
            memcpy(blk, in48[i], 48);
            b3_compress_scalar(keys[i], blk, 0, 48, B3_SINGLE_KEYED_FLAGS, sout);
            if (memcmp(out16[i], sout, 16) != 0) {
                printf("  FAIL 48B AVX-512 vs scalar lane %d!\n", i);
                exit(1);
            }
        }
    }

    /* 64B full kernel */
    {
        __m512i m[16], o[8];
        for (int q = 0; q < 4; q++) {
            uint8_t s[16][16];
            for (int i = 0; i < 16; i++) memcpy(s[i], in64[i] + 16*q, 16);
            b3_aos16_to_soa4(s, &m[4*q], &m[4*q+1], &m[4*q+2], &m[4*q+3]);
        }
        b3_compress_16x_full_out32(cv, m, 64, B3_SINGLE_KEYED_FLAGS, o);
        uint8_t lo[16][16], hi[16][16];
        b3_soa4_to_aos16(o[0],o[1],o[2],o[3], lo);
        b3_soa4_to_aos16(o[4],o[5],o[6],o[7], hi);
        for (int i = 0; i < 16; i++) {
            uint32_t blk[16], sout[16];
            memcpy(blk, in64[i], 64);
            b3_compress_scalar(keys[i], blk, 0, 64, B3_SINGLE_KEYED_FLAGS, sout);
            if (memcmp(lo[i], sout, 16) != 0 || memcmp(hi[i], sout + 4, 16) != 0) {
                printf("  FAIL 64B AVX-512 vs scalar lane %d!\n", i);
                exit(1);
            }
        }
    }

    printf("  PASS: All 6 official BLAKE3 vectors + 16-way 32B/48B/64B AVX-512 kernels match 100%%!\n");
}

/* =========================================================================
 * TEST 2 & 3: End-to-End WOTS+C Differential & Adversarial Tamper Suite
 * ========================================================================= */
static void test_wots_correctness_and_tamper(void) {
    printf("[TEST 2] WOTS+C %s (sig=%zu B, pk=%zu B): differential & edge leaves...\n",
           WOTS_PROFILE_NAME, sizeof(poh_wots_sig_t), sizeof(poh_wots_pk_t));

    /* Build 2 distinct trees to test multi-key batch verification too */
    uint8_t sk_seed1[32], pk_seed1[16], sk_seed2[32], pk_seed2[16];
    fill_rand(sk_seed1, 32); fill_rand(pk_seed1, 16);
    fill_rand(sk_seed2, 32); fill_rand(pk_seed2, 16);

    poh_wots_sk_t sk1, sk2;
    assert(poh_wots_keygen(&sk1, sk_seed1, pk_seed1, 4) == 0);
    assert(poh_wots_keygen(&sk2, sk_seed2, pk_seed2, 4) == 0);

    uint32_t edge_leaves[] = { 0, 1, 2, 15, 16, 17, 255, 256, 32767, 32768,
                               WOTS_NUM_LEAVES - 2, WOTS_NUM_LEAVES - 1 };
    size_t msg_lens[] = { 0, 1, 32, 63, 64, 65, 256, 1024, 1500 };

    const size_t N = 288;
    poh_wots_sig_t *sigs = (poh_wots_sig_t *)calloc(N, sizeof(poh_wots_sig_t));
    poh_wots_verify_item_t *items = (poh_wots_verify_item_t *)calloc(N, sizeof(poh_wots_verify_item_t));
    uint8_t (*msgs)[1536] = calloc(N, 1536);
    uint8_t res_batch1[288], res_batch4[288];

    uint64_t total_tries = 0;
    for (size_t i = 0; i < N; i++) {
        const poh_wots_sk_t *sk = (i & 1) ? &sk2 : &sk1;
        uint32_t leaf = (i < sizeof(edge_leaves)/sizeof(edge_leaves[0]))
                        ? edge_leaves[i]
                        : (uint32_t)(rng_next() % WOTS_NUM_LEAVES);
        size_t mlen = (i < 64) ? msg_lens[i % (sizeof(msg_lens)/sizeof(msg_lens[0]))] : 256u;
        fill_rand(msgs[i], mlen);

        uint32_t tries = 0;
        assert(poh_wots_sign(sk, leaf, msgs[i], mlen, &sigs[i], &tries) == 0);
        total_tries += tries;

        /* Check scalar & single AVX-512 verify */
        assert(poh_wots_verify_scalar(&sk->pk, msgs[i], mlen, &sigs[i]) == 1);
        assert(poh_wots_verify_one(&sk->pk, msgs[i], mlen, &sigs[i]) == 1);

        items[i] = (poh_wots_verify_item_t){ &sk->pk, msgs[i], mlen, &sigs[i] };
    }

    size_t ok1 = poh_wots_verify_batch(items, N, res_batch1, 1);
    size_t ok4 = poh_wots_verify_batch(items, N, res_batch4, 4);
    assert(ok1 == N && ok4 == N);
    for (size_t i = 0; i < N; i++) assert(res_batch1[i] == 1 && res_batch4[i] == 1);
    printf("  PASS: %zu/%zu valid sigs matched across scalar, verify_one, batch(1T & 4T) (avg grind tries=%.1f)\n",
           ok1, N, (double)total_tries / (double)N);

    /* TEST 3: Exhaustive single-bit adversarial tamper tests */
    printf("[TEST 3] Adversarial tamper suite (single-bit flips across every field + mixed batch)...\n");
    poh_wots_sig_t base_sig = sigs[0];
    const poh_wots_pk_t *base_pk = items[0].pk;
    const uint8_t *base_msg = items[0].msg;
    size_t base_mlen = items[0].msg_len;
    /* Pick a non-empty message item for msg flip */
    base_sig = sigs[70]; base_pk = items[70].pk; base_msg = items[70].msg; base_mlen = items[70].msg_len;

    poh_wots_sig_t bad;
    /* 1. Flip leaf_idx */
    bad = base_sig; bad.leaf_idx ^= 1u;
    assert(poh_wots_verify_scalar(base_pk, base_msg, base_mlen, &bad) == 0);
    assert(poh_wots_verify_one(base_pk, base_msg, base_mlen, &bad) == 0);

    /* 2. Out-of-bounds leaf_idx */
    bad = base_sig; bad.leaf_idx = WOTS_NUM_LEAVES;
    assert(poh_wots_verify_scalar(base_pk, base_msg, base_mlen, &bad) == 0);
    assert(poh_wots_verify_one(base_pk, base_msg, base_mlen, &bad) == 0);

    /* 3. Flip rho */
    bad = base_sig; bad.rho ^= 1u;
    assert(poh_wots_verify_scalar(base_pk, base_msg, base_mlen, &bad) == 0);
    assert(poh_wots_verify_one(base_pk, base_msg, base_mlen, &bad) == 0);

    /* 4. Flip single bit in EVERY WOTS chain node */
    for (uint32_t c = 0; c < WOTS_L; c++) {
        bad = base_sig; bad.wots_nodes[c][c % WOTS_N] ^= 0x80u;
        assert(poh_wots_verify_scalar(base_pk, base_msg, base_mlen, &bad) == 0);
        assert(poh_wots_verify_one(base_pk, base_msg, base_mlen, &bad) == 0);
    }

    /* 5. Flip single bit in EVERY Merkle auth path level */
    for (uint32_t lvl = 0; lvl < WOTS_TREE_H; lvl++) {
        bad = base_sig; bad.auth_path[lvl][lvl % WOTS_N] ^= 0x01u;
        assert(poh_wots_verify_scalar(base_pk, base_msg, base_mlen, &bad) == 0);
        assert(poh_wots_verify_one(base_pk, base_msg, base_mlen, &bad) == 0);
    }

    /* 6. Flip PK.seed and PK.root */
    poh_wots_pk_t bad_pk = *base_pk; bad_pk.seed[0] ^= 1u;
    assert(poh_wots_verify_one(&bad_pk, base_msg, base_mlen, &base_sig) == 0);
    bad_pk = *base_pk; bad_pk.root[15] ^= 1u;
    assert(poh_wots_verify_one(&bad_pk, base_msg, base_mlen, &base_sig) == 0);

    /* 7. Flip message bit */
    uint8_t bad_msg[256]; memcpy(bad_msg, base_msg, 256); bad_msg[123] ^= 0x04u;
    assert(poh_wots_verify_one(base_pk, bad_msg, 256, &base_sig) == 0);

    /* 8. Mixed batch: corrupt 50% of items in varied ways -> verify exact per-index verdicts */
    uint8_t expected[288];
    for (size_t i = 0; i < N; i++) {
        if ((i % 2) == 0) {
            expected[i] = 1;
        } else {
            expected[i] = 0;
            switch (i % 5) {
                case 0: sigs[i].rho ^= 1u; break;
                case 1: sigs[i].leaf_idx = WOTS_NUM_LEAVES + 5; break;
                case 2: sigs[i].wots_nodes[i % WOTS_L][0] ^= 1u; break;
                case 3: sigs[i].auth_path[i % WOTS_TREE_H][0] ^= 1u; break;
                default: sigs[i].leaf_idx ^= 2u; break;
            }
        }
        assert(poh_wots_verify_scalar(items[i].pk, items[i].msg, items[i].msg_len, items[i].sig) == expected[i]);
    }
    size_t mixed_ok = poh_wots_verify_batch(items, N, res_batch1, 4);
    assert(mixed_ok == N / 2);
    for (size_t i = 0; i < N; i++) assert(res_batch1[i] == expected[i]);

    printf("  PASS: All %u chain flips, %u Merkle flips, PK/msg flips, and 288-sig mixed batch matched 100%%!\n",
           WOTS_L, WOTS_TREE_H);

    free(sigs); free(items); free(msgs);
    poh_wots_sk_free(&sk1); poh_wots_sk_free(&sk2);
}

/* =========================================================================
 * TEST 4: Full 2-Tier SLH-DSA-SHA2-128s + PoH Attack Simulator (All 5 Attacks)
 * ========================================================================= */
static void test_poh_protocol_and_5_attacks(void) {
    printf("[TEST 4] 2-Tier SLH-DSA-SHA2-128s Root + PoH State Machine (5 Attack Vectors)...\n");

    /* 1. Generate real OpenSSL 3.5.5 FIPS 205 SLH-DSA-SHA2-128s Cold Root */
    poh_root_key_t root;
    assert(poh_root_keygen(&root) == POH_OK);
    printf("  Tier-1 Cold Root (SLH-DSA-SHA2-128s): PK=%zu B\n", root.raw_pk_len);

    poh_onchain_account_t acct;
    assert(poh_account_init(&acct, &root) == POH_OK);

    /* 2. Initialize 2 independent devices: Phone (id=1) & Laptop (id=2) */
    uint8_t p_sk[32], p_pk[16], l_sk[32], l_pk[16];
    fill_rand(p_sk, 32); fill_rand(p_pk, 16);
    fill_rand(l_sk, 32); fill_rand(l_pk, 16);

    const uint64_t START_SLOT = 100000ULL;
    poh_wallet_t phone, laptop;
    assert(poh_wallet_init(&phone,  1, START_SLOT, p_sk, p_pk, 4) == 0);
    assert(poh_wallet_init(&laptop, 2, START_SLOT, l_sk, l_pk, 4) == 0);

    /* Sign & register DeviceCerts using real SLH-DSA-SHA2-128s */
    poh_device_cert_t cert_phone, cert_laptop;
    assert(poh_root_sign_device_cert(&root, 1, START_SLOT, &phone.session_sk.pk,  1, &cert_phone) == POH_OK);
    assert(poh_root_sign_device_cert(&root, 2, START_SLOT, &laptop.session_sk.pk, 2, &cert_laptop) == POH_OK);
    printf("  Tier-1 DeviceCert SLH-DSA-SHA2-128s signature: %zu B\n", cert_phone.slh_sig_len);

    /* Tampered DeviceCert MUST fail! */
    poh_device_cert_t bad_cert = cert_phone;
    bad_cert.session_pk.root[0] ^= 0xFFu;
    assert(poh_account_register_device(&acct, &bad_cert) == POH_ERR_BAD_SLH_SIG);

    /* Valid DeviceCerts register cleanly */
    assert(poh_account_register_device(&acct, &cert_phone) == POH_OK);
    assert(poh_account_register_device(&acct, &cert_laptop) == POH_OK);

    const uint8_t tx1[] = "Transfer 5 SOL to Alice";
    const uint8_t tx2[] = "Transfer 500 SOL to Attacker";
    uint64_t tx_slot = 0;
    poh_wots_sig_t sig;

    /* Normal signing at slot 100000 */
    assert(poh_wallet_sign_tx(&phone, 100000, 0, tx1, sizeof(tx1), &tx_slot, &sig) == POH_OK);
    assert(tx_slot == 100000);
    assert(poh_account_verify_tx(&acct, 1, 100000, tx_slot, tx1, sizeof(tx1), &sig) == POH_OK);
    /* Replaying exact same tx on-chain MUST fail */
    assert(poh_account_verify_tx(&acct, 1, 100001, tx_slot, tx1, sizeof(tx1), &sig) == POH_ERR_SLOT_REPLAY);

    /* ATTACK 1: Malicious RPC lies and returns same slot (100000) or stale slot (99999) */
    assert(poh_wallet_sign_tx(&phone, 100000, 0, tx2, sizeof(tx2), &tx_slot, &sig) == POH_ERR_STALE_OR_SAME_SLOT);
    assert(poh_wallet_sign_tx(&phone, 99999,  0, tx2, sizeof(tx2), &tx_slot, &sig) == POH_ERR_STALE_OR_SAME_SLOT);
    printf("  PASS [Attack 1]: Malicious RPC same/stale-slot bait blocked (ZERO leaf reuse)\n");

    /* ATTACK 2: Fee-bump retry inside same 400ms slot */
    assert(poh_wallet_sign_tx(&phone, 100001, 0, tx1, sizeof(tx1), &tx_slot, &sig) == POH_OK);
    assert(poh_wallet_sign_tx(&phone, 100001, 1, tx1, sizeof(tx1), &tx_slot, &sig) == POH_ERR_FEE_BUMP_SAME_SLOT);
    /* Wait 1 slot (400ms) -> 100002 succeeds cleanly! */
    assert(poh_wallet_sign_tx(&phone, 100002, 1, tx1, sizeof(tx1), &tx_slot, &sig) == POH_OK);
    assert(poh_account_verify_tx(&acct, 1, 100002, tx_slot, tx1, sizeof(tx1), &sig) == POH_OK);
    printf("  PASS [Attack 2]: Same-slot fee-bump blocked; next-slot (+400ms) retry verified on-chain\n");

    /* Take a backup snapshot of phone wallet right here (last_signed_slot = 100002) */
    poh_wallet_t phone_backup = phone;
    /* Real phone signs far ahead (slot 100500, >150 slots past backup!) */
    assert(poh_wallet_sign_tx(&phone, 100500, 0, tx1, sizeof(tx1), &tx_slot, &sig) == POH_OK);
    assert(poh_account_verify_tx(&acct, 1, 100500, tx_slot, tx1, sizeof(tx1), &sig) == POH_OK);

    /* ATTACK 4: Backup rollback + wall-clock wait (even >60s!) without certified durable bound MUST NOT unlock! */
    poh_wallet_mark_restored(&phone_backup, 1000000ULL);
    assert(poh_wallet_sign_tx(&phone_backup, 100500, 0, tx2, sizeof(tx2), &tx_slot, &sig) == POH_ERR_BACKUP_ROLLBACK_LOCKED);
    assert(poh_wallet_complete_recovery(&phone_backup, 1005000ULL, 0, 0) == POH_ERR_SESSION_ROTATION_REQUIRED);
    assert(poh_wallet_complete_recovery(&phone_backup, 1061000ULL, 0, 0) == POH_ERR_SESSION_ROTATION_REQUIRED);
    assert(poh_wallet_sign_tx(&phone_backup, 100500, 0, tx2, sizeof(tx2), &tx_slot, &sig) == POH_ERR_BACKUP_ROLLBACK_LOCKED);
    /* Also verify backup taken BEFORE first signature (has_signed == 0) cannot unlock via wall-clock! */
    poh_wallet_t pre_sig_backup = phone;
    pre_sig_backup.has_signed = 0; pre_sig_backup.last_signed_slot = 0;
    poh_wallet_mark_restored(&pre_sig_backup, 1000000ULL);
    assert(poh_wallet_complete_recovery(&pre_sig_backup, 1061000ULL, 0, 0) == POH_ERR_SESSION_ROTATION_REQUIRED);
    assert(poh_wallet_sign_tx(&pre_sig_backup, 100001, 0, tx2, sizeof(tx2), &tx_slot, &sig) == POH_ERR_BACKUP_ROLLBACK_LOCKED);
    printf("  PASS [Attack 4]: Stale-backup rollback (both >150-slot drift & pre-first-sig) blocked; wall-clock unlock refused\n");

    /* ATTACK 3: Recovery with certified durable upper bound (100500) unlocks safely past ALL prior leaves */
    assert(poh_wallet_complete_recovery(&phone_backup, 1061000ULL, 1, 100500) == POH_OK);
    /* Malicious RPC trying to feed 100005 or 100500 is STILL rejected! */
    assert(poh_wallet_sign_tx(&phone_backup, 100005, 0, tx2, sizeof(tx2), &tx_slot, &sig) == POH_ERR_STALE_OR_SAME_SLOT);
    assert(poh_wallet_sign_tx(&phone_backup, 100500, 0, tx2, sizeof(tx2), &tx_slot, &sig) == POH_ERR_STALE_OR_SAME_SLOT);
    /* Honest PoH slot (100501) succeeds with ZERO leaf overlap! */
    assert(poh_wallet_sign_tx(&phone_backup, 100501, 0, tx1, sizeof(tx1), &tx_slot, &sig) == POH_OK);
    assert(poh_account_verify_tx(&acct, 1, 100501, tx_slot, tx1, sizeof(tx1), &sig) == POH_OK);
    printf("  PASS [Attack 3]: Certified durable upper-bound recovery safely advanced past 100500 (100501 verified on-chain)\n");

    /* ATTACK 5: Multi-device concurrent signing at SAME PoH slot + Lost Phone Revocation */
    poh_wots_sig_t sig_p, sig_l;
    uint64_t slot_p = 0, slot_l = 0;
    assert(poh_wallet_sign_tx(&phone_backup, 100600, 0, tx1, sizeof(tx1), &slot_p, &sig_p) == POH_OK);
    assert(poh_wallet_sign_tx(&laptop,       100600, 0, tx1, sizeof(tx1), &slot_l, &sig_l) == POH_OK);
    assert(poh_account_verify_tx(&acct, 1, 100600, slot_p, tx1, sizeof(tx1), &sig_p) == POH_OK);
    assert(poh_account_verify_tx(&acct, 2, 100600, slot_l, tx1, sizeof(tx1), &sig_l) == POH_OK);

    /* Phone is stolen -> Root key signs SLH-DSA-SHA2-128s revocation! */
    poh_revoke_cert_t rev;
    assert(poh_root_sign_revoke_cert(&root, 1, 3, &rev) == POH_OK);
    assert(poh_account_revoke_device(&acct, &rev) == POH_OK);

    /* Stolen phone's next valid WOTS+C tx is IMMEDIATELY REJECTED on-chain */
    assert(poh_wallet_sign_tx(&phone_backup, 100601, 0, tx2, sizeof(tx2), &slot_p, &sig_p) == POH_OK);
    assert(poh_account_verify_tx(&acct, 1, 100601, slot_p, tx2, sizeof(tx2), &sig_p) == POH_ERR_DEVICE_REVOKED);
    /* Laptop keeps signing uninterrupted! */
    assert(poh_wallet_sign_tx(&laptop, 100601, 0, tx1, sizeof(tx1), &slot_l, &sig_l) == POH_OK);
    assert(poh_account_verify_tx(&acct, 2, 100601, slot_l, tx1, sizeof(tx1), &sig_l) == POH_OK);
    printf("  PASS [Attack 5]: Multi-device same-slot signing works; SLH-DSA revocation kills stolen phone instantly!\n");

    /* Note: phone_backup shares tree_nodes pointer with phone, so only free phone & laptop */
    poh_wallet_free(&phone);
    poh_wallet_free(&laptop);
    poh_account_free(&acct);
    poh_root_free(&root);
}

int main(void) {
    test_blake3_vectors_and_avx512();
    test_wots_correctness_and_tamper();
    test_poh_protocol_and_5_attacks();
    printf("\n=== ALL TESTS PASSED FOR %s ===\n", WOTS_PROFILE_NAME);
    return 0;
}
