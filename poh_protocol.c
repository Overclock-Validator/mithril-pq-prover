#include "poh_protocol.h"
#include <string.h>
#include <openssl/evp.h>
#include <openssl/err.h>

static void encode_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void encode_u64_le(uint8_t *p, uint64_t v) {
    encode_u32_le(p, (uint32_t)(v & 0xFFFFFFFFu));
    encode_u32_le(p + 4, (uint32_t)(v >> 32));
}

static void serialize_device_cert_body(
    uint32_t device_id,
    uint64_t start_slot,
    uint32_t tree_height,
    const poh_wots_pk_t *session_pk,
    uint64_t cert_seq,
    uint8_t out[72]
) {
    memcpy(out, "SOL-PQ-REGCERT1", 16);
    encode_u32_le(out + 16, device_id);
    encode_u64_le(out + 20, start_slot);
    encode_u32_le(out + 28, tree_height);
    memcpy(out + 32, session_pk->seed, WOTS_N);
    memcpy(out + 48, session_pk->root, WOTS_N);
    encode_u64_le(out + 64, cert_seq);
}

static void serialize_revoke_cert_body(
    uint32_t device_id,
    uint64_t revoke_seq,
    uint8_t out[28]
) {
    memcpy(out, "SOL-PQ-REVOKE01", 16);
    encode_u32_le(out + 16, device_id);
    encode_u64_le(out + 20, revoke_seq);
}

/* =========================================================================
 * Tier-1 Cold Root (OpenSSL 3.5.5 FIPS 205 SLH-DSA-SHA2-128s)
 * ========================================================================= */
int poh_root_keygen(poh_root_key_t *root) {
    memset(root, 0, sizeof(*root));
    EVP_PKEY_CTX *pctx = EVP_PKEY_CTX_new_from_name(NULL, "SLH-DSA-SHA2-128s", NULL);
    if (!pctx) return POH_ERR_CRYPTO;
    if (EVP_PKEY_keygen_init(pctx) <= 0 || EVP_PKEY_keygen(pctx, &root->pkey) <= 0) {
        EVP_PKEY_CTX_free(pctx);
        return POH_ERR_CRYPTO;
    }
    EVP_PKEY_CTX_free(pctx);

    root->raw_pk_len = sizeof(root->raw_pk);
    if (EVP_PKEY_get_raw_public_key(root->pkey, root->raw_pk, &root->raw_pk_len) <= 0) {
        /* Some builds expose raw key via octet string param "pub" */
        root->raw_pk_len = 32;
        EVP_PKEY_get_octet_string_param(root->pkey, "pub", root->raw_pk, sizeof(root->raw_pk), &root->raw_pk_len);
    }
    return POH_OK;
}

void poh_root_free(poh_root_key_t *root) {
    if (root && root->pkey) {
        EVP_PKEY_free(root->pkey);
        root->pkey = NULL;
    }
}

static int slh_sign_msg(EVP_PKEY *pkey, const uint8_t *msg, size_t msg_len,
                        uint8_t *sig, size_t *sig_len) {
    EVP_MD_CTX *mctx = EVP_MD_CTX_new();
    if (!mctx) return POH_ERR_CRYPTO;
    int ok = 0;
    if (EVP_DigestSignInit_ex(mctx, NULL, NULL, NULL, NULL, pkey, NULL) == 1) {
        size_t req = 0;
        if (EVP_DigestSign(mctx, NULL, &req, msg, msg_len) == 1 && req <= *sig_len) {
            if (EVP_DigestSign(mctx, sig, &req, msg, msg_len) == 1) {
                *sig_len = req;
                ok = 1;
            }
        }
    }
    EVP_MD_CTX_free(mctx);
    return ok ? POH_OK : POH_ERR_CRYPTO;
}

static int slh_verify_msg(EVP_PKEY *pkey, const uint8_t *msg, size_t msg_len,
                          const uint8_t *sig, size_t sig_len) {
    EVP_MD_CTX *mctx = EVP_MD_CTX_new();
    if (!mctx) return 0;
    int ok = 0;
    if (EVP_DigestVerifyInit_ex(mctx, NULL, NULL, NULL, NULL, pkey, NULL) == 1) {
        ok = (EVP_DigestVerify(mctx, sig, sig_len, msg, msg_len) == 1);
    }
    EVP_MD_CTX_free(mctx);
    return ok;
}

int poh_root_sign_device_cert(
    const poh_root_key_t *root,
    uint32_t device_id,
    uint64_t start_slot,
    const poh_wots_pk_t *session_pk,
    uint64_t cert_seq,
    poh_device_cert_t *out_cert
) {
    memset(out_cert, 0, sizeof(*out_cert));
    out_cert->device_id = device_id;
    out_cert->start_slot = start_slot;
    out_cert->tree_height = WOTS_TREE_H;
    out_cert->session_pk = *session_pk;
    out_cert->cert_seq = cert_seq;

    uint8_t body[72];
    serialize_device_cert_body(device_id, start_slot, WOTS_TREE_H, session_pk, cert_seq, body);
    out_cert->slh_sig_len = sizeof(out_cert->slh_sig);
    return slh_sign_msg(root->pkey, body, sizeof(body), out_cert->slh_sig, &out_cert->slh_sig_len);
}

int poh_root_sign_revoke_cert(
    const poh_root_key_t *root,
    uint32_t device_id,
    uint64_t revoke_seq,
    poh_revoke_cert_t *out_cert
) {
    memset(out_cert, 0, sizeof(*out_cert));
    out_cert->device_id = device_id;
    out_cert->revoke_seq = revoke_seq;

    uint8_t body[28];
    serialize_revoke_cert_body(device_id, revoke_seq, body);
    out_cert->slh_sig_len = sizeof(out_cert->slh_sig);
    return slh_sign_msg(root->pkey, body, sizeof(body), out_cert->slh_sig, &out_cert->slh_sig_len);
}

/* =========================================================================
 * On-Chain Validator Account Verifier
 * ========================================================================= */
int poh_account_init(poh_onchain_account_t *acct, const poh_root_key_t *root) {
    memset(acct, 0, sizeof(*acct));
    if (!EVP_PKEY_up_ref(root->pkey)) return POH_ERR_CRYPTO;
    acct->root_pubkey = root->pkey;
    return POH_OK;
}

void poh_account_free(poh_onchain_account_t *acct) {
    if (acct && acct->root_pubkey) {
        EVP_PKEY_free(acct->root_pubkey);
        acct->root_pubkey = NULL;
    }
}

poh_status_t poh_account_register_device(poh_onchain_account_t *acct, const poh_device_cert_t *cert) {
    if (cert->cert_seq <= acct->last_cert_seq) return POH_ERR_BAD_SLH_SIG;
    if (cert->tree_height != WOTS_TREE_H) return POH_ERR_BAD_SLH_SIG;

    uint8_t body[72];
    serialize_device_cert_body(cert->device_id, cert->start_slot, cert->tree_height,
                               &cert->session_pk, cert->cert_seq, body);
    if (!slh_verify_msg(acct->root_pubkey, body, sizeof(body), cert->slh_sig, cert->slh_sig_len)) {
        return POH_ERR_BAD_SLH_SIG;
    }

    /* Update existing device slot or append new device */
    poh_onchain_device_t *slot = NULL;
    for (int i = 0; i < acct->device_count; i++) {
        if (acct->devices[i].device_id == cert->device_id) {
            slot = &acct->devices[i];
            break;
        }
    }
    if (!slot) {
        if (acct->device_count >= MAX_DEVICES_PER_ACCOUNT) return POH_ERR_CRYPTO;
        slot = &acct->devices[acct->device_count++];
    }

    slot->active = 1;
    slot->revoked = 0;
    slot->device_id = cert->device_id;
    slot->start_slot = cert->start_slot;
    slot->last_used_slot = 0;
    slot->has_used_any = 0;
    slot->session_pk = cert->session_pk;
    acct->last_cert_seq = cert->cert_seq;
    return POH_OK;
}

poh_status_t poh_account_revoke_device(poh_onchain_account_t *acct, const poh_revoke_cert_t *cert) {
    if (cert->revoke_seq <= acct->last_cert_seq) return POH_ERR_BAD_SLH_SIG;

    uint8_t body[28];
    serialize_revoke_cert_body(cert->device_id, cert->revoke_seq, body);
    if (!slh_verify_msg(acct->root_pubkey, body, sizeof(body), cert->slh_sig, cert->slh_sig_len)) {
        return POH_ERR_BAD_SLH_SIG;
    }

    for (int i = 0; i < acct->device_count; i++) {
        if (acct->devices[i].device_id == cert->device_id) {
            acct->devices[i].revoked = 1;
            acct->devices[i].active = 0;
            acct->last_cert_seq = cert->revoke_seq;
            return POH_OK;
        }
    }
    return POH_ERR_DEVICE_NOT_FOUND;
}

poh_status_t poh_account_verify_tx(
    poh_onchain_account_t *acct,
    uint32_t device_id,
    uint64_t current_poh_slot,
    uint64_t tx_slot,
    const uint8_t *tx_msg,
    size_t tx_msg_len,
    const poh_wots_sig_t *sig
) {
    poh_onchain_device_t *dev = NULL;
    for (int i = 0; i < acct->device_count; i++) {
        if (acct->devices[i].device_id == device_id) {
            dev = &acct->devices[i];
            break;
        }
    }
    if (!dev) return POH_ERR_DEVICE_NOT_FOUND;
    if (dev->revoked || !dev->active) return POH_ERR_DEVICE_REVOKED;

    /* Solana recent-blockhash window (150 slots ~= 60s) */
    if (tx_slot + POH_ROLLBACK_MIN_SLOTS < current_poh_slot) return POH_ERR_SLOT_TOO_OLD;
    if (tx_slot > current_poh_slot + 4) return POH_ERR_OUT_OF_TREE_WINDOW;

    /* Session window & exact PoH leaf binding: leaf_idx MUST == tx_slot - start_slot */
    if (tx_slot < dev->start_slot) return POH_ERR_OUT_OF_TREE_WINDOW;
    uint64_t expected_leaf = tx_slot - dev->start_slot;
    if (expected_leaf >= WOTS_NUM_LEAVES || sig->leaf_idx != (uint32_t)expected_leaf) {
        return POH_ERR_OUT_OF_TREE_WINDOW;
    }

    /* Strictly monotonic per-device slot replay protection on-chain */
    if (dev->has_used_any && tx_slot <= dev->last_used_slot) {
        return POH_ERR_SLOT_REPLAY;
    }

    /* Verify BLAKE3 WOTS+C signature */
    if (!poh_wots_verify_one(&dev->session_pk, tx_msg, tx_msg_len, sig)) {
        return POH_ERR_BAD_WOTS_SIG;
    }

    dev->last_used_slot = tx_slot;
    dev->has_used_any = 1;
    return POH_OK;
}

/* =========================================================================
 * Tier-2 Hardened PoH Wallet State Machine (All 5 Attack Mitigations)
 * ========================================================================= */
int poh_wallet_init(
    poh_wallet_t *w,
    uint32_t device_id,
    uint64_t start_slot,
    const uint8_t sk_seed[32],
    const uint8_t pk_seed[WOTS_N],
    int num_threads
) {
    memset(w, 0, sizeof(*w));
    w->device_id = device_id;
    w->start_slot = start_slot;
    w->recovery_cleared = 1;
    return poh_wots_keygen(&w->session_sk, sk_seed, pk_seed, num_threads);
}

void poh_wallet_free(poh_wallet_t *w) {
    if (w) poh_wots_sk_free(&w->session_sk);
}

void poh_wallet_mark_restored(poh_wallet_t *w, uint64_t now_wall_ms) {
    w->restored_from_backup = 1;
    w->restore_wall_ms = now_wall_ms;
    w->recovery_cleared = 0;
}

poh_status_t poh_wallet_complete_recovery(
    poh_wallet_t *w,
    uint64_t now_wall_ms,
    int has_certified_durable_upper_bound,
    uint64_t certified_upper_bound_slot
) {
    (void)now_wall_ms;
    if (!w->restored_from_backup) return POH_OK;

    /* Policy (anti-reuse under arbitrary stale-backup rollback):
     *   - A fixed wall-clock wait + slot bump is NOT cryptographically safe: the original
     *     device may have signed arbitrarily far ahead after the backup was taken, and a
     *     backup taken before the first signature (has_signed == 0) has no local watermark.
     *   - Resuming the SAME session key is ONLY permitted if the caller provides a certified
     *     durable upper bound (e.g., pre-committed lease/reservation or hardware monotonic
     *     counter) guaranteed >= every leaf ever signed by this session key.
     *   - Otherwise, keep the wallet locked and require rotating to a fresh session key
     *     via poh_wallet_rotate_session()! */
    if (!has_certified_durable_upper_bound) {
        return POH_ERR_SESSION_ROTATION_REQUIRED;
    }

    uint64_t floor_slot = certified_upper_bound_slot;
    if (floor_slot < w->start_slot) floor_slot = w->start_slot;
    if (!w->has_signed || floor_slot > w->last_signed_slot) {
        w->last_signed_slot = floor_slot;
        w->has_signed = 1;
    }
    w->restored_from_backup = 0;
    w->recovery_cleared = 1;
    return POH_OK;
}

int poh_wallet_rotate_session(
    poh_wallet_t *w,
    uint32_t new_device_id,
    uint64_t new_start_slot,
    const uint8_t new_sk_seed[32],
    const uint8_t new_pk_seed[WOTS_N],
    int num_threads
) {
    if (!w) return -1;
    poh_wallet_free(w);
    return poh_wallet_init(w, new_device_id, new_start_slot, new_sk_seed, new_pk_seed, num_threads);
}

poh_status_t poh_wallet_reserve_durable_ceiling(poh_wallet_t *w, uint64_t new_ceiling_slot) {
    if (!w) return POH_ERR_CRYPTO;
    if (new_ceiling_slot < w->start_slot) return POH_ERR_OUT_OF_TREE_WINDOW;
    if (w->has_durable_reservation && new_ceiling_slot < w->durable_reserved_ceiling_slot) {
        return POH_ERR_STALE_OR_SAME_SLOT;
    }
    w->durable_reserved_ceiling_slot = new_ceiling_slot;
    w->has_durable_reservation = 1;
    return POH_OK;
}

poh_status_t poh_wallet_recover_auto(
    poh_wallet_t *w,
    uint64_t now_wall_ms,
    int has_certified_durable_reservation,
    uint64_t certified_durable_ceiling_slot,
    uint32_t new_device_id,
    uint64_t new_start_slot,
    const uint8_t new_sk_seed[32],
    const uint8_t new_pk_seed[WOTS_N],
    int num_threads,
    int *out_rotated_session
) {
    if (out_rotated_session) *out_rotated_session = 0;
    if (!w) return POH_ERR_CRYPTO;
    if (!w->restored_from_backup) return POH_OK;

    if (has_certified_durable_reservation) {
        poh_status_t st = poh_wallet_complete_recovery(w, now_wall_ms, 1, certified_durable_ceiling_slot);
        if (st == POH_OK) {
            w->durable_reserved_ceiling_slot = w->last_signed_slot;
            w->has_durable_reservation = 1;
        }
        return st;
    }

    /* No trustworthy non-rollbackable durable bound -> automatically rotate to a fresh session! */
    if (new_device_id == w->device_id) {
        return POH_ERR_SESSION_ROTATION_REQUIRED; /* must use a fresh session/device namespace */
    }
    if (poh_wallet_rotate_session(w, new_device_id, new_start_slot, new_sk_seed, new_pk_seed, num_threads) != 0) {
        return POH_ERR_CRYPTO;
    }
    if (out_rotated_session) *out_rotated_session = 1;
    return POH_OK;
}

poh_status_t poh_wallet_sign_tx(
    poh_wallet_t *w,
    uint64_t rpc_slot,
    int is_fee_bump_retry,
    const uint8_t *tx_msg,
    size_t tx_msg_len,
    uint64_t *out_tx_slot,
    poh_wots_sig_t *out_sig
) {
    /* Defense 3 & 4: Block signing after backup restore until recovery guard clears */
    if (w->restored_from_backup && !w->recovery_cleared) {
        return POH_ERR_BACKUP_ROLLBACK_LOCKED;
    }

    uint64_t target_slot = rpc_slot;

    /* Defense 1: Malicious RPC returning same or older slot -> HARD REFUSE */
    if (w->has_signed && target_slot <= w->last_signed_slot) {
        /* Defense 2: If caller explicitly requested a fee-bump retry on the same slot,
         * refuse same-slot reuse and tell caller to wait 1 slot (<= 400ms)! */
        if (is_fee_bump_retry && target_slot == w->last_signed_slot) {
            return POH_ERR_FEE_BUMP_SAME_SLOT;
        }
        return POH_ERR_STALE_OR_SAME_SLOT;
    }

    /* Defense 5: Durable reservation ceiling check BEFORE releasing any signature! */
    if (w->has_durable_reservation && target_slot > w->durable_reserved_ceiling_slot) {
        return POH_ERR_RESERVATION_EXCEEDED;
    }

    /* Check tree bounds [start_slot, start_slot + 2^H) */
    if (target_slot < w->start_slot || target_slot - w->start_slot >= WOTS_NUM_LEAVES) {
        return POH_ERR_OUT_OF_TREE_WINDOW;
    }

    /* Commit monotonic high-water mark BEFORE releasing signature (crash-consistency:
     * even if signing fails mid-way or crashes before returning, this leaf is burned!) */
    w->last_signed_slot = target_slot;
    w->has_signed = 1;

    uint32_t leaf_idx = (uint32_t)(target_slot - w->start_slot);
    if (poh_wots_sign(&w->session_sk, leaf_idx, tx_msg, tx_msg_len, out_sig, NULL) != 0) {
        return POH_ERR_CRYPTO;
    }

    if (out_tx_slot) *out_tx_slot = target_slot;
    return POH_OK;
}
