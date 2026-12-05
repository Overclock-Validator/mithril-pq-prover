#ifndef POH_PROTOCOL_H
#define POH_PROTOCOL_H

#include "poh_wots.h"
#include <stdint.h>
#include <stddef.h>
#include <openssl/evp.h>

#define MAX_DEVICES_PER_ACCOUNT 8
#define SLH_DSA_128S_MAX_SIG    8192u
#define POH_ROLLBACK_MIN_SLOTS  150u /* 60 seconds @ 400 ms/slot */

typedef enum {
    POH_OK = 0,
    POH_ERR_STALE_OR_SAME_SLOT = -10,
    POH_ERR_OUT_OF_TREE_WINDOW = -11,
    POH_ERR_FEE_BUMP_SAME_SLOT = -12,
    POH_ERR_BACKUP_ROLLBACK_LOCKED = -13,
    POH_ERR_DEVICE_REVOKED = -14,
    POH_ERR_DEVICE_NOT_FOUND = -15,
    POH_ERR_BAD_SLH_SIG = -16,
    POH_ERR_BAD_WOTS_SIG = -17,
    POH_ERR_SLOT_REPLAY = -18,
    POH_ERR_SLOT_TOO_OLD = -19,
    POH_ERR_CRYPTO = -20,
    POH_ERR_SESSION_ROTATION_REQUIRED = -21,
    POH_ERR_RESERVATION_EXCEEDED = -22
} poh_status_t;

/* Tier-1 Cold Root Key (Real FIPS 205 SLH-DSA-SHA2-128s via OpenSSL 3.5+) */
typedef struct {
    EVP_PKEY *pkey;
    uint8_t   raw_pk[64];
    size_t    raw_pk_len;
} poh_root_key_t;

/* Signed certificate to register a Tier-2 device session tree */
typedef struct {
    uint32_t      device_id;
    uint64_t      start_slot;
    uint32_t      tree_height;
    poh_wots_pk_t session_pk;
    uint64_t      cert_seq;
    uint8_t       slh_sig[SLH_DSA_128S_MAX_SIG];
    size_t        slh_sig_len;
} poh_device_cert_t;

/* Signed certificate to revoke a lost/stolen Tier-2 device */
typedef struct {
    uint32_t device_id;
    uint64_t revoke_seq;
    uint8_t  slh_sig[SLH_DSA_128S_MAX_SIG];
    size_t   slh_sig_len;
} poh_revoke_cert_t;

/* On-chain device session entry */
typedef struct {
    int           active;
    int           revoked;
    uint32_t      device_id;
    uint64_t      start_slot;
    uint64_t      last_used_slot;
    int           has_used_any;
    poh_wots_pk_t session_pk;
} poh_onchain_device_t;

/* On-chain validator account state */
typedef struct {
    EVP_PKEY            *root_pubkey;
    uint64_t             last_cert_seq;
    poh_onchain_device_t devices[MAX_DEVICES_PER_ACCOUNT];
    int                  device_count;
} poh_onchain_account_t;

/* Hardened Tier-2 PoH-Indexed Hot Wallet State Machine */
typedef struct {
    uint32_t      device_id;
    uint64_t      start_slot;
    uint64_t      last_signed_slot;
    int           has_signed;
    int           has_durable_reservation;
    uint64_t      durable_reserved_ceiling_slot; /* non-rollbackable pre-committed lease ceiling */
    int           restored_from_backup;          /* set on cold start / OS restore */
    uint64_t      restore_wall_ms;               /* monotonic wall clock at restore */
    int           recovery_cleared;
    poh_wots_sk_t session_sk;
} poh_wallet_t;

/* Tier-1 Root Operations (OpenSSL 3.5.5 SLH-DSA-SHA2-128s) */
int  poh_root_keygen(poh_root_key_t *root);
void poh_root_free(poh_root_key_t *root);
int  poh_root_sign_device_cert(
    const poh_root_key_t *root,
    uint32_t device_id,
    uint64_t start_slot,
    const poh_wots_pk_t *session_pk,
    uint64_t cert_seq,
    poh_device_cert_t *out_cert
);
int  poh_root_sign_revoke_cert(
    const poh_root_key_t *root,
    uint32_t device_id,
    uint64_t revoke_seq,
    poh_revoke_cert_t *out_cert
);

/* On-Chain Account Verifier */
int  poh_account_init(poh_onchain_account_t *acct, const poh_root_key_t *root);
void poh_account_free(poh_onchain_account_t *acct);
poh_status_t poh_account_register_device(poh_onchain_account_t *acct, const poh_device_cert_t *cert);
poh_status_t poh_account_revoke_device(poh_onchain_account_t *acct, const poh_revoke_cert_t *cert);
poh_status_t poh_account_verify_tx(
    poh_onchain_account_t *acct,
    uint32_t device_id,
    uint64_t current_poh_slot,
    uint64_t tx_slot,
    const uint8_t *tx_msg,
    size_t tx_msg_len,
    const poh_wots_sig_t *sig
);

/* Tier-2 Wallet State Machine */
int  poh_wallet_init(
    poh_wallet_t *w,
    uint32_t device_id,
    uint64_t start_slot,
    const uint8_t sk_seed[32],
    const uint8_t pk_seed[WOTS_N],
    int num_threads
);
void poh_wallet_free(poh_wallet_t *w);

/* Simulate OS/iCloud backup restore (forces recovery guard!) */
void poh_wallet_mark_restored(poh_wallet_t *w, uint64_t now_wall_ms);

/* Clear recovery guard ONLY when a certified durable upper bound covering ALL leaves
 * ever signed by this session key (including unlanded/offline signatures) is supplied.
 * Wall-clock waiting alone is NEVER sufficient to safely resume an old session key;
 * if no certified durable bound is available, this returns POH_ERR_SESSION_ROTATION_REQUIRED
 * and the caller MUST rotate to a fresh session key via poh_wallet_rotate_session(). */
poh_status_t poh_wallet_complete_recovery(
    poh_wallet_t *w,
    uint64_t now_wall_ms,
    int has_certified_durable_upper_bound,
    uint64_t certified_upper_bound_slot
);

/* Safe recovery path when no durable reservation upper bound exists: discard the old
 * session key and initialize a brand-new session tree (fresh device_id / keypair). */
int poh_wallet_rotate_session(
    poh_wallet_t *w,
    uint32_t new_device_id,
    uint64_t new_start_slot,
    const uint8_t new_sk_seed[32],
    const uint8_t new_pk_seed[WOTS_N],
    int num_threads
);

/* Advance the pre-committed durable reservation ceiling (MUST be persisted to
 * non-rollbackable storage BEFORE any signature up to new_ceiling_slot is released). */
poh_status_t poh_wallet_reserve_durable_ceiling(poh_wallet_t *w, uint64_t new_ceiling_slot);

/* Preferred automatic recovery entrypoint after backup restoration:
 *   - If a trustworthy non-rollbackable durable reservation ceiling is available
 *     (backed by hardware enclave monotonic counter or consensus-committed lease),
 *     unlocks the current session strictly past certified_durable_ceiling_slot.
 *   - Otherwise, automatically discards the old session key and rotates to a fresh
 *     session key namespace (new_device_id, new_start_slot, new_sk_seed, new_pk_seed).
 *     Caller MUST still enroll the fresh session via Tier-1 owner authorization and
 *     retire/revoke the previous session authority on-chain. */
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
);
poh_status_t poh_wallet_sign_tx(
    poh_wallet_t *w,
    uint64_t rpc_slot,
    int is_fee_bump_retry,
    const uint8_t *tx_msg,
    size_t tx_msg_len,
    uint64_t *out_tx_slot,
    poh_wots_sig_t *out_sig
);

#endif /* POH_PROTOCOL_H */
