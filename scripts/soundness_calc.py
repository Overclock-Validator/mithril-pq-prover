#!/usr/bin/env python3
"""
Exact Round-by-Round Classical & CMS19 Quantum QROM Soundness Calculator
Synchronized 1:1 with the implemented C headers (`QG_LOG_CONSTRAINTS = 18`,
`QROM_RS17` `LOG_INTERLEAVE = 3` (`N_RS = 131,072`), and 384-bit-capacity
Grøstl-P512 sponge commitments).
"""
import math

def log2(x):
    return math.log2(x)

def analyze_mode(
    name, field_bits, log_hashes, log_rate, log_interleave,
    n_queries, pow_bits, digest_bits, sponge_cap_bits,
    use_johnson=False, m_j=4, n_tree_proofs=1, adder_vars=14, log_con=18
):
    log_zc = 6 + log_hashes          # 20 for N_HASHES=16384, 19 for N_HASHES=8192, 24 for N_HASHES=262144
    log_outer = 4 + log_hashes       # 18 for N_HASHES=16384, 17 for N_HASHES=8192, 22 for N_HASHES=262144
    log_k = log_outer - log_interleave
    log_rs = log_k + log_rate
    N_rs = 1 << log_rs
    rho = 1.0 / (1 << log_rate)
    F = 2.0 ** field_bits

    rounds = []
    # R1: r_zc[0..log_zc-1] + gamma (20 S-box polys, deg 19 + multilinear deg log_zc)
    rounds.append(("R1: Zerocheck pt r_zc + gamma", (19.0 + log_zc) / F))
    for k in range(log_zc):
        rounds.append((f"ZC round {k} (Gruen deg-3)", 3.0 / F))
    # Zero-Overflow Stake Adder Zerocheck (`adder_vars` = 14 recursive, 17 single-shot)
    rounds.append((f"Adder ZC pt r_add + gam_add ({adder_vars} vars)", (2.0 + adder_vars) / F))
    for k in range(adder_vars):
        rounds.append((f"Adder ZC round {k} (Gruen deg-3)", 3.0 / F))
    # Stage 3B: multilinear tensor r_wire[0..log_con-1] (`18` recursive, `21` single-shot)
    rounds.append((f"Stage 3B: Multilinear wire batch r_wire ({log_con} vars)", float(log_con) / F))
    for k in range(log_hashes):
        rounds.append((f"Stage 3B: Wiring SC round {k} (deg-2)", 2.0 / F))
    # Stage 4 Ring-Switch: eta (deg 20), rho (deg 15), xi (deg 4)
    rounds.append(("Stage 4: State/sublane/adder batch (eta, rho, xi)", 20.0 / F))
    frob_deg = 127.0 if field_bits == 128 else 255.0
    rounds.append(("Stage 4: Frobenius Ring-Switch alpha", frob_deg / F))
    rounds.append(("Stage 4: Ring-Switch claim batch mu", 2.0 / F))
    for k in range(log_outer):
        rounds.append((f"Stage 4: 3-Poly WSC round {k} (deg-2)", 2.0 / F))
    rounds.append(("Stage 5: Poly batch lambda", 2.0 / F))

    # Coupled FRI Commit + Sumcheck rounds (`log_k` rounds)
    if not use_johnson:
        # Unconditional Unique Decoding Radius (BCIKS20 Theorem 4.1): delta = (1 - rho) / 2
        delta = (1.0 - rho) / 2.0
        for i in range(log_k):
            n_cur = N_rs >> i
            rounds.append((f"FRI fold+SC round {i} (UDR)", (n_cur + 2.0) / F))
    else:
        # Proven Johnson Radius (BCIKS20 Theorem 7.2): delta = 1 - sqrt(rho)*(1 + 1/(2*m_j))
        delta = 1.0 - math.sqrt(rho) * (1.0 + 1.0 / (2.0 * m_j))
        err_j_tot = ((m_j + 0.5) ** 7) * (N_rs ** 2) / (3.0 * (rho ** 1.5) * F)
        for i in range(log_k):
            rounds.append((f"FRI fold+SC round {i} (Johnson m={m_j})", err_j_tot / log_k + 2.0 / F))

    err_query = ((1.0 - delta) ** n_queries) * (2.0 ** (-pow_bits))
    rounds.append((f"FRI Query ({n_queries}q) + {pow_bits}b PoW", err_query))

    r_fs = len(rounds)
    sum_eps = sum(e for _, e in rounds)
    max_interactive_name, max_interactive = max(rounds[:-1], key=lambda x: x[1])

    # Classical soundness: IOP + Merkle birthday + Sponge capacity birthday
    cls_iop_bits = -log2(sum_eps)
    cls_merkle_bits = min(digest_bits / 2.0, sponge_cap_bits / 2.0)
    cls_single = min(cls_iop_bits, cls_merkle_bits)
    cls_tree = cls_single - log2(n_tree_proofs)

    # Quantum QROM soundness (Chiesa-Manohar-Spooner CMS19 Theorem 7.2):
    #   Q_cms19 = 1 / sqrt((2 * r_fs + 1) * sum_eps)
    qrom_fs_bits = -0.5 * log2((2.0 * r_fs + 1.0) * sum_eps)
    qrom_merkle_bht = min(digest_bits / 3.0, sponge_cap_bits / 3.0)
    qrom_sponge_grover = sponge_cap_bits / 2.0
    qrom_single = min(qrom_fs_bits, qrom_merkle_bht, qrom_sponge_grover)
    qrom_tree = qrom_single - 0.5 * log2(n_tree_proofs)

    print(f"=== {name} ===")
    print(f"  Params: F=GF(2^{field_bits}), N_H={1<<log_hashes}, Rate=1/{1<<log_rate}, LOG_INT={log_interleave} (N_RS={N_rs}), Q={n_queries}, PoW={pow_bits}b, Dig={digest_bits}b, Cap={sponge_cap_bits}b")
    print(f"  Rounds r_FS = {r_fs} | delta = {delta:.5f} ({-log2(1-delta):.5f} bits/query)")
    print(f"  Weakest interactive round: {max_interactive_name} -> 2^({log2(max_interactive):.2f})")
    print(f"  Query+PoW round error:     2^({log2(err_query):.2f}) | Sum RBR eps: 2^({log2(sum_eps):.2f})")
    print(f"  Classical Soundness (1 pf / {n_tree_proofs:2d}-pf tree): {cls_single:6.2f}b / {cls_tree:6.2f}b  (IOP={cls_iop_bits:.2f}b, Hash={cls_merkle_bits:.1f}b)")
    print(f"  Quantum QROM        (1 pf / {n_tree_proofs:2d}-pf tree): {qrom_single:6.2f}b / {qrom_tree:6.2f}b  (CMS19={qrom_fs_bits:.2f}b, BHT={qrom_merkle_bht:.1f}b)")
    print()

if __name__ == "__main__":
    # 1. Track A `Std-128F` (`quantumglow_grostl_stark.c`): 14 inner chunks -> 27 total proofs (Rate 1/4) or 28 -> 55 (Rate 1/8)
    analyze_mode("Std-128F Recursive Inner/Mid Node (96q + 22b PoW, Johnson m=4)",  128, 14, 2, 4,  96, 22, 256, 256, True,  4, 27)
    analyze_mode("Std-128F Single Root Proof (124q + 22b PoW, UDR Unconditional)", 128, 14, 2, 4, 124, 22, 256, 256, False, 4,  1)
    analyze_mode("Std-128F Rate-1/8 UDR (121q + 0b PoW, 28 chunks / 55-pf tree)",  128, 13, 3, 4, 121,  0, 256, 256, False, 4, 55)

    # 2. Track A `Cat1-256F` (`quantumglow_qrom256_stark.c` with `QROM_RS17`, `LOG_INTERLEAVE = 3`, `N_RS = 131,072`, 384b FS cap)
    analyze_mode("Cat1-256F RS17 Recursive Tree Node (150q + 20b PoW, Johnson m=4)", 256, 14, 2, 3, 150, 20, 256, 384, True,  4, 27)
    analyze_mode("Cat1-256F RS17 Single Root Proof (156q + 20b PoW, Johnson m=4)",   256, 14, 2, 3, 156, 20, 256, 384, True,  4,  1)
    analyze_mode("Cat1-256F RS17 Single Root Proof (188q + 20b PoW, UDR Uncond.)",   256, 14, 2, 3, 188, 20, 256, 384, False, 4,  1)

    # 3. Track A `HighQROM-256F` (`-DQROM_48B_RATE8`, true 384-bit-capacity 48B Merkle & FS sponges, 28 chunks / 55-pf tree)
    analyze_mode("HighQROM-256F Rate-1/8 Johnson m=4 (156q + 20b PoW, 48B / 384b-cap)", 256, 13, 3, 4, 156, 20, 384, 384, True,  4, 55)
    analyze_mode("HighQROM-256F Rate-1/8 UDR Uncond. (228q + 20b PoW, 48B / 384b-cap)", 256, 13, 3, 4, 228, 20, 384, 384, False, 4, 55)

    # 4. Track A Single-Shot Root-Only (`quantumglow_singleshot_stark.c`, N_HASHES=262,144, ZERO intermediate headers!)
    analyze_mode("Single-Shot Std-128F RS21 UDR (126q + 20b PoW, 1 proof total)",       128, 18, 2, 3, 126, 20, 256, 384, False, 4, 1, 17, 21)
    analyze_mode("Single-Shot Cat1-256F RS21 Johnson m=4 (156q + 20b PoW, 1 proof)",    256, 18, 2, 3, 156, 20, 256, 384, True,  4, 1, 17, 21)
    analyze_mode("Single-Shot Cat1-256F RS21 UDR Uncond. (190q + 20b PoW, 1 proof)",    256, 18, 2, 3, 190, 20, 256, 384, False, 4, 1, 17, 21)
    analyze_mode("Single-Shot HighQROM-256F RS22 Johnson (156q + 20b PoW, 48B / 384b)", 256, 18, 3, 3, 156, 20, 384, 384, True,  4, 1, 17, 21)
    analyze_mode("Single-Shot HighQROM-256F RS22 UDR (228q + 20b PoW, 48B / 384b)",     256, 18, 3, 3, 228, 20, 384, 384, False, 4, 1, 17, 21)
