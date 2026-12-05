#!/usr/bin/env python3
"""
Independent Official BLAKE3 Cross-Verification Harness
Compares Mithril's C scalar BLAKE3 (b3_hash_std) and multi-chunk wide-leaf
streaming state machine against the official Rust `blake3` reference crate
across:
  1. Official BLAKE3 test-vector pattern (byte i = i % 251) at chunk boundaries
     0, 1, 2, 3, 63, 64, 65, 128, 1023, 1024, 1025, 2048, 2049, 3072, 4096, 8192
  2. All 4 Mithril leaf geometries (768 B, 1,536 B, 6,144 B, 24,576 B) with
     both deterministic and 20 randomized inputs each.

NOTE: This tests the scalar reference & exact per-lane streaming state machine.
Actual AVX-512 SIMD execution of `b3_wide_leaf_feed_4blk_16x` is Offline compiled
here and requires an AVX-512 host (9950X) for live hardware verification.
"""
import os
import subprocess
import sys
import blake3

BIN = sys.argv[1] if len(sys.argv) > 1 else "/tmp/test_audit_regressions"

def run_c_hash(data: bytes):
    p = subprocess.run([BIN, "--hash-stdin"], input=data, capture_output=True, check=True)
    parts = p.stdout.decode().strip().split()
    return parts[0], (parts[1] if len(parts) > 1 else None)

def main():
    # 1. Official BLAKE3 test-vector input pattern (i % 251) across chunk boundaries
    boundary_lens = [0, 1, 2, 3, 63, 64, 65, 128, 1023, 1024, 1025, 2048, 2049, 3072, 4096, 8192]
    for n in boundary_lens:
        data = bytes(i % 251 for i in range(n))
        ref = blake3.blake3(data).hexdigest()
        got_std, got_wl = run_c_hash(data)
        assert got_std == ref, f"b3_hash_std mismatch at len={n}: {got_std} != {ref}"
        if got_wl is not None:
            assert got_wl == ref, f"wide-leaf streaming mismatch at len={n}: {got_wl} != {ref}"
    print(f"[PASS] Official BLAKE3 test-vector pattern ({len(boundary_lens)}/{len(boundary_lens)} boundary lengths, 0..8192 B)")

    # 2. All 4 Mithril leaf geometries (768 B RS32/8K, 1536 B 16K, 6144 B 64K, 24576 B 262K) x 20 random trials
    rng_seed = 0x12345678
    for n in [768, 1536, 6144, 24576]:
        for trial in range(20):
            data = os.urandom(n) if trial > 0 else bytes((i * 131 + n) & 0xFF for i in range(n))
            ref = blake3.blake3(data).hexdigest()
            got_std, got_wl = run_c_hash(data)
            assert got_std == ref, f"b3_hash_std mismatch at leaf={n} trial={trial}"
            assert got_wl == ref, f"wide-leaf streaming mismatch at leaf={n} trial={trial}"
        print(f"[PASS] Official BLAKE3 cross-check at leaf={n:5d} B (20/20 deterministic + random inputs)")

if __name__ == "__main__":
    main()
