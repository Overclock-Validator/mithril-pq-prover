"""Check native O1 fixture packing, warp output order, and optionally the CUDA kernel."""
import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEPTH = 6144


def pack(rows):
    # Transpose from native words to a contiguous, little-endian bitplane per row.
    bits = np.unpackbits(rows, axis=1, bitorder="little").T
    return np.ascontiguousarray(np.packbits(bits, axis=1, bitorder="little")).view("<u4")


def model(a, b):
    # Independent dot products; then simulate each warp lane's four accumulator slots.
    out = np.zeros((128, 16), dtype="<u2")
    a_bits = np.unpackbits(a.view("u1"), axis=1, bitorder="little")
    b_bits = np.unpackbits(b.view("u1"), axis=1, bitorder="little")
    # uint8 wraparound preserves parity.
    parity = (a_bits @ b_bits.T) & 1
    for field in range(0, 256, 16):
        for witness in range(0, 128, 8):
            for lane in range(32):
                row, sub = divmod(lane, 4)
                for slot in range(4):
                    bit = row + (slot // 2) * 8
                    col = witness + sub * 2 + slot % 2
                    out[col, field // 16] |= int(parity[field + bit, col]) << bit
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="also execute on an NVIDIA SM80+ GPU with CuPy")
    options = parser.parse_args()
    data = np.fromfile(HERE / "o1_dense_block.bin", dtype="u1")
    if data.size != DEPTH * 48 + 4096:
        raise ValueError("unexpected O1 fixture size")
    weights, witness, expected = np.split(data, [DEPTH * 32, DEPTH * 48])
    a = pack(weights.reshape(DEPTH, 32))
    b = pack(witness.reshape(DEPTH, 16))
    expected = expected.view("<u2").reshape(128, 16)
    np.testing.assert_array_equal(model(a, b), expected)
    print("Host packing and warp result mapping match all 128 native field words.")
    if options.gpu:
        import cupy as cp
        kernel = cp.RawKernel((HERE / "o1_dense.cu").read_text(), "o1_dense")
        # Two different blocks exercise offsets and reuse the same public weights.
        device_b = cp.asarray(np.stack((b, b[::-1])))
        y = cp.empty((2, 128, 16), dtype=cp.uint16)
        kernel((16, 16, 2), (32,), (cp.asarray(a), device_b, y))
        np.testing.assert_array_equal(y.get(), np.stack((expected, expected[::-1])))
        print("Device kernel matches both dense blocks.")


if __name__ == "__main__":
    main()
