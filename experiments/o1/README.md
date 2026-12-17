# Dense O1 binary projection

For each high-hash block, the dense part of RS32 Stage 4 maps 6,144 packed witness rows and 6,144 public field weights to 128 field elements. Each output bit is the parity of a binary dot product. The weight bitplanes can be shared across blocks.

## CPU parity path

Build the optimized RS32 driver with the usual flags plus `-DMITHRIL_O1_PARITY` to replace its dense byte-bucket projection with a packed parity oracle. It packs weights once per proof. The existing field scaling, chain and Merkle selectors, public corrections, serializer and verifier still run. The default CPU path uses the byte buckets.

```sh
gcc -O3 -march=native -I. -Iexperiments -Iengine -Ibinius_gpu \
  -DP1_LOG_HASHES=13 -DP1_NARROW_RS32 -DP1_CAT1_256 -DP1_FRI_156Q \
  -DP1_POW_BITS=0 -DMITHRIL_O1_PARITY experiments/mithril_rs32_opt.c \
  -o rs32-parity -lpthread -lm
./rs32-parity --nt=8 --rs=3 --wl=0 --iters=1 --dump-proof=parity.bin
cmp parity.bin rs32_fixtures/mithril_rs16_8k_indep_radix448.bin
```

## CUDA kernel

Each warp computes a 16 × 8 output tile using 48 depth-128 AND–popcount MMA instructions. It packs the parity bits into native field-limb order before writing output. The input is already transposed into 32-bit depth words. Grid dimensions are 16 × 16 × number of high-hash blocks, with exactly 32 threads per block. This is a warp-level CUDA kernel for the dense projection only. The full CPU proof check above exercises its mathematical counterpart. The proposed Hopper warpgroup tiles and Stage 3A GPU contractions are separate experiments. [NVIDIA PTX fragment layout](https://docs.nvidia.com/cuda/parallel-thread-execution/#matrix-fragments-for-mma-m16n8k128)

From the repository root, run the fixture check with NumPy. Adding `--gpu` runs the compiled kernel on two different witness blocks using CuPy on an NVIDIA SM80+ device.

```sh
python3 experiments/o1/check_dense.py
python3 experiments/o1/check_dense.py --gpu
```

The supplied captured block contains the native public weights, witness input and 128 expected field words. All 128 matched in the host packing and warp-output model. NVIDIA NVRTC 12.8 compiled the kernel to an 8,896-byte `sm_90` device ELF. The benchmark Ryzen has no NVIDIA device. Physical GPU correctness, throughput, packing cost and end-to-end GPU proof latency remain unmeasured.
