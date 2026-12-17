# RS32 CUDA code

`mithril_gpu_prover` takes permutation inputs through witness generation, Reed–Solomon encoding and BLAKE3 commitment on the GPU. Its output is the 32-byte commitment root. The host emulator in `rs32_prover_host.cuh` constructs a complete proof and the scalar verifier checks the serialized bytes.

Run these commands from the repository root. The first runs host algebra tests and checks the 8K commitment fixture. The next two build the Hopper executables and compare the device commitment with the CPU fixture.

```sh
make -C cuda test_cpu
make -C cuda ARCH=sm_90a prover stage_bench bench_kernels
cuda/mithril_gpu_prover --diff=rs32_fixtures/mithril_rs16_8k_diff.bin --stage2=fused --merkle=4lvl --iters=20
```

The host interoperability test checks complete wire bytes, both supported witness layouts, five fixtures and tamper rejection. Run its executable from the repository root so the fixture paths resolve.

```sh
c++ -O3 -std=c++17 tests/test_cuda_e2e_interop.cpp -o test_cuda_e2e_interop
./test_cuda_e2e_interop
```

`bench_bf_kernels` times isolated primitives. `h100_e2e_bench` times a sequence of stage kernels with synthetic inputs, fixed challenges and a proof-sized transfer payload. Connecting each stage to its predecessor, generating the transcript and openings, serializing a full proof and verifying that output are still required to measure end-to-end device proving. [Archived H100 measurements and validation scope](../benchmarks/h100-archive/README.md)
