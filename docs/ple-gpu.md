# Native PQ25 GPU encoding

The Rust PQ25 encoder remains the reference implementation. The optional native
worker offloads the complete row calculation (base assignment, projection
correction, scale refinement and residual assignment). The CPU backend requires
no GPU toolkit or worker. No Python or additional Rust dependencies are needed.

## Build

Build the Rust command with:

    cargo build --release --locked --bin ojon_ple_encode

Build the NVIDIA CUDA worker from the repository root:

    nvcc -x cu -DOJON_CUDA -std=c++17 -O2 --fmad=false --prec-div=true --prec-sqrt=true native/ple/pq25_worker.cpp -o pq25-cuda-worker

Select the appropriate CUDA architecture for the installed GPU/toolkit (for
example, add -arch=sm_89 for an Ada GPU). Build the Intel worker in an Intel
oneAPI developer command prompt on Windows with MSVC build tools:

    icx-cl /EHsc /std:c++17 /O2 -fsycl /clang:-fno-fast-math /clang:-ffp-contract=off native/ple/pq25_worker.cpp /Fe:pq25-intel-worker.exe

Use ONEAPI_DEVICE_SELECTOR=level_zero:gpu when selecting the Intel Level Zero
GPU. The Intel worker rejects non-Intel devices. CUDA uses native FP64 for
sensitive reductions; Intel uses paired FP32 arithmetic to improve reduction
precision on GPUs without native FP64. Neither build enables fast math. The
plain FP32 Intel diagnostic build (OJON_INTEL_FP32) is not the qualified path.

## Select a backend

The command reads a contiguous range of 88-byte Q5_0 PLE rows from a source
file at the supplied byte offset. The caller must supply the correct logical
head (0..15) and the matching base book, residual book and projection Gram.
It does not infer GGUF tensor offsets or head boundaries.

    ojon_ple_encode cpu - BASE_BOOK RESIDUAL_BOOK GRAM_F32 SOURCE OFFSET HEAD ROWS OUTPUT_RAW
    ojon_ple_encode cuda /path/to/pq25-cuda-worker BASE_BOOK RESIDUAL_BOOK GRAM_F32 SOURCE OFFSET HEAD ROWS OUTPUT_RAW
    ojon_ple_encode intel C:\path\to\pq25-intel-worker.exe BASE_BOOK RESIDUAL_BOOK GRAM_F32 SOURCE OFFSET HEAD ROWS OUTPUT_RAW

Each command accepts 1..262144 rows from one head. GPU requests are split into
at most 32768 rows; the worker receives bounded binary buffers, not model paths
or shell commands. The CPU and GPU output is raw 25-byte-per-row payload, not
a standalone GGUF, KSDPQ251 shard, or release-qualified model. Use the verified
shard and GGUF assembly pipeline for a complete checkpoint.

## Verification

Default GPU mode independently encodes every row with Rust and rejects any
byte mismatch; it is an exact qualification mode, not a throughput
optimization. Every GPU output row is also decoded and checked for validity.
Output is published without overwriting an existing file, after the complete
batch succeeds and written bytes pass readback.

For experimental faster encoding, append:

    --experimental-sample-stride 128

This compares every 128th row and the final row of each GPU request with the
CPU reference, while validating all rows by decoding. A mismatch still stops
publication. Sampling is not proof that all other rows are identical. The
command explicitly labels sampled output experimental; do not mix it into an
exactly certified production conversion without independent verification.
The sampling stride must be 2..256. No silent CPU fallback is performed.

GPU worker failures, wrong backend selection, invalid books/ranges and parity
mismatches fail closed. The original CPU encoder, existing checkpoints and
GGUF runtime formats are unchanged. Test new hardware, driver/compiler
versions and dictionary sets before trusting a GPU backend.
