# LLM from scratch: Rust + CUDA

Learn the algorithms behind LLMs (gradient descent, backprop, softmax, Adam, attention, LoRA…) one
concept at a time, then implement each as a CPU reference in Rust and a CUDA kernel, checked against
PyTorch. Capstone: a char-level GPT trained on TinyShakespeare, then LoRA-fine-tuned.

## Per-step loop

```mermaid
flowchart LR
  A[SPEC.md] --> B["/homework steps/NN-name/SPEC.md"]
  B --> C[CPU Rust reference]
  C --> D[CUDA kernel]
  D --> E["cargo test -p stepNN"]
  E --> F[benchmark, notes, commit]
```

1. `/homework steps/NN-name/SPEC.md`: quiz on the math refresher, the paper derivation, then kernel design.
2. Write the CPU reference, then the kernel; say "check" to `/homework` for review as you go.
3. Correctness against the PyTorch fixtures gates the step. Performance targets are stretch, report-only.
4. Tick the step below, record the benchmark in Notes, commit.

Specs are written one step ahead, so later starter code matches the `tensor` API you actually built.

## Steps

| Done | # | Step | Math refresher | Required reading | Notes |
|---|---|---|---|---|---|
| [ ] | 0 | Toolchain, tensors, first kernels (+ Rust and CUDA-model primers) | Row-major layout, strides, broadcasting | Rust Book ch. 4/9/10.2; PMPP ch. 2–3 | |
| [ ] | 1 | Matmul: naive → shared-memory tiled | Matmul as a linear map, shapes, transposes | PMPP ch. 4–6 | |
| [ ] | 2 | Reductions: sum, max, mean | Summation order; fp addition isn't associative | PMPP ch. 10 | |
| [ ] | 3 | Gradient descent on linear regression | Gradient as steepest ascent; MSE as Gaussian likelihood | Karpathy *Zero to Hero* L1 | |
| [ ] | 4 | Backprop: scalar autograd, then hand-written backward | Chain rule, Jacobians, gradient of a matmul | micrograd; `llm.c` | |
| [ ] | 5 | Softmax + cross-entropy (stable, online, fused backward) | Log-likelihood, KL, log-sum-exp | Milakov & Gimelshein 2018 | |
| [ ] | 6 | MLP on MNIST | Composition; init variance | Karpathy L2–3 | |
| [ ] | 7 | Optimizers: momentum, Adam, AdamW, schedules, clipping | Moving averages, bias correction | Kingma & Ba 2014; Loshchilov & Hutter 2017 | |
| [ ] | 8 | LayerNorm / RMSNorm, forward + backward | Mean/variance, gradients through normalization | Ba et al. 2016; Zhang & Sennrich 2019 | |
| [ ] | 9 | Tokenization + embeddings (gather, scatter-add backward) | Embedding as one-hot matmul | Karpathy BPE lecture | |
| [ ] | 10 | Attention: SDPA, causal mask, multi-head, RoPE | Dot product as similarity, 2-D rotations | Vaswani et al. 2017; Su et al. (RoFormer) | |
| [ ] | 11 | GPT on TinyShakespeare | Residual stream | Karpathy *Let's build GPT*; `llm.c` | |
| [ ] | 11b | *(optional)* GPT-2 small weights, match HuggingFace logits | | GPT-2 paper | |
| [ ] | 12 | FlashAttention | Online-softmax rescaling across tiles | Dao et al. 2022 | |
| [ ] | 13 | Inference: KV cache, sampling (temperature, top-k, top-p) | KV memory arithmetic; sampling a distribution | | |
| [ ] | 14 | LoRA fine-tune of the step 11 GPT | Rank, low-rank factorization | Hu et al. 2021 | |
| [ ] | 15 | *(optional)* Mixed precision (bf16, tensor cores), int8 quantization | fp formats | PMPP tensor-core material | |

Large steps (10–12) get split into sub-steps when their specs are written.

## Layout

```
crates/tensor/      your tensor library (host Tensor, Gpu, GpuTensor); grows every step
crates/harness/     given: fixture loading, PASS/FAIL report, bandwidth bench
crates/ptx-build/   given: build.rs helper, nvcc -ptx -arch=sm_89 for kernels/*.cu
steps/NN-name/
  SPEC.md           goal, refreshers, paper derivations, reading, signatures, tests, stretch target
  src/lib.rs        your CPU references (`cpu` module) and launch wrappers (`Kernels`)
  kernels/*.cu      your kernels
  gen_fixtures.py   PyTorch golden values -> fixtures/*.safetensors (git-ignored)
  tests/            given tests
scripts/fixtures.sh   regenerate fixtures (all steps, or name some)
scripts/fetch_data.sh MNIST + TinyShakespeare into data/ (git-ignored)
```

## Commands

```bash
scripts/fixtures.sh                     # needs uv; first run downloads torch
scripts/fetch_data.sh                   # before step 6
cargo test -p step00 -- --nocapture     # correctness
cargo test -p step00 --release -- --ignored --nocapture   # benchmark
CUDA_ARCH=sm_86 cargo build             # different GPU
```

## Decisions

- **Host + kernels:** Rust host code via `cudarc` (0.19, CUDA version from the build system); kernels in
  CUDA C compiled to PTX at `cargo build`. Kernels are loaded only inside each step's `Kernels`, so a later
  move to Rust-CUDA, if it stabilises, rewrites `kernels/*.cu` and those loaders, nothing else.
- **CPU reference first** every step: separates "is my math right" from "is my kernel right".
- **Backward passes by hand** after one scalar-autograd step, as in `llm.c`. No tensor autograd tape.
- **Golden values from PyTorch**, stored as safetensors; the same loader later reads GPT-2 weights.
- **Tolerances** follow `torch.allclose`; each spec states its own and why.
- **Out-parameters** for device ops (`out: &mut GpuTensor`): training loops reuse buffers, and benchmarks
  measure the kernel instead of the allocator.
- **Hardware:** RTX 4080 Laptop GPU, sm_89, 12 GB, 432 GB/s peak, 58 SMs.
