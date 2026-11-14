# Step 0: Toolchain, tensors, first kernels

## Goal

Build the host `Tensor` (flat buffer + shape + strides) and its GPU counterpart, then write and launch
two kernels: a 1-D elementwise `add` and a 2-D broadcast `add_bias`. Every later step stands on this:
the strides are how step 1 does transposed matmuls for free, and `add_bias` is half of a linear layer.

You write every function body marked `todo!()` and every kernel body marked `// step 0: your code`.

## Refresher A: Rust you'll use every step

- **Ownership and moves.** `fn t(self) -> Tensor` *consumes* the tensor: the caller can't use the old
  one, so no copy is needed and nothing can see a half-transposed state. Compare `&self` (shared borrow)
  and `&mut self` (exclusive borrow). `Kernels::add` takes `out: &mut GpuTensor` for the same reason
  the kernel writes through `float* out`: one writer at a time.
- **`Result` and `?`.** CUDA calls fail (no device, out of memory, bad PTX). They return
  `Result<T, DriverError>`; `?` returns the error to the caller early. `from_vec` returns your own
  `TensorError`.
- **Traits.** `impl Display for TensorError` defines how `{}` prints it; `impl Error` (already given)
  lets it be used with `?` in functions that return `Box<dyn Error>`.
- **Slices.** `&[usize]` borrows any contiguous run: a `Vec`, an array, part of either.
  Store shapes as `Vec<usize>`, hand them out as `&[usize]`.
- **`Arc`.** cudarc hands out `Arc<CudaContext>` / `Arc<CudaStream>`: reference-counted shared
  ownership, so many structs can hold the same context. `Arc::clone` is a refcount bump, not a copy.

Quiz targets: why `t(self)` and not `t(&self)`; what `?` desugars to; why `contiguous(self)` can
return without copying when the tensor is already contiguous.

## Refresher B: the CUDA execution model

- **Host vs device.** The CPU (host) and GPU (device) have separate memory. Data crosses the PCIe bus
  explicitly: `clone_htod` (host to device), `clone_dtoh` (device to host). Those copies are slow
  relative to the GPU's own memory, which is why later steps keep tensors on the device.
- **Kernels and the thread hierarchy.** A kernel runs once per thread. Threads are grouped into
  **blocks** (up to 1024 threads, sharing fast on-chip memory and able to synchronize), and blocks
  into a **grid**. Each thread finds its element from `blockIdx`, `blockDim`, `threadIdx`
  (each with `.x .y .z`). Blocks run in any order; there is no way to synchronize across blocks
  inside one kernel launch.
- **Warps.** The hardware executes threads 32 at a time in lockstep: a warp. Block sizes should be a
  multiple of 32. When threads of one warp take different branches, both paths run serially
  (divergence).
- **SMs.** Blocks are scheduled onto streaming multiprocessors. Your RTX 4080 Laptop GPU has 58
  SMs. Many resident blocks per SM is how the GPU hides memory latency: while one warp waits on
  memory, another runs.
- **Memory hierarchy (fast to slow).** Registers (per thread) → shared memory (per block, about 100 KB
  per SM) → L2 cache (shared by all SMs, tens of MB) → global memory (GDDR6, 12 GB, 432 GB/s peak).
  Step 0 uses only registers and global memory; step 1 introduces shared memory.
- **Coalescing (preview).** When the 32 threads of a warp read 32 consecutive floats, the hardware
  merges them into a few wide transactions. `out[i] = a[i] + b[i]` with `i` following `threadIdx.x`
  is coalesced; striding through memory is not. This is why the `.x` dimension should walk the
  contiguous (column) index in `add_bias`.
- **Asynchrony.** A kernel launch returns immediately; the work is queued on a **stream** and runs
  in order with other work on that stream. `clone_dtoh` waits for prior work; to time a kernel you
  must call `stream.synchronize()`.
- **Bounds.** Grids come in whole blocks, so the last block usually overhangs the data. Every kernel
  needs `if (i < n)` (or a loop condition) or it writes past the end of the buffer.

Quiz targets: block count for `n = 1_000_003` with 256-thread blocks and how many threads of the
last block do nothing; the (r, c) a thread computes in a 2-D launch; why `add` can return before the
GPU has done anything.

## Refresher C: math

- **Row-major layout.** A `[d0, d1, ..., dk]` tensor is stored with the last index varying fastest.
- **Strides.** `stride[k]` = elements to skip to step index `k` by one. For row-major:
  `stride[last] = 1`, `stride[k] = stride[k+1] * shape[k+1]`. Element `(i0, ..., ik)` sits at
  `offset = Σ i_k · stride[k]`.
- **Transpose as a stride swap.** Swapping two entries of `shape` *and* the same two entries of
  `strides` gives the transposed view of the same buffer. Element `(j, i)` of the view
  reads offset `j·stride'[0] + i·stride'[1] = i·stride[0] + j·stride[1]`, which is element `(i, j)`
  of the original. No data moves. Making it contiguous again requires a real copy.
- **Broadcasting.** `x + bias` with `x: [rows, cols]`, `bias: [cols]` treats `bias` as if repeated on
  every row: `bias` behaves like a tensor with stride 0 along the row dimension.
- **Scalars.** A shape of `[]` (rank 0) has one element: the empty product is 1.

## Derive on paper before coding

1. Strides of a `[2, 3, 4]` tensor, and the offset of `[1, 2, 3]`.
2. Shape and strides of the transpose of a `[3, 4]` tensor; is it contiguous, and how do you tell
   from the strides alone?
3. For `n = 1_000_003` and 256 threads per block: the grid size, and the global index of thread 17
   in block 5.
4. For `add_bias` on `[1000, 37]` with `block_dim = (32, 8)`: the grid dimensions, and the flat
   offset that thread `(threadIdx.x = 4, threadIdx.y = 3)` of block `(blockIdx.x = 1, blockIdx.y = 2)` touches.

## Reading

Required:
- *The Rust Programming Language*: ch. 4 (ownership), ch. 9 (error handling), ch. 10.2 (traits).
  Skim ch. 16.3 for `Arc`.
- *Programming Massively Parallel Processors*, 4th ed. (Hwu, Kirk, El Hajj): ch. 2 (data-parallel
  computing, vector add) and ch. 3 (multidimensional grids and data).
- CUDA C++ Programming Guide, "Programming Model" chapter: kernels, thread hierarchy, memory hierarchy.

Optional:
- PMPP ch. 4 (compute architecture and scheduling: warps, latency hiding).
- cudarc examples on GitHub (`chelsea0x3b/cudarc`, `examples/`) for the launch-builder pattern.

## What you write

`crates/tensor/src/lib.rs`: `Tensor` fields, `zeros`, `from_vec`, `shape`, `strides`, `data`,
`numel`, `offset` (panic message must contain `out of bounds`), `get`, `t`, `is_contiguous`,
`contiguous`, and `Display for TensorError`.

`crates/tensor/src/gpu.rs`: `Gpu` (context + stream), `GpuTensor` (device buffer + shape),
`zeros`, `shape`, `numel`, `buf`, `buf_mut`, `to_cpu`, and `Tensor::to_gpu`.

`steps/00-toolchain/src/lib.rs`: `cpu::add`, `cpu::add_bias`, `Kernels::load`, `Kernels::add`,
`Kernels::add_bias`.

`steps/00-toolchain/kernels/elementwise.cu`: kernel bodies for `add` and `add_bias`.

cudarc pieces you'll need (look them up on docs.rs): `CudaContext::new`, `CudaContext::default_stream`,
`CudaContext::load_module` with `cudarc::nvrtc::Ptx::from_src`, `CudaModule::load_function`,
`CudaStream::{alloc_zeros, clone_htod, clone_dtoh, launch_builder}`, `LaunchConfig`, and the
`PushKernelArg` trait for `.arg(...)`. Launching is `unsafe`: Rust can't check that the arguments
match the kernel's C signature. That check is yours.

Suggested order: `TensorError` + `Tensor` → host tests pass → CPU references → `Gpu`/`GpuTensor` →
round-trip tests → `add` → `add_bias`.

## Tests

```bash
scripts/fixtures.sh 00-toolchain           # once: writes fixtures/step00.safetensors via PyTorch
cargo test -p step00 -- --nocapture
```

Expected when done: `12 passed; 0 failed; 1 ignored`, with these check lines (order varies because
tests run in parallel):

```
contiguous(m.t())        max_abs_err 0.000e0  max_rel_err 0.000e0  PASS
cpu::add                 max_abs_err 0.000e0  max_rel_err 0.000e0  PASS
cpu::add_bias            max_abs_err 0.000e0  max_rel_err 0.000e0  PASS
round trip               max_abs_err 0.000e0  max_rel_err 0.000e0  PASS
upload m.t()             max_abs_err 0.000e0  max_rel_err 0.000e0  PASS
gpu add (add)            max_abs_err 0.000e0  max_rel_err 0.000e0  PASS
gpu add (add1)           max_abs_err 0.000e0  max_rel_err 0.000e0  PASS
gpu add_bias             max_abs_err 0.000e0  max_rel_err 0.000e0  PASS
gpu add_bias_wide        max_abs_err 0.000e0  max_rel_err 0.000e0  PASS
```

The tolerance here is **exact** (`Tol::EXACT`). One IEEE-754 fp32 addition per element is correctly
rounded on both CPU and GPU, so the results must match bit for bit. From step 2 on, a GPU reduction
adds in a different order than the CPU, and the tolerances loosen; that is a property of
floating-point arithmetic, not a bug.

Edge cases the fixtures cover: an odd length (`1_000_003`), a single element, 37 columns (not a
multiple of the block width), 1025 columns (wider than one block), and uploading a transposed view.

## Stretch: bandwidth

```bash
cargo test -p step00 --release -- --ignored --nocapture
```

`add` reads two floats and writes one per element, so it is memory-bound: its speed is limited by
bytes moved, not arithmetic. Target ≥ 75% of the 432 GB/s peak on 64M elements. Things to try: block
size (128/256/512), and a **grid-stride loop** (launch a fixed number of blocks, a few per SM, and have
each thread loop `i += gridDim.x * blockDim.x`). Report the number in your notes; it doesn't block the step.

## Done when

- All 12 tests pass.
- You can answer the quiz targets above without notes.
- Bandwidth result recorded in `ROADMAP.md`'s notes column.
