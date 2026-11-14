// Step 0 kernels. Compiled to PTX by build.rs; loaded by `Kernels::load` in src/lib.rs.
// `extern "C"` keeps the names unmangled so Rust can look them up as "add" and "add_bias".

// out[i] = a[i] + b[i] for i in [0, n).
extern "C" __global__ void add(const float* a, const float* b, float* out, int n) {
    // step 0: your code
}

// x and out are [rows, cols] row-major; bias is [cols].
// out[r, c] = x[r, c] + bias[c]. Launch on a 2-D grid: one thread per (r, c).
extern "C" __global__ void add_bias(const float* x, const float* bias, float* out, int rows, int cols) {
    // step 0: your code
}
