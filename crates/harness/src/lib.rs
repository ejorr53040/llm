//! Test infrastructure shared by every step. Not part of the homework: you don't edit this.
//!
//! - [`Fixtures`]: golden tensors written by a step's `gen_fixtures.py` (PyTorch).
//! - [`check`]: compares your output to a golden tensor and prints one report line.
//! - [`bench`]: times a closure and prints achieved memory bandwidth.

use std::{collections::HashMap, path::Path, time::Instant};

use safetensors::{Dtype, SafeTensors};

/// Golden tensors loaded from a `.safetensors` file, as flat row-major `f32` data plus a shape.
pub struct Fixtures {
    tensors: HashMap<String, (Vec<f32>, Vec<usize>)>,
}

impl Fixtures {
    /// Loads `<step crate>/fixtures/<name>.safetensors`. Pass `env!("CARGO_MANIFEST_DIR")`.
    pub fn load(manifest_dir: &str, name: &str) -> Fixtures {
        let path = Path::new(manifest_dir).join("fixtures").join(format!("{name}.safetensors"));
        let bytes = std::fs::read(&path).unwrap_or_else(|_| {
            panic!("missing {}; run scripts/fixtures.sh from the repo root", path.display())
        });
        let st = SafeTensors::deserialize(&bytes).expect("valid safetensors file");
        let tensors = st
            .tensors()
            .into_iter()
            .map(|(name, view)| {
                assert_eq!(view.dtype(), Dtype::F32, "fixture {name} must be float32");
                let data = view
                    .data()
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                (name, (data, view.shape().to_vec()))
            })
            .collect();
        Fixtures { tensors }
    }

    /// Returns `(data, shape)` for a named fixture tensor.
    pub fn get(&self, name: &str) -> (Vec<f32>, Vec<usize>) {
        self.tensors
            .get(name)
            .unwrap_or_else(|| panic!("fixture has no tensor named {name:?}"))
            .clone()
    }
}

/// Per-element tolerance, same rule as `torch.allclose`: `|got - want| <= atol + rtol * |want|`.
#[derive(Clone, Copy, Debug)]
pub struct Tol {
    pub atol: f32,
    pub rtol: f32,
}

impl Tol {
    /// Bit-exact: for ops with one rounding per element computed the same way on CPU and GPU.
    pub const EXACT: Tol = Tol { atol: 0.0, rtol: 0.0 };
    /// Default for fp32 elementwise work.
    pub const F32: Tol = Tol { atol: 1e-6, rtol: 1e-5 };
}

/// Prints `op  max_abs_err  max_rel_err  PASS|FAIL` and returns whether it passed.
/// Shape mismatches fail without comparing data.
pub fn check(op: &str, got: &[f32], got_shape: &[usize], want: &[f32], want_shape: &[usize], tol: Tol) -> bool {
    if got_shape != want_shape || got.len() != want.len() {
        println!("{op:<24} shape {got_shape:?} (len {}) != expected {want_shape:?} (len {})  FAIL", got.len(), want.len());
        return false;
    }
    let mut max_abs = 0f32;
    let mut max_rel = 0f32;
    let mut pass = true;
    for (&g, &w) in got.iter().zip(want) {
        let abs = (g - w).abs();
        // NaN never compares <=, so a NaN anywhere fails.
        if !(abs <= tol.atol + tol.rtol * w.abs()) {
            pass = false;
        }
        max_abs = max_abs.max(abs);
        max_rel = max_rel.max(abs / w.abs().max(f32::MIN_POSITIVE));
    }
    let verdict = if pass { "PASS" } else { "FAIL" };
    println!("{op:<24} max_abs_err {max_abs:.3e}  max_rel_err {max_rel:.3e}  {verdict}");
    pass
}

/// Runs `f` `warmup` times, then `iters` times, and prints the mean time and achieved bandwidth.
/// `f` must block until the GPU work finishes (end it with `stream.synchronize()`).
/// `bytes` is the bytes the op must read plus write once (e.g. `3 * n * 4` for `out = a + b`).
pub fn bench(op: &str, bytes: usize, peak_gbps: f64, mut f: impl FnMut()) {
    let (warmup, iters) = (5, 50);
    for _ in 0..warmup {
        f();
    }
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    let secs = start.elapsed().as_secs_f64() / iters as f64;
    let gbps = bytes as f64 / secs / 1e9;
    println!(
        "{op:<24} {:>9.1} us  {gbps:>7.1} GB/s  {:>5.1}% of {peak_gbps} GB/s peak",
        secs * 1e6,
        100.0 * gbps / peak_gbps
    );
}
