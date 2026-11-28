//! Step 0: CPU references and GPU launches for `add` and `add_bias`.

use cudarc::driver::DriverError;
use tensor::gpu::{Gpu, GpuTensor};

/// CPU references. Write these first; they are the oracle your kernels are checked against.
pub mod cpu {
    use tensor::Tensor;

    /// Elementwise `a + b`. Panics if shapes differ.
    pub fn add(a: &Tensor, b: &Tensor) -> Tensor {
        assert_eq!(a.shape(), b.shape(), "add: shape mismatch");
        // contiguous() so transposed views are read in logical order, not storage order.
        let (a, b) = (a.clone().contiguous(), b.clone().contiguous());
        let data = a.data().iter().zip(b.data()).map(|(x, y)| x + y).collect();
        Tensor::from_vec(data, a.shape()).unwrap()
    }

    /// `x` is `[rows, cols]`, `bias` is `[cols]`; returns `x[r, c] + bias[c]`. Panics on bad shapes.
    pub fn add_bias(x: &Tensor, bias: &Tensor) -> Tensor {
        assert_eq!(x.shape().len(), 2, "add_bias: x must be 2-D");
        let (rows, cols) = (x.shape()[0], x.shape()[1]);
        assert_eq!(bias.shape(), &[cols], "add_bias: bias must be [cols]");
        let mut data = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                data.push(x.get(&[r, c]) + bias.get(&[c]));
            }
        }
        Tensor::from_vec(data, x.shape()).unwrap()
    }
}

/// The compiled PTX for kernels/elementwise.cu.
const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/elementwise.ptx"));

/// This step's kernels, loaded once and reused for every launch.
pub struct Kernels {
    // step 0: your fields
}

impl Kernels {
    pub fn load(gpu: &Gpu) -> Result<Kernels, DriverError> {
        todo!("step 0: load PTX as a module, look up each function by name")
    }

    /// Writes `a + b` into `out`, which the caller allocates (so loops can reuse buffers).
    /// Panics unless all three shapes match. Returns once the launch is queued, not finished.
    pub fn add(
        &self,
        gpu: &Gpu,
        a: &GpuTensor,
        b: &GpuTensor,
        out: &mut GpuTensor,
    ) -> Result<(), DriverError> {
        todo!("step 0")
    }

    /// `x` and `out` are `[rows, cols]`, `bias` is `[cols]`. Panics on bad shapes.
    pub fn add_bias(
        &self,
        gpu: &Gpu,
        x: &GpuTensor,
        bias: &GpuTensor,
        out: &mut GpuTensor,
    ) -> Result<(), DriverError> {
        todo!("step 0")
    }
}
