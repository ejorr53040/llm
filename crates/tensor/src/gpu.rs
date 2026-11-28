//! Device side: a CUDA context + stream, and tensors that live in GPU memory.
//!
//! Kernels are not loaded here. Each step loads its own PTX module (see the step's `Kernels`),
//! so swapping CUDA C for Rust-CUDA later only touches the steps' kernel files.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DriverError};

use crate::Tensor;

/// One GPU: a context and the stream all work is queued on.
pub struct Gpu {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
}

impl Gpu {
    /// Opens device 0.
    pub fn new() -> Result<Gpu, DriverError> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.default_stream();
        Ok(Gpu { ctx, stream })
    }

    pub fn ctx(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }
}

/// A contiguous, row-major tensor in device memory.
pub struct GpuTensor {
    buf: CudaSlice<f32>,
    shape: Vec<usize>,
}

impl GpuTensor {
    /// Allocates a zero-filled device tensor.
    pub fn zeros(gpu: &Gpu, shape: &[usize]) -> Result<GpuTensor, DriverError> {
        let buf = gpu.stream.alloc_zeros::<f32>(shape.iter().product())?;
        Ok(GpuTensor { buf, shape: shape.to_vec() })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Device buffer, for passing to kernels as an input.
    pub fn buf(&self) -> &CudaSlice<f32> {
        &self.buf
    }

    /// Device buffer, for passing to kernels as an output.
    pub fn buf_mut(&mut self) -> &mut CudaSlice<f32> {
        &mut self.buf
    }

    /// Copies back to the host as a contiguous `Tensor`.
    pub fn to_cpu(&self, gpu: &Gpu) -> Result<Tensor, DriverError> {
        let data = gpu.stream.clone_dtoh(&self.buf)?;
        Ok(Tensor::from_vec(data, &self.shape).expect("device buffer length matches shape"))
    }
}

impl Tensor {
    /// Copies to the device. Non-contiguous tensors (e.g. after `t()`) arrive in row-major order.
    pub fn to_gpu(&self, gpu: &Gpu) -> Result<GpuTensor, DriverError> {
        let host = self.clone().contiguous();
        let buf = gpu.stream.clone_htod(host.data())?;
        Ok(GpuTensor { buf, shape: host.shape().to_vec() })
    }
}
