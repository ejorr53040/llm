//! Device side: a CUDA context + stream, and tensors that live in GPU memory.
//!
//! Kernels are not loaded here. Each step loads its own PTX module (see the step's `Kernels`),
//! so swapping CUDA C for Rust-CUDA later only touches the steps' kernel files.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DriverError};

use crate::Tensor;

/// One GPU: a context and the stream all work is queued on.
pub struct Gpu {
    // step 0: your fields
}

impl Gpu {
    /// Opens device 0.
    pub fn new() -> Result<Gpu, DriverError> {
        todo!("step 0")
    }

    pub fn ctx(&self) -> &Arc<CudaContext> {
        todo!("step 0")
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        todo!("step 0")
    }
}

/// A contiguous, row-major tensor in device memory.
pub struct GpuTensor {
    // step 0: your fields
}

impl GpuTensor {
    /// Allocates a zero-filled device tensor.
    pub fn zeros(gpu: &Gpu, shape: &[usize]) -> Result<GpuTensor, DriverError> {
        todo!("step 0")
    }

    pub fn shape(&self) -> &[usize] {
        todo!("step 0")
    }

    pub fn numel(&self) -> usize {
        todo!("step 0")
    }

    /// Device buffer, for passing to kernels as an input.
    pub fn buf(&self) -> &CudaSlice<f32> {
        todo!("step 0")
    }

    /// Device buffer, for passing to kernels as an output.
    pub fn buf_mut(&mut self) -> &mut CudaSlice<f32> {
        todo!("step 0")
    }

    /// Copies back to the host as a contiguous `Tensor`.
    pub fn to_cpu(&self, gpu: &Gpu) -> Result<Tensor, DriverError> {
        todo!("step 0")
    }
}

impl Tensor {
    /// Copies to the device. Non-contiguous tensors (e.g. after `t()`) arrive in row-major order.
    pub fn to_gpu(&self, gpu: &Gpu) -> Result<GpuTensor, DriverError> {
        todo!("step 0")
    }
}
