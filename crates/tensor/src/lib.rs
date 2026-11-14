//! Your tensor library. Started in step 0, extended by every later step.
//!
//! Every `todo!()` is yours to replace. Signatures are fixed by the tests; fields are your design.

pub mod gpu;

use std::fmt;

/// Errors from building or reshaping a tensor.
#[derive(Debug, Clone, PartialEq)]
pub enum TensorError {
    /// `data.len()` didn't equal the product of the shape.
    ShapeMismatch { expected: usize, got: usize },
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        todo!("step 0: human-readable message, e.g. \"shape needs 6 elements, got 5\"")
    }
}

impl std::error::Error for TensorError {}

/// An n-dimensional `f32` array on the host: a flat buffer plus a shape and strides.
#[derive(Debug, Clone)]
pub struct Tensor {
    // step 0: your fields
}

impl Tensor {
    /// All-zero, contiguous, row-major.
    pub fn zeros(shape: &[usize]) -> Tensor {
        todo!("step 0")
    }

    /// Wraps row-major `data` with `shape`. Errors if the lengths disagree.
    pub fn from_vec(data: Vec<f32>, shape: &[usize]) -> Result<Tensor, TensorError> {
        todo!("step 0")
    }

    pub fn shape(&self) -> &[usize] {
        todo!("step 0")
    }

    /// Elements to skip in the flat buffer to move one step along each dimension.
    pub fn strides(&self) -> &[usize] {
        todo!("step 0")
    }

    /// The underlying flat buffer, in storage order (not necessarily logical order; see `t`).
    pub fn data(&self) -> &[f32] {
        todo!("step 0")
    }

    pub fn numel(&self) -> usize {
        todo!("step 0")
    }

    /// Flat-buffer position of the element at multi-index `idx`. Panics if `idx` is out of bounds.
    pub fn offset(&self, idx: &[usize]) -> usize {
        todo!("step 0")
    }

    pub fn get(&self, idx: &[usize]) -> f32 {
        todo!("step 0")
    }

    /// 2-D transpose without copying data: consumes `self`, returns a view with swapped shape and strides.
    /// Panics if the tensor isn't 2-D.
    pub fn t(self) -> Tensor {
        todo!("step 0")
    }

    /// True when strides are exactly the row-major strides for the shape.
    pub fn is_contiguous(&self) -> bool {
        todo!("step 0")
    }

    /// Same logical tensor with the buffer rewritten in row-major order. No copy if already contiguous.
    pub fn contiguous(self) -> Tensor {
        todo!("step 0")
    }
}
