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
        match self {
            TensorError::ShapeMismatch { expected, got } => {
                write!(f, "shape needs {} elements, got {}", expected, got)
            }
        }
    }
}

impl std::error::Error for TensorError {}

/// Row-major strides for `shape`: last dim 1, each earlier dim the product of the dims after it.
fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for k in (0..shape.len().saturating_sub(1)).rev() {
        strides[k] = strides[k + 1] * shape[k + 1];
    }
    strides
}

/// An n-dimensional `f32` array on the host: a flat buffer plus a shape and strides.
#[derive(Debug, Clone)]
pub struct Tensor {
    data: Vec<f32>,
    shape: Vec<usize>,
    strides: Vec<usize>,
}

impl Tensor {
    /// All-zero, contiguous, row-major.
    pub fn zeros(shape: &[usize]) -> Tensor {
        let n: usize = shape.iter().product();
        Tensor {
            data: vec![0.0; n],
            shape: shape.to_vec(),
            strides: row_major_strides(shape),
        }
    }

    /// Wraps row-major `data` with `shape`. Errors if the lengths disagree.
    pub fn from_vec(data: Vec<f32>, shape: &[usize]) -> Result<Tensor, TensorError> {
        let expected: usize = shape.iter().product();
        if data.len() != expected {
            return Err(TensorError::ShapeMismatch {
                expected,
                got: data.len(),
            });
        }
        Ok(Tensor {
            data,
            shape: shape.to_vec(),
            strides: row_major_strides(shape),
        })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Elements to skip in the flat buffer to move one step along each dimension.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// The underlying flat buffer, in storage order (not necessarily logical order; see `t`).
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Flat-buffer position of the element at multi-index `idx`. Panics if `idx` is out of bounds.
    pub fn offset(&self, idx: &[usize]) -> usize {
        assert_eq!(
            idx.len(),
            self.shape.len(),
            "index {:?} out of bounds: wrong rank for shape {:?}",
            idx,
            self.shape
        );
        let mut off = 0;
        for k in 0..idx.len() {
            assert!(
                idx[k] < self.shape[k],
                "index {:?} out of bounds for shape {:?}",
                idx,
                self.shape
            );
            off += idx[k] * self.strides[k];
        }
        off
    }

    pub fn get(&self, idx: &[usize]) -> f32 {
        self.data[self.offset(idx)]
    }

    /// 2-D transpose without copying data: consumes `self`, returns a view with swapped shape and strides.
    /// Panics if the tensor isn't 2-D.
    pub fn t(mut self) -> Tensor {
        assert_eq!(
            self.shape.len(),
            2,
            "t() needs a 2-D tensor, got shape {:?}",
            self.shape
        );
        self.shape.swap(0, 1);
        self.strides.swap(0, 1);
        self
    }

    /// True when strides are exactly the row-major strides for the shape.
    pub fn is_contiguous(&self) -> bool {
        self.strides == row_major_strides(&self.shape)
    }

    /// Same logical tensor with the buffer rewritten in row-major order. No copy if already contiguous.
    pub fn contiguous(self) -> Tensor {
        if self.is_contiguous() {
            return self;
        }
        let n = self.numel();
        let mut data = Vec::with_capacity(n);
        // Odometer over logical indices in row-major order: push the current element, then bump the
        // last index, carrying into earlier ones when a dimension rolls over.
        let mut idx = vec![0; self.shape.len()];
        for _ in 0..n {
            data.push(self.get(&idx));
            for k in (0..idx.len()).rev() {
                idx[k] += 1;
                if idx[k] < self.shape[k] {
                    break;
                }
                idx[k] = 0;
            }
        }
        Tensor {
            data,
            strides: row_major_strides(&self.shape),
            shape: self.shape,
        }
    }
}
