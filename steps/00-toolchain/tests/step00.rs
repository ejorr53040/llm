//! Given tests for step 0. Run: `cargo test -p step00 -- --nocapture`
//! Bandwidth benchmark: `cargo test -p step00 --release -- --ignored --nocapture`

use harness::{Fixtures, Tol, bench, check};
use step00::{Kernels, cpu};
use tensor::{
    Tensor, TensorError,
    gpu::{Gpu, GpuTensor},
};

fn fixtures() -> Fixtures {
    Fixtures::load(env!("CARGO_MANIFEST_DIR"), "step00")
}

fn host(f: &Fixtures, name: &str) -> Tensor {
    let (data, shape) = f.get(name);
    Tensor::from_vec(data, &shape).expect("fixture shape matches its data")
}

fn check_tensor(op: &str, got: &Tensor, f: &Fixtures, want: &str, tol: Tol) {
    let (want_data, want_shape) = f.get(want);
    assert!(got.is_contiguous(), "{op}: result must be contiguous");
    assert!(check(op, got.data(), got.shape(), &want_data, &want_shape, tol));
}

// ---------- host tensor ----------

#[test]
fn from_vec_rejects_wrong_length() {
    let err = Tensor::from_vec(vec![0.0; 5], &[2, 3]).unwrap_err();
    assert_eq!(err, TensorError::ShapeMismatch { expected: 6, got: 5 });
    println!("from_vec error message: {err}");
    assert!(!err.to_string().is_empty());
}

#[test]
fn row_major_strides_and_offsets() {
    let t = Tensor::zeros(&[2, 3, 4]);
    assert_eq!(t.shape(), &[2, 3, 4]);
    assert_eq!(t.numel(), 24);
    assert_eq!(t.strides(), &[12, 4, 1]);
    assert_eq!(t.offset(&[0, 0, 0]), 0);
    assert_eq!(t.offset(&[1, 2, 3]), 23);
    assert_eq!(t.offset(&[0, 1, 0]), 4);
    assert!(t.is_contiguous());
}

#[test]
#[should_panic(expected = "out of bounds")]
fn offset_out_of_bounds_panics() {
    Tensor::zeros(&[2, 3]).offset(&[0, 3]);
}

#[test]
fn scalar_tensor_has_one_element() {
    let t = Tensor::zeros(&[]);
    assert_eq!(t.numel(), 1);
    assert_eq!(t.offset(&[]), 0);
}

#[test]
fn transpose_is_a_view_until_made_contiguous() {
    let f = fixtures();
    let m = host(&f, "m"); // [3, 4]
    let before = m.get(&[2, 1]);
    let mt = m.t();
    assert_eq!(mt.shape(), &[4, 3]);
    assert_eq!(mt.strides(), &[1, 4]);
    assert!(!mt.is_contiguous());
    assert_eq!(mt.get(&[1, 2]), before);
    check_tensor("contiguous(m.t())", &mt.contiguous(), &f, "m_t", Tol::EXACT);
}

// ---------- CPU references ----------

#[test]
fn cpu_add() {
    let f = fixtures();
    let out = cpu::add(&host(&f, "a"), &host(&f, "b"));
    check_tensor("cpu::add", &out, &f, "add", Tol::EXACT);
}

#[test]
fn cpu_add_bias() {
    let f = fixtures();
    let out = cpu::add_bias(&host(&f, "x"), &host(&f, "bias"));
    check_tensor("cpu::add_bias", &out, &f, "add_bias", Tol::EXACT);
}

// ---------- GPU ----------

#[test]
fn gpu_round_trip() {
    let f = fixtures();
    let gpu = Gpu::new().unwrap();
    let m = host(&f, "m");
    let back = m.to_gpu(&gpu).unwrap().to_cpu(&gpu).unwrap();
    check_tensor("round trip", &back, &f, "m", Tol::EXACT);
}

#[test]
fn gpu_upload_of_transposed_view() {
    let f = fixtures();
    let gpu = Gpu::new().unwrap();
    let mt = host(&f, "m").t();
    let back = mt.to_gpu(&gpu).unwrap().to_cpu(&gpu).unwrap();
    check_tensor("upload m.t()", &back, &f, "m_t", Tol::EXACT);
}

#[test]
fn gpu_zeros() {
    let gpu = Gpu::new().unwrap();
    let z = GpuTensor::zeros(&gpu, &[7, 5]).unwrap();
    assert_eq!(z.shape(), &[7, 5]);
    assert_eq!(z.numel(), 35);
    let back = z.to_cpu(&gpu).unwrap();
    assert!(back.data().iter().all(|&v| v == 0.0));
}

#[test]
fn gpu_add() {
    let f = fixtures();
    let gpu = Gpu::new().unwrap();
    let k = Kernels::load(&gpu).unwrap();
    for (a, b, want) in [("a", "b", "add"), ("a1", "b1", "add1")] {
        let da = host(&f, a).to_gpu(&gpu).unwrap();
        let db = host(&f, b).to_gpu(&gpu).unwrap();
        let mut dout = GpuTensor::zeros(&gpu, da.shape()).unwrap();
        k.add(&gpu, &da, &db, &mut dout).unwrap();
        let out = dout.to_cpu(&gpu).unwrap();
        check_tensor(&format!("gpu add ({want})"), &out, &f, want, Tol::EXACT);
    }
}

#[test]
fn gpu_add_bias() {
    let f = fixtures();
    let gpu = Gpu::new().unwrap();
    let k = Kernels::load(&gpu).unwrap();
    for (x, bias, want) in [("x", "bias", "add_bias"), ("xw", "biasw", "add_bias_wide")] {
        let dx = host(&f, x).to_gpu(&gpu).unwrap();
        let db = host(&f, bias).to_gpu(&gpu).unwrap();
        let mut dout = GpuTensor::zeros(&gpu, dx.shape()).unwrap();
        k.add_bias(&gpu, &dx, &db, &mut dout).unwrap();
        let out = dout.to_cpu(&gpu).unwrap();
        check_tensor(&format!("gpu {want}"), &out, &f, want, Tol::EXACT);
    }
}

// ---------- stretch: bandwidth ----------

/// RTX 4080 Laptop: 192-bit bus x 18 Gbps GDDR6 = 432 GB/s theoretical.
const PEAK_GBPS: f64 = 432.0;

#[test]
#[ignore = "benchmark; run with --release -- --ignored"]
fn bench_add() {
    let gpu = Gpu::new().unwrap();
    let k = Kernels::load(&gpu).unwrap();
    let n = 1 << 26; // 64M floats, 256 MiB per tensor: far bigger than L2
    let a = Tensor::zeros(&[n]).to_gpu(&gpu).unwrap();
    let b = Tensor::zeros(&[n]).to_gpu(&gpu).unwrap();
    let mut out = GpuTensor::zeros(&gpu, &[n]).unwrap();
    bench("add 64M", 3 * n * 4, PEAK_GBPS, || {
        k.add(&gpu, &a, &b, &mut out).unwrap();
        gpu.stream().synchronize().unwrap();
    });
}
