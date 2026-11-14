//! Build-script helper: compiles every `kernels/*.cu` in the calling crate to PTX in `OUT_DIR`.
//!
//! Load the result with `include_str!(concat!(env!("OUT_DIR"), "/<name>.ptx"))`.
//! Override the target with `CUDA_ARCH=sm_XX` (default `sm_89`, RTX 40-series).

use std::{env, fs, path::PathBuf, process::Command};

pub fn compile_kernels() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR is set by cargo"));
    let arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_89".into());
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    println!("cargo:rerun-if-changed=kernels");

    for entry in fs::read_dir("kernels").expect("crate has a kernels/ directory") {
        let src = entry.expect("readable kernels/ entry").path();
        if src.extension().and_then(|e| e.to_str()) != Some("cu") {
            continue;
        }
        println!("cargo:rerun-if-changed={}", src.display());
        let ptx = out_dir.join(src.with_extension("ptx").file_name().expect("file name"));
        let status = Command::new("nvcc")
            .args(["-ptx", &format!("-arch={arch}"), "-O3", "-lineinfo", "-o"])
            .arg(&ptx)
            .arg(&src)
            .status()
            .expect("failed to run nvcc; is /opt/cuda/bin on PATH?");
        assert!(status.success(), "nvcc failed on {}", src.display());
    }
}
