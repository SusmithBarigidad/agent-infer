use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_flashinfer)");
    println!("cargo:rerun-if-changed=kernels/paged_attention.cu");
    println!("cargo:rerun-if-changed=kernels/cuda_graph_ffi.cu");
    println!("cargo:rerun-if-changed=kernels/flashinfer_bridge.cu");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP");
    println!("cargo:rerun-if-env-changed=FLASHINFER_INCLUDE_DIR");

    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let nvcc = find_nvcc();
    let compute_cap = env::var("CUDA_COMPUTE_CAP").unwrap_or_else(|_| "86".to_string());
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));

    let mut objects: Vec<PathBuf> = Vec::new();

    for (src, obj_name) in [
        ("kernels/paged_attention.cu", "paged_attention.o"),
        ("kernels/cuda_graph_ffi.cu", "cuda_graph_ffi.o"),
    ] {
        let obj = out_dir.join(obj_name);
        compile_cu(&nvcc, src, &obj, &compute_cap, &[]);
        objects.push(obj);
    }

    if let Some(fi_dir) = env::var_os("FLASHINFER_INCLUDE_DIR") {
        let fi_path = PathBuf::from(&fi_dir);
        if fi_path.join("flashinfer/attention/decode.cuh").is_file() {
            let obj = out_dir.join("flashinfer_bridge.o");
            let inc_flag = format!("-I{}", fi_path.display());
            compile_cu(
                &nvcc,
                "kernels/flashinfer_bridge.cu",
                &obj,
                &compute_cap,
                &[inc_flag.as_str(), "-DFLASHINFER_ENABLE_BF16"],
            );
            objects.push(obj);
            println!("cargo:rustc-cfg=has_flashinfer");
        } else {
            println!(
                "cargo:warning=FLASHINFER_INCLUDE_DIR={} missing flashinfer/attention/decode.cuh; building without FlashInfer",
                fi_path.display()
            );
        }
    }

    let lib_path = out_dir.join("libagent_infer_cuda_kernels.a");
    if lib_path.exists() {
        let _ = std::fs::remove_file(&lib_path);
    }
    let mut ar_cmd = Command::new("ar");
    ar_cmd.arg("rcs").arg(&lib_path);
    for obj in &objects {
        ar_cmd.arg(obj);
    }
    let status = ar_cmd.status().expect("failed to invoke ar for CUDA kernels");
    assert!(status.success(), "ar failed archiving CUDA kernels");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    if let Some(cuda_lib) = find_cuda_lib_dir(&nvcc) {
        println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    }
    println!("cargo:rustc-link-lib=static=agent_infer_cuda_kernels");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=stdc++");
}

fn compile_cu(nvcc: &Path, src: &str, obj: &Path, compute_cap: &str, extra_flags: &[&str]) {
    let mut cmd = Command::new(nvcc);
    cmd.arg("-O3")
        .arg("--use_fast_math")
        .arg("--expt-relaxed-constexpr")
        .arg("-std=c++17")
        .arg(format!("-arch=sm_{compute_cap}"))
        .arg("-Xcompiler")
        .arg("-fPIC");
    for flag in extra_flags {
        cmd.arg(flag);
    }
    cmd.arg("-c").arg(src).arg("-o").arg(obj);
    let out = cmd.output().expect("failed to execute nvcc");
    if !out.status.success() {
        panic!(
            "nvcc failed compiling {src}:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn find_nvcc() -> PathBuf {
    for var in ["CUDA_HOME", "CUDA_PATH", "CUDA_ROOT", "CUDA_TOOLKIT_ROOT_DIR"] {
        if let Some(val) = env::var_os(var) {
            let candidate = PathBuf::from(val).join("bin").join("nvcc");
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    for fixed in [
        "/usr/local/cuda-12.8/bin/nvcc",
        "/usr/local/cuda/bin/nvcc",
    ] {
        let p = Path::new(fixed);
        if p.is_file() {
            return p.to_path_buf();
        }
    }
    PathBuf::from("nvcc")
}

fn find_cuda_lib_dir(nvcc: &Path) -> Option<PathBuf> {
    if let Some(bin_dir) = nvcc.parent() {
        if let Some(root) = bin_dir.parent() {
            let lib64 = root.join("lib64");
            if lib64.is_dir() {
                return Some(lib64);
            }
            let lib = root.join("lib");
            if lib.is_dir() {
                return Some(lib);
            }
        }
    }
    for fixed in ["/usr/local/cuda/lib64", "/usr/local/cuda-12.8/lib64"] {
        let p = Path::new(fixed);
        if p.is_dir() {
            return Some(p.to_path_buf());
        }
    }
    None
}
