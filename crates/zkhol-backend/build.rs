#[cfg(not(feature = "cuda"))]
fn main() {}

#[cfg(feature = "cuda")]
fn main() {
    use std::{env, fs, path::PathBuf};
    use zkhol_field::poseidon2::{ROUNDS_F, ROUNDS_P, WIDTH, constants};
    println!("cargo:rerun-if-changed=../zkhol-cuda");
    println!("cargo:rerun-if-env-changed=ZKHOL_CUDA_ARCH");
    let arch = env::var("ZKHOL_CUDA_ARCH").unwrap_or_else(|_| "75".into());
    assert!(arch.parse::<u32>().is_ok());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let c = constants();
    assert_eq!((WIDTH, ROUNDS_F, ROUNDS_P), (16, 8, 13));
    let mut header = String::new();
    for (name, values) in [
        ("EXT_RC", c.ext_rc.as_flattened()),
        ("INT_RC", c.int_rc.as_slice()),
        ("DIAG", c.int_diag_m1.as_slice()),
    ] {
        header.push_str(&format!("__constant__ uint32_t {name}[] = {{"));
        for v in values {
            header.push_str(&format!("{}u,", v.0));
        }
        header.push_str("};\n");
    }
    fs::write(out.join("poseidon2_constants.cuh"), header).unwrap();
    cc::Build::new()
        .cuda(true)
        .cudart("static")
        .include(out)
        .include("../zkhol-cuda/include")
        .file("../zkhol-cuda/src/zkhol_cuda.cu")
        .flag(format!("-arch=sm_{arch}"))
        .flag("-O3")
        .compile("zkhol_cuda");
}
