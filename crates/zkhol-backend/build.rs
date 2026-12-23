#[cfg(feature = "cuda")]
mod generate_air;

#[cfg(not(feature = "cuda"))]
fn main() {}

#[cfg(feature = "cuda")]
fn main() {
    use std::{env, fs, path::PathBuf};
    use zkhol_field::poseidon2::{ROUNDS_F, ROUNDS_P, WIDTH, constants};
    println!("cargo:rerun-if-changed=../zkhol-cuda");
    println!("cargo:rerun-if-env-changed=ZKHOL_CUDA_ARCH");
    let arch = env::var("ZKHOL_CUDA_ARCH").unwrap_or_else(|_| "75".into());
    // Generate native code for each requested architecture. Keep PTX for
    // the lowest target so intermediate and future devices can JIT it.
    let mut targets: Vec<u32> = arch
        .split(',')
        .map(|v| {
            v.trim()
                .parse()
                .expect("ZKHOL_CUDA_ARCH must contain numeric targets separated by commas")
        })
        .collect();
    targets.sort_unstable();
    targets.dedup();
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    fs::write(out.join("air.cuh"), generate_air::generate()).unwrap();
    let c = constants();
    assert_eq!((WIDTH, ROUNDS_F, ROUNDS_P), (16, 8, 13));
    // The CUDA internal layer uses shifts for the positive powers of two.
    assert_eq!(c.int_diag_m1[0], -zkhol_field::BabyBear::TWO);
    for i in 1..WIDTH {
        assert_eq!(c.int_diag_m1[i].as_u32(), 1 << i);
    }
    let mut header = String::new();
    for (name, values) in [
        ("EXT_RC", c.ext_rc_monty.as_flattened()),
        ("INT_RC", c.int_rc_monty.as_slice()),
    ] {
        header.push_str(&format!("__constant__ uint32_t {name}[] = {{"));
        for v in values {
            header.push_str(&format!("{v}u,"));
        }
        header.push_str("};\n");
    }
    fs::write(out.join("poseidon2_constants.cuh"), header).unwrap();
    let mut build = cc::Build::new();
    for (i, sm) in targets.iter().enumerate() {
        let code = if i == 0 {
            format!("[sm_{sm},compute_{sm}]")
        } else {
            format!("sm_{sm}")
        };
        build.flag(format!("-gencode=arch=compute_{sm},code={code}"));
    }
    build
        .cuda(true)
        .debug(false)
        .cudart("static")
        .include(out)
        .include("../zkhol-cuda/include")
        .file("../zkhol-cuda/src/zkhol_cuda.cu")
        .file("../zkhol-cuda/src/air.cu")
        .flag("-diag-suppress=177")
        .flag("-O3")
        .compile("zkhol_cuda");
}
