#[cfg(not(feature = "frontend"))]
fn main() {}

#[cfg(feature = "frontend")]
fn main() {
    use std::{env, path::PathBuf};

    println!("cargo:rerun-if-changed=holtrace");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let cc = cc::Build::new().opt_level(3).debug(false).get_compiler();
    for tool in ["verify", "prune"] {
        let mut cmd = cc.to_command();
        let exe = out.join(format!("holtrace-{tool}.exe"));
        if cc.is_like_msvc() {
            cmd.arg("/std:c17")
                .arg(format!("/Fe:{}", exe.display()))
                .arg(format!("/Fo:{}\\", out.display()));
        } else {
            cmd.args(["-std=c17", "-fwrapv", "-o"]).arg(exe);
        }
        cmd.arg(format!("holtrace/holtrace-{tool}.c"))
            .arg("holtrace/io.c");
        if env::var_os("CARGO_CFG_UNIX").is_some() {
            cmd.arg("holtrace/maybesandbox.c");
        }
        assert!(
            cmd.status().expect("run C compiler").success(),
            "failed to build holtrace-{tool}"
        );
    }
}
