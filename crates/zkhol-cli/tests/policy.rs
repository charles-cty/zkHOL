use std::{
    fs,
    process::{Command, Output},
};
use tempfile::tempdir;

fn run(dir: &std::path::Path, args: &[&str], ok: bool) -> Output {
    let output = Command::new(env!("CARGO_BIN_EXE_zkhol"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    assert_eq!(
        output.status.success(),
        ok,
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

#[test]
fn pinned_verification_is_explicit_and_fails_closed() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    fs::write(
        d.join("local.holp"),
        "(axiom t \"A\" (const T bool)) (export t)",
    )
    .unwrap();
    run(
        d,
        &["prove", "local.holp", "--require-zk", "-o", "private.zkhol"],
        false,
    );
    assert!(!d.join("private.zkhol").exists());
    run(
        d,
        &[
            "prove",
            "local.holp",
            "--statement-only",
            "-o",
            "expected.json",
        ],
        true,
    );
    run(d, &["prove", "local.holp", "-o", "out.zkhol"], true);
    run(d, &["verify", "out.zkhol"], false);
    run(
        d,
        &["verify", "out.zkhol", "--statement", "expected.json"],
        false,
    );
    run(
        d,
        &[
            "verify",
            "out.zkhol",
            "--allow-axioms",
            "--statement",
            "expected.json",
        ],
        true,
    );
    run(
        d,
        &[
            "verify",
            "out.zkhol",
            "--allow-axioms",
            "--statement",
            "expected.json",
            "--require-zk",
        ],
        false,
    );
    run(
        d,
        &[
            "verify",
            "out.zkhol",
            "--allow-axioms",
            "--statement",
            "expected.json",
            "--min-queries",
            "25",
        ],
        false,
    );
    let embedded = run(
        d,
        &["verify", "out.zkhol", "--embedded", "--allow-axioms"],
        true,
    );
    assert!(String::from_utf8_lossy(&embedded.stdout).contains("CONSISTENT ONLY"));
    fs::write(d.join("local.holp"), "(refl a (const T bool)) (export a)").unwrap();
    run(
        d,
        &[
            "prove",
            "local.holp",
            "--statement-only",
            "-o",
            "expected.json",
        ],
        true,
    );
    run(
        d,
        &[
            "verify",
            "out.zkhol",
            "--allow-axioms",
            "--statement",
            "expected.json",
        ],
        false,
    );
    let mut bytes = fs::read(d.join("out.zkhol")).unwrap();
    bytes.push(42);
    assert!(zkhol_verifier::decode(&bytes).is_err());
}

#[test]
fn budget_failure_preserves_an_existing_output() {
    let d = tempdir().unwrap();
    fs::write(
        d.path().join("input.holp"),
        "(refl t (var x num)) (export t)",
    )
    .unwrap();
    fs::write(d.path().join("out.zkhol"), b"keep").unwrap();
    for cap in ["0", "18446744073709551615"] {
        let result = run(
            d.path(),
            &[
                "prove",
                "input.holp",
                "--ram-budget-mb",
                cap,
                "-o",
                "out.zkhol",
            ],
            false,
        );
        assert!(result.status.code().is_some());
        assert!(String::from_utf8_lossy(&result.stderr).contains("Error:"));
        assert_eq!(fs::read(d.path().join("out.zkhol")).unwrap(), b"keep");
    }
}
