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
    let review = run(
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
    let proof = run(d, &["prove", "local.holp", "-o", "out.zkhol"], true);
    run(d, &["verify", "out.zkhol"], false);
    let verify = run(
        d,
        &["verify", "out.zkhol", "--statement", "expected.json"],
        true,
    );
    for output in [review, proof, verify] {
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(text.contains("Axioms (1)"));
        assert!(text.contains(r#"[1] "A"  ⊢ (T :: bool)"#));
    }
    run(
        d,
        &[
            "verify",
            "out.zkhol",
            "--statement",
            "expected.json",
            "--deny-axioms",
        ],
        false,
    );
    let mut changed: serde_json::Value =
        serde_json::from_slice(&fs::read(d.join("expected.json")).unwrap()).unwrap();
    changed["axioms_used"][0]["label"] = "different".into();
    fs::write(
        d.join("changed.json"),
        serde_json::to_vec(&changed).unwrap(),
    )
    .unwrap();
    run(
        d,
        &["verify", "out.zkhol", "--statement", "changed.json"],
        false,
    );
    run(
        d,
        &[
            "verify",
            "out.zkhol",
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
            "--statement",
            "expected.json",
            "--min-queries",
            "25",
        ],
        false,
    );
    let embedded = run(d, &["verify", "out.zkhol", "--embedded"], true);
    assert!(String::from_utf8_lossy(&embedded.stdout).contains("CONSISTENT ONLY"));
    assert!(String::from_utf8_lossy(&embedded.stdout).contains("Axioms (1)"));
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
        &["verify", "out.zkhol", "--statement", "expected.json"],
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

#[test]
fn hol_light_policy_checks_axiom_statements_and_names() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    let trace = include_str!("../../../examples/hol_light_axioms.50");
    for (source, allowed) in [
        (trace.to_owned(), true),
        (trace.replace("/!ETA_AX", "/!OTHER"), false),
        ("HOLTrace 1\nb0bool\nd!p\nX!\nt!\n/!ETA_AX\n".into(), false),
    ] {
        fs::write(d.join("input.50"), source).unwrap();
        run(
            d,
            &[
                "prove",
                "input.50",
                "--statement-only",
                "-o",
                "statement.json",
            ],
            true,
        );
        run(d, &["prove", "input.50", "-o", "proof.zkhol"], true);
        let verified = run(
            d,
            &["verify", "proof.zkhol", "--statement", "statement.json"],
            true,
        );
        let text = String::from_utf8(verified.stdout).unwrap();
        assert_eq!(text.contains("!t:A->B."), allowed);
        if allowed {
            assert!(text.contains("Axioms (3)"));
            assert!(text.contains("SELECT_AX"));
            assert!(text.contains("INFINITY_AX"));
        }
        run(
            d,
            &[
                "verify",
                "proof.zkhol",
                "--statement",
                "statement.json",
                "--hol-light-axioms",
            ],
            allowed,
        );
        run(
            d,
            &["verify", "proof.zkhol", "--embedded", "--hol-light-axioms"],
            false,
        );
        run(
            d,
            &[
                "verify",
                "proof.zkhol",
                "--statement",
                "statement.json",
                "--hol-light-axioms",
                "--deny-axioms",
            ],
            false,
        );
    }
}

#[test]
fn empty_axiom_list_is_explicit() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    fs::write(d.join("empty.holp"), "(refl t (var x bool)) (export t)").unwrap();
    let proof = run(d, &["prove", "empty.holp", "-o", "empty.zkhol"], true);
    let verified = run(
        d,
        &["verify", "empty.zkhol", "--embedded", "--deny-axioms"],
        true,
    );
    for output in [proof, verified] {
        assert!(String::from_utf8_lossy(&output.stdout).contains("Axioms (0)"));
    }
}

#[test]
fn holtrace_is_checked_by_default_for_statements_and_proofs() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    let src = include_str!("../../../examples/hol_light_abs_simp.50");
    fs::write(d.join("input"), src).unwrap();
    let args = ["prove", "input", "--theorem", "TRUTH"];
    for extra in [&["--statement-only"][..], &[]] {
        let out = run(d, &[&args[..], extra].concat(), true);
        assert!(String::from_utf8_lossy(&out.stdout).contains("holtrace-verify (C)"));
    }
    run(
        d,
        &[
            "verify",
            "proof.zkhol",
            "--statement",
            "statement.json",
            "--deny-axioms",
        ],
        true,
    );
    let proof = fs::read(d.join("proof.zkhol")).unwrap();
    fs::write(d.join("input"), format!("{src}t0\n")).unwrap();
    run(d, &args, false);
    assert_eq!(fs::read(d.join("proof.zkhol")).unwrap(), proof);

    fs::write(d.join("bad.50"), "(refl t (var x bool)) (export t)").unwrap();
    run(d, &["prove", "bad.50", "--statement-only"], false);
    run(d, &["prove", "bad.50", "--format", "holtrace"], false);
    run(
        d,
        &["prove", "bad.50", "--format", "holp", "--theorem", "t"],
        false,
    );
}

#[test]
fn review_file_uses_compact_json_at_the_wire_limit() {
    let mut kernel = zkhol_hol::HolKernel::new();
    let script =
        zkhol_hol::execute_holp_script(&mut kernel, "(refl a (const T bool)) (export a)").unwrap();
    let mut statement =
        zkhol_ir::PublicStatement::from_kernel(&kernel, &[], &script.exported_theorems);
    let limit = 16 << 20;
    statement.exported_theorems[0].pretty.clear();
    let overhead = serde_json::to_vec(&statement).unwrap().len();
    statement.exported_theorems[0].pretty = "x".repeat(limit - overhead);
    let encoded = zkhol_verifier::statement_json(&statement, true).unwrap();
    assert_eq!(encoded.len(), limit);
    assert_eq!(
        serde_json::from_slice::<zkhol_ir::PublicStatement>(&encoded).unwrap(),
        statement
    );
    statement.exported_theorems[0].pretty.push('x');
    assert!(zkhol_verifier::statement_json(&statement, true).is_err());
    assert!(zkhol_verifier::statement_json(&statement, false).is_err());
}

#[test]
fn zk_profile_binds_padded_compute_tables_and_the_pinned_statement() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    fs::write(d.join("input.holp"), "(refl t (var x num)) (export t)").unwrap();
    let input = ["prove", "input.holp", "--compute", "fib:10"];
    run(d, &[&input[..], &["--statement-only"]].concat(), true);
    run(
        d,
        &[
            &input[..],
            &["--queries", "32", "--max-segment-rows", "1", "--require-zk"],
        ]
        .concat(),
        true,
    );
    let verify = [
        "verify",
        "proof.zkhol",
        "--statement",
        "statement.json",
        "--require-zk",
    ];
    run(d, &verify, true);
    run(d, &[&verify[..], &["--min-queries", "33"]].concat(), false);
    let proof = zkhol_verifier::decode(&fs::read(d.join("proof.zkhol")).unwrap()).unwrap();
    assert!(proof.fri_cfg.zero_knowledge);
    assert_eq!(proof.tree.num_leaves(), 1);
    let zkhol_zk::AggregationTree::Leaf(seg) = proof.tree else {
        panic!()
    };
    assert!(
        seg.chip_proofs
            .iter()
            .all(|cp| cp.hiding.is_some() && cp.domain_size >= 512)
    );
    assert!(
        seg.chip_proofs
            .iter()
            .any(|cp| cp.chip == zkhol_ir::ChipKind::ByteTable)
    );
}
