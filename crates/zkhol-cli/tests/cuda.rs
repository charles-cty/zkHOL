#![cfg(feature = "cuda")]

use std::{fs, process::Command};

#[test]
#[ignore = "requires an active CUDA device"]
fn proof_bytes_match_with_active_cuda() {
    compare_proofs("chain.holp", &chain(512), "256", false);
    compare_proofs("chain.holp", &chain(2048), "2048", true);
    compare_proofs("chain.holp", &chain(4096), "4096", true);
    compare_proofs(
        "abs_simp.50",
        include_str!("../../../examples/hol_light_abs_simp.50"),
        "256",
        false,
    );
}

fn chain(steps: usize) -> String {
    let mut src = String::from("(refl r0 (var x num))\n");
    for i in 1..steps {
        let prev = i - 1;
        src.push_str(&format!("(trans r{i} r{prev} r{prev})\n"));
    }
    src.push_str(&format!("(export r{})\n", steps - 1));
    src
}

fn compare_proofs(input: &str, src: &str, segment_rows: &str, resident: bool) {
    let dir = tempfile::tempdir().unwrap();
    let run = |args: &[&str], cpu: bool| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_zkhol"));
        command
            .current_dir(dir.path())
            // Serialize chip tasks so a busy stream cannot mask a missing kernel.
            .env("RAYON_NUM_THREADS", "1")
            .args(args)
            .env_remove("ZKHOL_CPU_ONLY");
        if cpu {
            command.env("ZKHOL_CPU_ONLY", "1");
        }
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap()
    };
    fs::write(dir.path().join(input), src).unwrap();
    run(
        &["prove", input, "--statement-only", "-o", "expected.json"],
        true,
    );
    for (name, cpu) in [("cpu.zkhol", true), ("gpu.zkhol", false)] {
        let log = run(
            &[
                "prove",
                input,
                "--max-segment-rows",
                segment_rows,
                "-o",
                name,
            ],
            cpu,
        );
        println!("{log}");
        if input.ends_with(".50") {
            assert!(log.contains("holtrace-verify (C)"));
        }
        if cpu {
            assert!(log.contains("Tier1CpuSimd"));
        } else {
            assert!(log.contains("Tier0GpuCuda"));
            assert!(log.contains("CUDA errors: 0"));
            let mut stages = vec![
                "Fused commitments",
                "CUDA LogUp",
                "AIR",
                "Interpolation",
                "OOD",
                "DEEP",
                "FRI folds",
            ];
            if resident {
                stages.extend(["Resident folds", "Resident DEEP", "Reused trace bytes"]);
            }
            for stage in stages {
                let (_, count) = log.split_once(&format!("{stage}: ")).unwrap();
                assert!(
                    count
                        .split_whitespace()
                        .next()
                        .unwrap()
                        .parse::<u64>()
                        .unwrap()
                        > 0,
                    "{stage}"
                );
            }
        }
        run(&["verify", name, "--statement", "expected.json"], true);
    }
    let proof = |name| fs::read(dir.path().join(name)).unwrap();
    assert!(proof("cpu.zkhol") == proof("gpu.zkhol"));
}
