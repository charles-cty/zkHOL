#![cfg(feature = "cuda")]

use std::{fs, process::Command};

#[test]
#[ignore = "requires an eligible CUDA device"]
fn proof_bytes_match_with_active_cuda() {
    let dir = tempfile::tempdir().unwrap();
    let run = |args: &[&str], cpu: bool| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_zkhol"));
        command
            .current_dir(dir.path())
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
    let mut src = String::from("(refl r0 (var x num))\n");
    for i in 1..512 {
        let prev = i - 1;
        src.push_str(&format!("(trans r{i} r{prev} r{prev})\n"));
    }
    src.push_str("(export r511)\n");
    fs::write(dir.path().join("chain.holp"), src).unwrap();
    run(
        &[
            "prove",
            "chain.holp",
            "--statement-only",
            "-o",
            "expected.json",
        ],
        true,
    );
    for (name, cpu) in [("cpu.zkhol", true), ("gpu.zkhol", false)] {
        let log = run(
            &[
                "prove",
                "chain.holp",
                "--max-segment-rows",
                "256",
                "-o",
                name,
            ],
            cpu,
        );
        println!("{log}");
        if cpu {
            assert!(log.contains("Tier1CpuSimd"));
        } else {
            assert!(log.contains("Tier0GpuCuda"));
            assert!(log.contains("CUDA errors: 0"));
            assert!(log.contains("Fused commitments: ") && !log.contains("Fused commitments: 0"));
        }
        run(&["verify", name, "--statement", "expected.json"], true);
    }
    let proof = |name| fs::read(dir.path().join(name)).unwrap();
    assert!(proof("cpu.zkhol") == proof("gpu.zkhol"));
}
