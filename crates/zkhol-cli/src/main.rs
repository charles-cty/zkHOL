use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use std::path::PathBuf;
use std::time::Instant;
use zkhol_backend::HeterogeneousRuntime;
#[cfg(not(feature = "cuda"))]
use zkhol_backend::{GpuEligibilityPolicy, HardwarePlan};
use zkhol_compute::{CvProgram, eval_and_bridge_to_hol};
use zkhol_hol::{HolKernel, execute_holp_script, import_holtrace};
use zkhol_ir::RelationalIrProgram;
use zkhol_zk::{FriConfig, prove_zkhol_program, verify_zkhol_proof};

#[derive(Parser)]
#[command(
    name = "zkhol",
    version,
    about = "zkHOL — transparent STARK proofs for HOL+"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum InputFormat {
    Auto,
    Holp,
    /// HOLTrace 1 (.50).
    Holtrace,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect local CPU/SIMD/RAM/GPU hardware and 3-tier execution policy.
    HardwareInfo,

    /// Prove a HOL+ script or a HOLTrace 1 file.
    Prove {
        /// Path to a `.holp` or `.50` file.
        input: PathBuf,
        /// Output path (defaults to proof.zkhol or statement.json).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Input format override.
        #[arg(long, value_enum, default_value_t = InputFormat::Auto)]
        format: InputFormat,
        /// Prove a named HOLTrace 1 theorem and its dependencies. Repeat for more theorems.
        #[arg(long = "theorem", value_name = "NAME")]
        theorems: Vec<String>,
        /// Process RAM target in MiB. Defaults to detected safe headroom.
        #[arg(long)]
        ram_budget_mb: Option<u64>,
        /// Maximum proof steps per lowering segment.
        #[arg(long, default_value_t = 1 << 25)]
        max_segment_rows: usize,
        /// Number of FRI queries.
        #[arg(long, default_value_t = 24)]
        queries: usize,
        /// Hide the private trace. Table bounds, step counts and CV paths stay public.
        #[arg(long, conflicts_with = "statement_only")]
        require_zk: bool,
        /// Prove independent rule segments and publish one recursive root.
        #[arg(long, conflicts_with = "statement_only")]
        recursive: bool,
        /// Write a reviewable JSON statement to -o instead of generating a proof.
        #[arg(long)]
        statement_only: bool,
        /// Optional verified CV coprocessor computation to attach (e.g. `fib:15`, `fact:10`, `gcd:1071,462`).
        #[arg(long)]
        compute: Option<String>,
    },

    /// Verify with a pinned statement, or explicitly check embedded consistency.
    Verify(zkhol_verifier::VerifyArgs),

    /// Run an end-to-end showcase (Isabelle/HOL typeclasses + overloading + CV compute coprocessor + segmented STARK).
    Demo {
        #[arg(long, default_value_t = 20)]
        fib_n: u32,
        #[arg(long)]
        ram_budget_mb: Option<u64>,
    },

    /// Run prover throughput & memory benchmark.
    Bench {
        /// Number of HOL+ derivation steps to synthesize and prove.
        #[arg(long, default_value_t = 128)]
        steps: usize,
        /// Fibonacci argument for verified CV coprocessor benchmark.
        #[arg(long, default_value_t = 25)]
        fib_n: u32,
        /// Process RAM target in MiB. Defaults to detected safe headroom.
        #[arg(long)]
        ram_budget_mb: Option<u64>,
        /// Maximum proof steps per lowering segment.
        #[arg(long, default_value_t = 1 << 25)]
        segment_rows: usize,
    },
}

fn runtime(requested: Option<u64>) -> Result<HeterogeneousRuntime> {
    let rt = HeterogeneousRuntime::auto(requested)?;
    report_runtime(&rt, requested);
    Ok(rt)
}

fn report_runtime(rt: &HeterogeneousRuntime, requested: Option<u64>) {
    println!(
        "[zkHOL] {} | Requested {} | Effective target {} MiB",
        rt.plan.summary(),
        requested
            .map(|x| format!("{x} MiB"))
            .unwrap_or_else(|| "auto".into()),
        rt.budget.max_ram_bytes() >> 20
    );
}

fn memory_report(rt: &HeterogeneousRuntime) {
    let stats = rt.budget.stats();
    let mib = |v: u64| v as f64 / 1048576.;
    if stats.max_vram_bytes != 0 {
        let gpu = rt.backend.gpu_stats();
        println!(
            "CUDA batches: {} | Fused commitments: {} | CUDA errors: {} | VRAM pool: {:.2} / {:.2} MiB",
            gpu.batches,
            gpu.encodings,
            gpu.failures,
            mib(stats.live_vram_bytes),
            mib(stats.max_vram_bytes)
        );
        println!(
            "CUDA LogUp: {} | AIR: {} | Interpolation: {} | OOD: {} | DEEP: {} | FRI folds: {} | Resident folds: {} | Resident quotients: {} | Resident DEEP: {} | Reused trace bytes: {}",
            gpu.logup,
            gpu.air,
            gpu.interpolations,
            gpu.evaluations,
            gpu.deep,
            gpu.folds,
            gpu.resident_folds,
            gpu.resident_quotients,
            gpu.resident_deep,
            gpu.trace_reused_bytes
        );
    }
    println!(
        "Peak RSS: {:.2} MiB | Peak tables: {:.2} MiB | Peak planned: {:.2} MiB | SSD writes: {:.2} MiB | SSD reads: {:.2} MiB",
        mib(stats.peak_rss_bytes),
        mib(stats.peak_ram_bytes),
        mib(stats.peak_committed_bytes),
        mib(stats.total_ssd_writes),
        mib(stats.total_ssd_reads)
    );
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::HardwareInfo => {
            #[cfg(feature = "cuda")]
            let plan = HeterogeneousRuntime::auto(None)?.plan;
            #[cfg(not(feature = "cuda"))]
            let plan = HardwarePlan::detect(&GpuEligibilityPolicy::default());
            println!("=== zkHOL 3-Tier Heterogeneous Hardware Profile ===");
            println!("{}", plan.summary());
            println!("{}", serde_json::to_string_pretty(&plan)?);
        }
        Command::Prove {
            input,
            output,
            format,
            theorems,
            ram_budget_mb,
            max_segment_rows,
            queries,
            require_zk,
            recursive,
            statement_only,
            compute,
        } => {
            anyhow::ensure!(
                (1..=256).contains(&queries),
                "queries must be between 1 and 256"
            );
            if require_zk {
                eprintln!(
                    "[zkHOL] ZK profile | Table bounds, step counts, declarations and CV paths are public. Protocol pending independent review."
                );
            } else if !statement_only {
                eprintln!("[zkHOL] Public proof | Trace openings can disclose witness data.");
            }
            let output = output.unwrap_or_else(|| {
                PathBuf::from(if statement_only {
                    "statement.json"
                } else {
                    "proof.zkhol"
                })
            });
            anyhow::ensure!(output != input, "input and output paths must differ");
            let setup = Instant::now();
            let load = || -> Result<_> {
                let src = std::fs::read_to_string(&input)
                    .with_context(|| format!("failed to read {}", input.display()))?;
                let holtrace = match format {
                    InputFormat::Auto => {
                        input.extension().is_some_and(|ext| ext == "50")
                            || src.starts_with("HOLTrace ")
                    }
                    InputFormat::Holtrace => true,
                    InputFormat::Holp => false,
                };
                let t0 = Instant::now();
                let mut kernel = HolKernel::new();
                let script_res = if holtrace {
                    let res = import_holtrace(&mut kernel, &src, &theorems)?;
                    println!(
                        "[zkHOL] HOLTrace 1 checked by holtrace-verify (C) | {} exported theorems",
                        res.exported_theorems.len()
                    );
                    res
                } else {
                    anyhow::ensure!(theorems.is_empty(), "--theorem requires HOLTrace 1 input");
                    execute_holp_script(&mut kernel, &src)?
                };

                drop(src);
                Ok((kernel, script_res, t0, Instant::now()))
            };
            let (rt, input_result) = {
                let bytes = std::fs::metadata(&input)
                    .map_or(0, |m| m.len())
                    .saturating_mul(24)
                    .saturating_add(256 << 10);
                let (rt, result) = HeterogeneousRuntime::with_input(ram_budget_mb, bytes, load)?;
                report_runtime(&rt, ram_budget_mb);
                (rt, result)
            };
            let (mut kernel, mut script_res, t0, imported) = input_result?;
            let compute_start = Instant::now();
            if std::env::var_os("ZKHOL_PROFILE").is_some() {
                eprintln!(
                    "[zkHOL] Setup and import {:.2} ms | Runtime wait {:.2} ms",
                    (compute_start - setup).as_secs_f64() * 1000.0,
                    (compute_start - imported).as_secs_f64() * 1000.0
                );
            }
            let mut compute_traces = Vec::new();
            if let Some(spec) = compute {
                let (thm_name, thm_id, trace) = run_compute_spec(&mut kernel, &spec, 1)?;
                script_res.exported_theorems.push((thm_name, thm_id));
                compute_traces.push(trace);
            }

            if std::env::var_os("ZKHOL_PROFILE").is_some() {
                eprintln!(
                    "[witness] steps={} terms={} maps={} substitutions={} hypothesis_ops={}",
                    kernel.steps().len(),
                    kernel.terms.dag.len(),
                    kernel.terms.inst_maps().len(),
                    kernel.terms.subst_witnesses().len(),
                    kernel.hyps.ops.len()
                );
            }
            let lowering = Instant::now();
            let fri_cfg = FriConfig {
                blowup: 4,
                num_queries: queries,
                zero_knowledge: require_zk,
            };
            let cap = if statement_only {
                anyhow::ensure!(max_segment_rows > 0, "invalid segment limit");
                max_segment_rows.min(zkhol_ir::PublicStatement::MAX_TABLE_ROWS)
            } else if recursive {
                zkhol_zk::schedule::recursive_segment_rows(
                    kernel.steps().len(),
                    max_segment_rows,
                    &fri_cfg,
                    &rt.budget,
                )?
            } else {
                zkhol_zk::schedule::segment_rows(
                    kernel.steps().len(),
                    max_segment_rows,
                    &fri_cfg,
                    &rt.budget,
                )?
            };
            let mut ir = RelationalIrProgram::try_lower(
                &kernel,
                &compute_traces,
                &script_res.exported_theorems,
                cap,
                rt.budget.clone(),
                Some(&rt.ssd),
            )?;
            drop(kernel);
            drop(compute_traces);
            if statement_only {
                let statement = ir.statement;
                anyhow::ensure!(statement.validate(), "invalid public theory or CV program");
                std::fs::write(&output, zkhol_verifier::statement_json(&statement, true)?)?;
                zkhol_verifier::print_axioms(&statement.axioms_used);
                println!(
                    "[zkHOL] Review and pin {} independently of proof files",
                    output.display()
                );
                return Ok(());
            }

            // The prover checks the global lookup balance with the transcript
            // challenges. A separate diagnostic pass would read every table twice.
            let t_prove = Instant::now();
            enum Artifact {
                Direct(Box<zkhol_zk::ZkHolProof>),
                Recursive(Box<(zkhol_ir::PublicStatement, zkhol_zk::RecursiveProof)>),
            }
            let domains = ir.segments.len();
            let artifact = if recursive {
                let key = zkhol_zk::RecursiveKey::for_prover(&ir.statement, &fri_cfg, cap, &rt)?;
                Artifact::Recursive(Box::new((ir.statement.clone(), key.prove(ir, &rt)?)))
            } else {
                let proof = prove_zkhol_program(&mut ir, fri_cfg.clone(), &rt)?;
                drop(ir);
                Artifact::Direct(Box::new(proof))
            };
            let proved = Instant::now();
            let prove_ms = (proved - t_prove).as_secs_f64() * 1000.0;

            let dir = output
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| std::path::Path::new("."));
            let serialize = Instant::now();
            let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
            let writer = std::io::BufWriter::new(tmp.as_file_mut());
            let (statement, bytes) = match &artifact {
                Artifact::Direct(proof) => (
                    &proof.statement,
                    zkhol_verifier::encode_into(proof, writer)?,
                ),
                Artifact::Recursive(pair) => (
                    &pair.0,
                    zkhol_verifier::encode_recursive_into(&pair.0, &fri_cfg, cap, &pair.1, writer)?,
                ),
            };
            tmp.persist(&output)
                .with_context(|| format!("failed to write {}", output.display()))?;
            if std::env::var_os("ZKHOL_PROFILE").is_some() {
                eprintln!(
                    "[zkHOL] Serialize and persist {:.2} ms",
                    serialize.elapsed().as_secs_f64() * 1000.0
                );
                eprintln!(
                    "[zkHOL] Import {:.2} ms | Compute witness {:.2} ms | Lowering {:.2} ms | Prove {:.2} ms | Finalize {:.2} ms",
                    (imported - t0).as_secs_f64() * 1000.0,
                    (lowering - compute_start).as_secs_f64() * 1000.0,
                    (t_prove - lowering).as_secs_f64() * 1000.0,
                    prove_ms,
                    proved.elapsed().as_secs_f64() * 1000.0,
                );
            }
            memory_report(&rt);
            println!(
                "[zkHOL] Proved {} HOL+ steps ({} compute steps, lowering segments: {}) in {:.2} ms (total {:.2} ms)",
                statement.total_proof_steps,
                statement.total_compute_steps,
                domains,
                prove_ms,
                t0.elapsed().as_secs_f64() * 1000.0
            );
            println!(
                "[zkHOL] Proof written to {} ({:.2} KiB)",
                output.display(),
                bytes as f64 / 1024.
            );
            zkhol_verifier::print_axioms(&statement.axioms_used);
            for thm in &statement.exported_theorems {
                println!("  Exported theorem [{}]: {}", thm.name, thm.pretty);
            }
        }
        Command::Verify(args) => args.run()?,
        Command::Demo {
            fib_n,
            ram_budget_mb,
        } => {
            run_demo(fib_n, ram_budget_mb)?;
        }
        Command::Bench {
            steps,
            fib_n,
            ram_budget_mb,
            segment_rows,
        } => {
            run_bench(steps, fib_n, ram_budget_mb, segment_rows)?;
        }
    }
    Ok(())
}

fn run_compute_spec(
    kernel: &mut HolKernel,
    spec: &str,
    trace_id: u32,
) -> Result<(String, zkhol_hol::ThmId, zkhol_compute::ComputeTrace)> {
    let (fname, args_str) = spec
        .split_once(':')
        .context("compute spec must be `<fn>:<arg0>[,<arg1>]`, e.g. `fib:20`")?;
    let args: Vec<u32> = args_str
        .split(',')
        .map(|s| s.trim().parse::<u32>())
        .collect::<std::result::Result<_, _>>()
        .context("invalid integer argument in --compute")?;

    let (prog, fn_id) = match fname {
        "fib" => CvProgram::with_fib(),
        "fact" => CvProgram::with_fact(),
        "gcd" => CvProgram::with_gcd(),
        other => anyhow::bail!("unknown built-in CV function '{other}' (use fib, fact, or gcd)"),
    };
    let (thm_id, trace) = eval_and_bridge_to_hol(kernel, &prog, fn_id, &args, trace_id)?;
    Ok((format!("{fname}_{args_str}"), thm_id, trace))
}

fn run_demo(fib_n: u32, ram_budget_mb: Option<u64>) -> Result<()> {
    let rt = runtime(ram_budget_mb)?;
    println!("=== zkHOL End-to-End Formal Verification Demo ===");

    let script = r#"
        ; Isabelle/HOL-style typeclass hierarchy & arities
        (class semigroup)
        (class monoid semigroup)
        (arity num monoid ())
        (arity list monoid (monoid))

        ; Ad-hoc orthogonal overloading (checked via arXiv:2002.10212!)
        (overload_const zero_el 'A)
        (overload_def z_num zero_el num (const 0 num))
        (overload_def z_bool zero_el bool (const F bool))

        ; Polymorphic proof over sort `monoid`, instantiated to `num list`
        (refl r_poly (var x 'A::monoid))
        (inst_type r_numlist ((A monoid (list num))) r_poly)
        (abs r_abs x (list num) r_numlist)

        ; Beta-reduction & congruence chain
        (beta r_beta (app (lam y num (var y num)) (const 0 num)))
        (refl r_zero (const 0 num))
        (trans r_chain r_beta r_zero)

        (export r_abs)
        (export r_chain)
    "#;

    let mut kernel = HolKernel::new();
    let mut res = execute_holp_script(&mut kernel, script)?;

    // Verified CV coprocessor evaluation: fib(fib_n)
    let (fib_prog, fib_id) = CvProgram::with_fib();
    let (fib_thm, fib_trace) = eval_and_bridge_to_hol(&mut kernel, &fib_prog, fib_id, &[fib_n], 1)?;
    println!(
        "[Coprocessor] Verified CV computation: fib({fib_n}) = {} ({} trace steps)",
        fib_trace.output,
        fib_trace.rows.len()
    );
    res.exported_theorems
        .push((format!("fib_{fib_n}"), fib_thm));

    let mut ir = RelationalIrProgram::try_lower(
        &kernel,
        &[fib_trace],
        &res.exported_theorems,
        4,
        rt.budget.clone(),
        Some(&rt.ssd),
    )?;
    drop(kernel);

    let t_p = Instant::now();
    let proof = prove_zkhol_program(&mut ir, FriConfig::default(), &rt)?;
    let prove_ms = t_p.elapsed().as_secs_f64() * 1000.0;

    drop(ir);
    let proof_bytes = zkhol_verifier::encode_into(&proof, std::io::sink())?;
    memory_report(&rt);
    let t_v = Instant::now();
    verify_zkhol_proof(&proof)?;
    let verify_ms = t_v.elapsed().as_secs_f64() * 1000.0;

    println!(
        "[STARK+LogUp] Proved in {:.2} ms | Verified in {:.2} ms | Proof size: {:.2} KiB | Proof domains: {}",
        prove_ms,
        verify_ms,
        proof_bytes as f64 / 1024.0,
        proof.tree.num_leaves()
    );
    zkhol_verifier::print_axioms(&proof.statement.axioms_used);
    println!("Exported verified theorems:");
    for thm in &proof.statement.exported_theorems {
        println!("  * {}: {}", thm.name, thm.pretty);
    }
    Ok(())
}

fn run_bench(
    steps: usize,
    fib_n: u32,
    ram_budget_mb: Option<u64>,
    segment_rows: usize,
) -> Result<()> {
    let rt = runtime(ram_budget_mb)?;
    println!("=== zkHOL Performance & Memory Benchmark ===");

    anyhow::ensure!(
        (1..(1 << 26) - 1).contains(&steps),
        "invalid HOL benchmark step count"
    );
    let _input = rt
        .budget
        .try_reserve((steps as u64).saturating_mul(256), "synthetic HOL input")?;
    let mut kernel = HolKernel::new();
    let ty_num = kernel.types.ty_num;
    let x = kernel.terms.mk_fvar("x", ty_num);
    let mut cur = kernel.rule_refl(x)?;
    for _ in 1..steps {
        cur = kernel.rule_trans(cur, cur)?;
    }

    let (fib_prog, fib_id) = CvProgram::with_fib();
    let (fib_thm, fib_trace) = eval_and_bridge_to_hol(&mut kernel, &fib_prog, fib_id, &[fib_n], 1)?;

    let exports = vec![
        ("chain_thm".to_string(), cur),
        (format!("fib_{fib_n}"), fib_thm),
    ];

    drop(_input);
    let segment_rows = zkhol_zk::schedule::segment_rows(
        kernel.steps().len(),
        segment_rows,
        &FriConfig::default(),
        &rt.budget,
    )?;
    let t_lower = Instant::now();
    let mut ir = RelationalIrProgram::try_lower(
        &kernel,
        &[fib_trace],
        &exports,
        segment_rows,
        rt.budget.clone(),
        Some(&rt.ssd),
    )?;
    drop(kernel);
    let lowering_segments = ir.segments.len();
    let lower_ms = t_lower.elapsed().as_secs_f64() * 1000.0;

    let t_prove = Instant::now();
    let proof = prove_zkhol_program(&mut ir, FriConfig::default(), &rt)?;
    let prove_ms = t_prove.elapsed().as_secs_f64() * 1000.0;

    let t_verify = Instant::now();
    verify_zkhol_proof(&proof)?;
    let verify_ms = t_verify.elapsed().as_secs_f64() * 1000.0;

    drop(ir);
    let bytes = zkhol_verifier::encode_into(&proof, std::io::sink())?;

    println!(
        "HOL+ steps: {} | Compute steps: {} | Proof domains: {} | Segments: {lowering_segments}",
        proof.statement.total_proof_steps,
        proof.statement.total_compute_steps,
        proof.tree.num_leaves()
    );
    println!(
        "IR Lower: {:.2} ms | Prove: {:.2} ms ({:.0} steps/sec) | Verify: {:.2} ms",
        lower_ms,
        prove_ms,
        (proof.statement.total_proof_steps + proof.statement.total_compute_steps) as f64
            / (prove_ms / 1000.0),
        verify_ms
    );
    println!("Proof Size: {:.2} KiB", bytes as f64 / 1024.);
    memory_report(&rt);
    Ok(())
}
