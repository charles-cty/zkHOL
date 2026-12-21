use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use std::path::PathBuf;
use std::time::Instant;
use zkhol_backend::{GpuEligibilityPolicy, HardwarePlan, HeterogeneousRuntime};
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
    Holtrace,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect local CPU/SIMD/RAM/GPU hardware and 3-tier execution policy.
    HardwareInfo,

    /// Compile a HOL+ (.holp) or HOLTrace (.trace) proof into Typed Relational SSA IR and generate a STARK proof.
    Prove {
        /// Path to input `.holp` or `.trace` file.
        input: PathBuf,
        /// Output path (defaults to proof.zkhol or statement.json).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Input format override.
        #[arg(long, value_enum, default_value_t = InputFormat::Auto)]
        format: InputFormat,
        /// Adaptive RAM budget in MiB (cold segments spill to Tier-2 SSD Streaming).
        #[arg(long, default_value_t = 128)]
        ram_budget_mb: u64,
        /// Maximum proof steps per topological DAG segment.
        #[arg(long, default_value_t = 64)]
        max_segment_rows: usize,
        /// Number of FRI queries.
        #[arg(long, default_value_t = 24)]
        queries: usize,
        /// Abort before reading the source if the protocol cannot protect witnesses.
        #[arg(long)]
        require_zk: bool,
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
        #[arg(long, default_value_t = 64)]
        ram_budget_mb: u64,
    },

    /// Run CPU+AVX2 SIMD + SSD Streaming throughput & memory benchmark.
    Bench {
        /// Number of HOL+ derivation steps to synthesize and prove.
        #[arg(long, default_value_t = 128)]
        steps: usize,
        /// Fibonacci argument for verified CV coprocessor benchmark.
        #[arg(long, default_value_t = 25)]
        fib_n: u32,
        /// Adaptive RAM budget in MiB.
        #[arg(long, default_value_t = 64)]
        ram_budget_mb: u64,
        /// Max proof steps per segment (exercises recursive binary aggregation).
        #[arg(long, default_value_t = 32)]
        segment_rows: usize,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::HardwareInfo => {
            let plan = HardwarePlan::detect(&GpuEligibilityPolicy::default());
            println!("=== zkHOL 3-Tier Heterogeneous Hardware Profile ===");
            println!("{}", plan.summary());
            println!("{}", serde_json::to_string_pretty(&plan)?);
        }
        Command::Prove {
            input,
            output,
            format,
            ram_budget_mb,
            max_segment_rows,
            queries,
            require_zk,
            statement_only,
            compute,
        } => {
            anyhow::ensure!(
                !require_zk,
                "No zero-knowledge backend available; refusing to emit a transparent proof"
            );
            anyhow::ensure!(
                (1..=256).contains(&queries),
                "queries must be between 1 and 256"
            );
            eprintln!(
                "[zkHOL] Transparent v5: theory, constant instances, CV programs, inputs, results and paths are PUBLIC."
            );
            let output = output.unwrap_or_else(|| {
                PathBuf::from(if statement_only {
                    "statement.json"
                } else {
                    "proof.zkhol"
                })
            });
            anyhow::ensure!(output != input, "input and output paths must differ");
            let src = std::fs::read_to_string(&input)
                .with_context(|| format!("failed to read {}", input.display()))?;
            let effective_fmt = match format {
                InputFormat::Auto => {
                    if input.extension().and_then(|s| s.to_str()) == Some("trace") {
                        InputFormat::Holtrace
                    } else {
                        InputFormat::Holp
                    }
                }
                other => other,
            };

            let t0 = Instant::now();
            let mut kernel = HolKernel::new();
            let mut script_res = match effective_fmt {
                InputFormat::Holtrace => import_holtrace(&mut kernel, &src)?,
                InputFormat::Holp | InputFormat::Auto => execute_holp_script(&mut kernel, &src)?,
            };

            let mut compute_traces = Vec::new();
            if let Some(spec) = compute {
                let (thm_name, thm_id, trace) = run_compute_spec(&mut kernel, &spec, 1)?;
                script_res.exported_theorems.push((thm_name, thm_id));
                compute_traces.push(trace);
            }

            if statement_only {
                let statement = zkhol_ir::PublicStatement::from_kernel(
                    &kernel,
                    &compute_traces,
                    &script_res.exported_theorems,
                );
                anyhow::ensure!(statement.validate(), "invalid public theory or CV program");
                std::fs::write(&output, serde_json::to_vec_pretty(&statement)?)?;
                println!(
                    "[zkHOL] Review and pin {} independently of proof files",
                    output.display()
                );
                return Ok(());
            }
            let rt = HeterogeneousRuntime::auto(Some(ram_budget_mb))?;
            println!("[zkHOL] {}", rt.plan.summary());

            let mut ir = RelationalIrProgram::lower(
                &kernel,
                &compute_traces,
                &script_res.exported_theorems,
                max_segment_rows,
                rt.budget.clone(),
            );
            anyhow::ensure!(
                ir.verify_bus_conservation(),
                "internal error: LogUp bus conservation violated"
            );

            let t_prove = Instant::now();
            let fri_cfg = FriConfig {
                blowup: 4,
                num_queries: queries,
            };
            let proof = prove_zkhol_program(&mut ir, fri_cfg, &rt)?;
            let prove_ms = t_prove.elapsed().as_secs_f64() * 1000.0;

            let bytes = zkhol_verifier::encode(&proof)?;
            std::fs::write(&output, &bytes)
                .with_context(|| format!("failed to write {}", output.display()))?;

            let stats = rt.budget.stats();
            println!(
                "[zkHOL] Proved {} HOL+ steps ({} compute steps, {} segments) in {:.2} ms (total {:.2} ms)",
                proof.statement.total_proof_steps,
                proof.statement.total_compute_steps,
                proof.tree.num_leaves(),
                prove_ms,
                t0.elapsed().as_secs_f64() * 1000.0
            );
            println!(
                "[zkHOL] Proof written to {} ({:.2} KiB) | Peak RAM: {:.2} MiB | SSD Spilled: {:.2} MiB",
                output.display(),
                bytes.len() as f64 / 1024.0,
                stats.peak_ram_bytes as f64 / (1024.0 * 1024.0),
                stats.total_ssd_writes as f64 / (1024.0 * 1024.0),
            );
            for thm in &proof.statement.exported_theorems {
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

fn run_demo(fib_n: u32, ram_budget_mb: u64) -> Result<()> {
    let rt = HeterogeneousRuntime::auto(Some(ram_budget_mb))?;
    println!("=== zkHOL End-to-End Formal Verification Demo ===");
    println!("{}", rt.plan.summary());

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

    let mut ir = RelationalIrProgram::lower(
        &kernel,
        &[fib_trace],
        &res.exported_theorems,
        4,
        rt.budget.clone(),
    );
    anyhow::ensure!(ir.verify_bus_conservation());

    let t_p = Instant::now();
    let proof = prove_zkhol_program(&mut ir, FriConfig::default(), &rt)?;
    let prove_ms = t_p.elapsed().as_secs_f64() * 1000.0;

    let proof_bytes = zkhol_verifier::encode(&proof)?;
    let t_v = Instant::now();
    verify_zkhol_proof(&proof)?;
    let verify_ms = t_v.elapsed().as_secs_f64() * 1000.0;

    println!(
        "[STARK+LogUp] Proved in {:.2} ms | Verified in {:.2} ms | Proof size: {:.2} KiB | Segments: {}",
        prove_ms,
        verify_ms,
        proof_bytes.len() as f64 / 1024.0,
        proof.tree.num_leaves()
    );
    println!("Exported verified theorems:");
    for thm in &proof.statement.exported_theorems {
        println!("  * {}: {}", thm.name, thm.pretty);
    }
    let ax_labels: Vec<&str> = proof
        .statement
        .axioms_used
        .iter()
        .map(|a| a.label.as_str())
        .collect();
    println!("Axioms relied upon: {:?}", ax_labels);
    Ok(())
}

fn run_bench(steps: usize, fib_n: u32, ram_budget_mb: u64, segment_rows: usize) -> Result<()> {
    let rt = HeterogeneousRuntime::auto(Some(ram_budget_mb))?;
    println!("=== zkHOL Performance & Memory Benchmark ===");
    println!("{}", rt.plan.summary());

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

    let t_lower = Instant::now();
    let mut ir = RelationalIrProgram::lower(
        &kernel,
        &[fib_trace],
        &exports,
        segment_rows,
        rt.budget.clone(),
    );
    let lower_ms = t_lower.elapsed().as_secs_f64() * 1000.0;

    let t_prove = Instant::now();
    let proof = prove_zkhol_program(&mut ir, FriConfig::default(), &rt)?;
    let prove_ms = t_prove.elapsed().as_secs_f64() * 1000.0;

    let t_verify = Instant::now();
    verify_zkhol_proof(&proof)?;
    let verify_ms = t_verify.elapsed().as_secs_f64() * 1000.0;

    let bytes = zkhol_verifier::encode(&proof)?;
    let stats = rt.budget.stats();

    println!(
        "HOL+ steps: {} | Compute steps: {} | Segments: {}",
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
    println!(
        "Proof Size: {:.2} KiB | Peak RAM: {:.2} MiB / {:.0} MiB budget | SSD Spilled: {:.2} MiB",
        bytes.len() as f64 / 1024.0,
        stats.peak_ram_bytes as f64 / (1024.0 * 1024.0),
        stats.max_ram_bytes as f64 / (1024.0 * 1024.0),
        stats.total_ssd_writes as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}
