//! v5 transparent wire format and application policy. The verifier-only build
//! has no compute backend, GPU probe, witness builder or STARK prover entry point.
use anyhow::{Context, Result, ensure};
use bincode::Options;
use clap::Args;
use std::{
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};
use zkhol_field::Digest;
use zkhol_ir::PublicStatement;
use zkhol_zk::{
    AggregationTree, FriConfig, SegmentProof, ZkHolProof, recursion::fold_aggregation_tree,
    verify_zkhol_proof, verify_zkhol_proof_against,
};

mod axioms;
mod hol_light;
pub use axioms::print_axioms;

const MAGIC: &[u8] = b"zkHOL\x05TRANSPARENT\0";
const MAX_FILE: usize = 256 << 20;
const MAX_STATEMENT: usize = 16 << 20;

fn read(path: &Path, max: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)
        .with_context(|| format!("opening {}", path.display()))?
        .take(max as u64 + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= max,
        "file exceeds size limit: {}",
        path.display()
    );
    Ok(bytes)
}

fn codec() -> impl Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_limit(MAX_FILE as u64)
        .reject_trailing_bytes()
}

fn flatten<'a>(node: &'a AggregationTree, out: &mut Vec<&'a SegmentProof>) {
    match node {
        AggregationTree::Leaf(seg) => out.push(seg),
        AggregationTree::Branch { left, right, .. } => {
            flatten(left, out);
            flatten(right, out);
        }
    }
}

/// The recursion-limited JSON section contains the only recursive data. The
/// binary tail is a list of bounded-depth segments, not a recursive tree.
pub fn encode(proof: &ZkHolProof) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    encode_into(proof, &mut out)?;
    Ok(out)
}

// Stop writing as soon as either representation exceeds the v5 limit.
// Large expanded terms can use more space for indentation than for data.
#[derive(Default)]
struct StatementBuffer(Vec<u8>);

impl std::io::Write for StatementBuffer {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > MAX_STATEMENT - self.0.len() {
            return Err(std::io::ErrorKind::FileTooLarge.into());
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Produce JSON that the independent v5 reader can load. Prefer indentation
/// for review files. Proofs always use the compact representation.
pub fn statement_json(statement: &PublicStatement, pretty: bool) -> Result<Vec<u8>> {
    let mut out = StatementBuffer::default();
    if pretty && let Err(err) = serde_json::to_writer_pretty(&mut out, statement) {
        if err.io_error_kind() != Some(std::io::ErrorKind::FileTooLarge) {
            return Err(err.into());
        }
        out.0.clear();
    }
    if out.0.is_empty() {
        serde_json::to_writer(&mut out, statement)
            .context("cannot encode statement within the v5 size limit")?;
    }
    serde_json::from_slice::<PublicStatement>(&out.0)
        .context("statement exceeds v5 nesting limit")?;
    Ok(out.0)
}

/// Stream the binary tail without keeping a second proof in memory.
pub fn encode_into(proof: &ZkHolProof, mut out: impl std::io::Write) -> Result<usize> {
    let statement = statement_json(&proof.statement, false)?;
    let mut leaves = Vec::new();
    flatten(&proof.tree, &mut leaves);
    let body = (&proof.fri_cfg, proof.root_digest, leaves);
    let header = MAGIC.len() + 4 + statement.len();
    let size = codec().serialized_size(&body)? as usize;
    ensure!(size <= MAX_FILE - header, "proof exceeds v5 size limit");
    out.write_all(MAGIC)?;
    out.write_all(&(statement.len() as u32).to_le_bytes())?;
    out.write_all(&statement)?;
    codec().serialize_into(&mut out, &body)?;
    out.flush()?;
    Ok(header + size)
}

pub fn decode(bytes: &[u8]) -> Result<ZkHolProof> {
    ensure!(bytes.len() <= MAX_FILE, "proof too large");
    let bytes = bytes
        .strip_prefix(MAGIC)
        .context("expected a v5 transparent proof; regenerate legacy artifacts")?;
    let (size, bytes) = bytes
        .split_first_chunk::<4>()
        .context("missing statement size")?;
    let len = u32::from_le_bytes(*size) as usize;
    ensure!(
        len <= MAX_STATEMENT && len <= bytes.len(),
        "invalid statement length"
    );
    let (json, tail) = bytes.split_at(len);
    let statement = serde_json::from_slice(json)?;
    let (fri_cfg, root_digest, leaves): (FriConfig, Digest, Vec<Box<SegmentProof>>) =
        codec().deserialize(tail)?;
    let tree = fold_aggregation_tree(leaves.into_iter().map(AggregationTree::Leaf).collect())?;
    Ok(ZkHolProof {
        statement,
        fri_cfg,
        tree,
        root_digest,
    })
}

#[derive(Clone, Debug, Args)]
pub struct VerifyArgs {
    /// v5 transparent artifact.
    pub proof: PathBuf,
    /// Exact statement generated from an independently trusted source.
    #[arg(
        long,
        required_unless_present = "embedded",
        conflicts_with = "embedded"
    )]
    pub statement: Option<PathBuf>,
    /// Consistency check only: do not approve the embedded theory or theorem.
    #[arg(long)]
    pub embedded: bool,
    /// Require an empty axiom list.
    #[arg(long, conflicts_with_all = ["allow_axioms", "hol_light_axioms"])]
    pub deny_axioms: bool,
    // Compatibility with scripts that explicitly selected the current default.
    #[arg(long, hide = true)]
    pub allow_axioms: bool,
    /// Permit only the exact ETA_AX, SELECT_AX and INFINITY_AX in a pinned statement.
    #[arg(long, requires = "statement", conflicts_with_all = ["allow_axioms", "embedded"])]
    pub hol_light_axioms: bool,
    /// Do not admit any CV computations.
    #[arg(long)]
    pub deny_compute: bool,
    /// Demand witness privacy. v5 transparent proofs do not satisfy this.
    #[arg(long)]
    pub require_zk: bool,
    /// Local FRI query floor (the file cannot relax this policy).
    #[arg(long,default_value_t=24,value_parser=clap::value_parser!(u16).range(1..=256))]
    pub min_queries: u16,
}

impl VerifyArgs {
    pub fn verify(&self) -> Result<PublicStatement> {
        ensure!(
            !self.require_zk,
            "v5 is transparent, not zero-knowledge; privacy was required"
        );
        ensure!(
            self.statement.is_some() != self.embedded,
            "select --statement or --embedded"
        );
        let proof = decode(&read(&self.proof, MAX_FILE)?)?;
        ensure!(
            self.min_queries > 0 && proof.fri_cfg.num_queries >= self.min_queries as usize,
            "proof does not meet the local FRI query floor"
        );
        ensure!(
            !self.deny_axioms || proof.statement.axioms_used.is_empty(),
            "--deny-axioms requires an empty axiom list"
        );
        if self.hol_light_axioms {
            ensure!(
                self.statement.is_some()
                    && !self.allow_axioms
                    && hol_light::allowed(&proof.statement.axioms_used),
                "HOL Light policy requires a pinned statement and only approved HOL Light axioms"
            );
        }
        ensure!(
            !self.deny_compute || proof.statement.semantics.calls.is_empty(),
            "CV computations denied by policy"
        );
        if let Some(path) = &self.statement {
            let expected: PublicStatement = serde_json::from_slice(&read(path, MAX_STATEMENT)?)?;
            verify_zkhol_proof_against(&proof, &expected)?;
        } else {
            verify_zkhol_proof(&proof)?;
        }
        Ok(proof.statement)
    }
    pub fn run(&self) -> Result<()> {
        let statement = self.verify()?;
        let label = if self.embedded {
            "CONSISTENT ONLY (embedded theory not approved)"
        } else {
            "VERIFIED against pinned statement"
        };
        println!(
            "[zkHOL] {label} | transparent v5 | {} steps | {} axioms | {} CV calls",
            statement.total_proof_steps,
            statement.axioms_used.len(),
            statement.semantics.calls.len()
        );
        print_axioms(&statement.axioms_used);
        println!(
            "[zkHOL] Exported theorems ({})",
            statement.exported_theorems.len()
        );
        // Do not render prover-supplied pretty text as a verified conclusion.
        for t in &statement.exported_theorems {
            println!(
                "  {:?}: {}",
                t.name,
                serde_json::to_string(&(&t.hyps_ast, &t.concl_ast))?
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_legacy_and_truncation() {
        for bad in [
            b"legacy".as_slice(),
            MAGIC,
            &[MAGIC, &u32::MAX.to_le_bytes()].concat(),
        ] {
            assert!(decode(bad).is_err());
        }
    }
}
