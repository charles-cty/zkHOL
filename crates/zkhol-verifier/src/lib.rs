//! STARK wire format and application policy. The verifier-only build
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
    AggregationTree, FriConfig, RecursiveKey, RecursiveProof, SegmentProof, ZkHolProof,
    recursion::fold_aggregation_tree, verify_zkhol_proof,
};

mod axioms;
mod hol_light;
pub use axioms::print_axioms;

const MAGIC: &[u8] = b"zkHOL\x07STARK\0";
const RECURSIVE: &[u8] = b"zkHOL\0RECURSIVE\0";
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

// Stop writing as soon as either representation exceeds the limit.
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

/// Produce JSON that the independent reader can load. Prefer indentation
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
            .context("cannot encode statement within the size limit")?;
    }
    serde_json::from_slice::<PublicStatement>(&out.0).context("statement exceeds nesting limit")?;
    Ok(out.0)
}

/// Stream the binary tail without keeping a second proof in memory.
pub fn encode_into(proof: &ZkHolProof, mut out: impl std::io::Write) -> Result<usize> {
    let statement = statement_json(&proof.statement, false)?;
    let mut leaves = Vec::new();
    flatten(&proof.tree, &mut leaves);
    let body = (&proof.fri_cfg, proof.root_digest, leaves);
    let size = codec().serialized_size(&body)? as usize;
    let header = write_header(&mut out, MAGIC, &statement, size)?;
    codec().serialize_into(&mut out, &body)?;
    out.flush()?;
    Ok(header + size)
}

/// The recursive body contains no child proofs or verification key.
pub fn encode_recursive_into(
    statement: &PublicStatement,
    cfg: &FriConfig,
    cap: usize,
    proof: &RecursiveProof,
    mut out: impl std::io::Write,
) -> Result<usize> {
    let statement = statement_json(statement, false)?;
    let body = (cfg, cap, proof);
    let size = codec().serialized_size(&body)? as usize;
    let header = write_header(&mut out, RECURSIVE, &statement, size)?;
    codec().serialize_into(&mut out, &body)?;
    out.flush()?;
    Ok(header + size)
}

fn write_header(
    out: &mut impl std::io::Write,
    magic: &[u8],
    statement: &[u8],
    size: usize,
) -> Result<usize> {
    let header = magic.len() + 4 + statement.len();
    ensure!(size <= MAX_FILE - header, "proof exceeds size limit");
    out.write_all(magic)?;
    out.write_all(&(statement.len() as u32).to_le_bytes())?;
    out.write_all(statement)?;
    Ok(header)
}

fn read_header<'a>(bytes: &'a [u8], magic: &[u8]) -> Result<(PublicStatement, &'a [u8])> {
    ensure!(bytes.len() <= MAX_FILE, "proof too large");
    let bytes = bytes
        .strip_prefix(magic)
        .context("invalid zkHOL proof header")?;
    let (size, bytes) = bytes
        .split_first_chunk::<4>()
        .context("missing statement size")?;
    let len = u32::from_le_bytes(*size) as usize;
    ensure!(
        len <= MAX_STATEMENT && len <= bytes.len(),
        "invalid statement length"
    );
    let (json, tail) = bytes.split_at(len);
    Ok((serde_json::from_slice(json)?, tail))
}

pub fn decode_recursive(
    bytes: &[u8],
) -> Result<(PublicStatement, FriConfig, usize, RecursiveProof)> {
    let (statement, tail) = read_header(bytes, RECURSIVE)?;
    let (cfg, cap, proof) = codec().deserialize(tail)?;
    Ok((statement, cfg, cap, proof))
}

pub fn decode(bytes: &[u8]) -> Result<ZkHolProof> {
    let (statement, tail) = read_header(bytes, MAGIC)?;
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
    /// Proof file.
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
    #[arg(long, conflicts_with = "hol_light_axioms")]
    pub deny_axioms: bool,
    /// Permit only the exact ETA_AX, SELECT_AX and INFINITY_AX in a pinned statement.
    #[arg(long, requires = "statement", conflicts_with = "embedded")]
    pub hol_light_axioms: bool,
    /// Do not admit any CV computations.
    #[arg(long)]
    pub deny_compute: bool,
    /// Require the ZK profile and verify its hiding commitments.
    #[arg(long)]
    pub require_zk: bool,
    /// Accept only a binary recursive root.
    #[arg(long)]
    pub require_recursive: bool,
    /// Upper bound for estimated recursive key generation workspace in MiB.
    #[arg(long)]
    pub key_memory_mb: Option<u64>,
    /// Local FRI query floor (the file cannot relax this policy).
    #[arg(long,default_value_t=24,value_parser=clap::value_parser!(u16).range(1..=256))]
    pub min_queries: u16,
}

impl VerifyArgs {
    pub fn verify(&self) -> Result<PublicStatement> {
        ensure!(
            self.statement.is_some() != self.embedded,
            "select --statement or --embedded"
        );
        let bytes = read(&self.proof, MAX_FILE)?;
        if bytes.starts_with(RECURSIVE) {
            let (statement, cfg, cap, proof) = decode_recursive(&bytes)?;
            self.policy(&statement, &cfg)?;
            let limit = self
                .key_memory_mb
                .map_or(u64::MAX, |m| m.saturating_mul(1 << 20));
            let key = RecursiveKey::with_memory_limit(&statement, &cfg, cap, limit)?;
            key.verify(&proof, &statement)?;
            Ok(statement)
        } else {
            ensure!(!self.require_recursive, "expected a recursive root proof");
            let proof = decode(&bytes)?;
            self.policy(&proof.statement, &proof.fri_cfg)?;
            verify_zkhol_proof(&proof)?;
            Ok(proof.statement)
        }
    }

    fn policy(&self, statement: &PublicStatement, cfg: &FriConfig) -> Result<()> {
        ensure!(
            cfg.supported() && self.min_queries > 0 && cfg.num_queries >= self.min_queries as usize,
            "proof does not meet the local FRI query floor"
        );
        ensure!(
            !self.require_zk || cfg.zero_knowledge,
            "the proof lacks the required ZK profile"
        );
        ensure!(
            !self.deny_axioms || statement.axioms_used.is_empty(),
            "--deny-axioms requires an empty axiom list"
        );
        if self.hol_light_axioms {
            ensure!(
                self.statement.is_some() && hol_light::allowed(&statement.axioms_used),
                "HOL Light policy requires a pinned statement and only approved HOL Light axioms"
            );
        }
        ensure!(
            !self.deny_compute || statement.semantics.calls.is_empty(),
            "CV computations denied by policy"
        );
        if let Some(path) = &self.statement {
            let expected: PublicStatement = serde_json::from_slice(&read(path, MAX_STATEMENT)?)?;
            ensure!(statement == &expected, "unexpected public statement");
        }
        Ok(())
    }

    pub fn run(&self) -> Result<()> {
        let statement = self.verify()?;
        let label = if self.embedded {
            "CONSISTENT ONLY (embedded theory not approved)"
        } else {
            "VERIFIED against pinned statement"
        };
        println!(
            "[zkHOL] {label} | {} steps | {} axioms | {} CV calls",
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
