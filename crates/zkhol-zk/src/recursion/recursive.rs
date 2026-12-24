//! Binary recursive STARKs for independently committed rule segments.
//! Keys are deterministic functions of the approved shape and query profile.
use super::*;
use circuit::{Pair, Sponge, Wire as V, compress, digest};
use std::collections::BTreeMap;
use zkhol_field::{
    AirField, BabyBear as F, GENERATOR, NttPlan, coset_lde_fast, poseidon2::RowHashState,
};
use zkhol_ir::{BusId, rlc_tuple, semantics::circuit as op, tables::proof_segment_count};

mod child;
mod circuit;
#[cfg(feature = "prover")]
mod prover;

type Table = (ChipKind, usize);
const NODE: &[u8] = b"zkHOL::Recursive::Node";
const PROGRAM: &[u8] = b"zkHOL::Recursive::Program";
const INPUTS: usize = 11;
type Inputs = [Ext4; INPUTS];

fn invalid() -> StarkError {
    StarkError::VerificationFailed("invalid recursive proof or circuit layout".into())
}

/// The published proof contains only the descriptor root and the three
/// STARKs of the last reduction. The verifier supplies all policy inputs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecursiveProof {
    pub root: Digest,
    pub tables: [ChipStarkProof; 3],
}

#[derive(Clone, Copy)]
struct Key {
    #[cfg(feature = "prover")]
    size: (usize, usize),
    layout: [Table; 3],
    code: Digest,
}

#[derive(Clone)]
enum Child {
    Globals(Vec<Table>),
    Rules { len: usize, n: usize },
    Parent(Key),
}

struct Reduction {
    #[cfg(feature = "prover")]
    left: Child,
    #[cfg(feature = "prover")]
    right: Option<(usize, Child)>,
    key: Key,
}

/// Cache this key for repeated proofs of the same shape. It contains
/// no witness data. Construct it locally from the accepted parameters.
pub struct RecursiveKey {
    domains: [usize; ChipKind::PROGRAM.len()],
    steps: usize,
    cfg: FriConfig,
    cap: usize,
    #[cfg(feature = "prover")]
    rules: BTreeMap<usize, Reduction>,
    root: Reduction,
}

#[derive(Default, Clone, Copy)]
struct Claim {
    root: Digest,
    sum: Ext4,
    edges: [Ext4; 4],
}

impl Claim {
    fn inputs(&self, global: [Ext4; 3], start: usize) -> Inputs {
        let [a, b] = digest(self.root);
        let [x, y, z] = global;
        let [p, q, r, s] = self.edges;
        [
            x,
            y,
            z,
            Ext4::from_base(F::from(start)),
            a,
            b,
            self.sum,
            p,
            q,
            r,
            s,
        ]
    }
}

struct Witness {
    claim: Claim,
    proofs: Vec<ChipStarkProof>,
    #[cfg(feature = "prover")]
    _permits: Vec<zkhol_store::Reservation>,
}

fn profile(cfg: &FriConfig, layout: &[Table; 3]) -> Ext4 {
    Ext4([
        F::from(cfg.num_queries),
        F::from_bool(cfg.zero_knowledge),
        F::from(layout[0].1),
        F::from(layout[2].1),
    ])
}

fn transcript(key: Key, cfg: &FriConfig, inputs: Inputs) -> Transcript {
    let mut t = Transcript::new(NODE);
    t.absorb_ext4(profile(cfg, &key.layout));
    for v in inputs {
        t.absorb_ext4(v);
    }
    t
}

fn public_denominator<T: AirField>(i: usize, x: [T; 4], alpha: T, beta: T) -> T {
    rlc_tuple(
        BusId::VerifierPublic,
        &[T::from_u32(i as u32), x[0], x[1], x[2], x[3]],
        alpha,
        beta,
    )
}

impl Key {
    fn check(
        &self,
        cfg: &FriConfig,
        inputs: Inputs,
        proofs: &[ChipStarkProof; 3],
    ) -> Result<(), StarkError> {
        if self.code != proofs[0].main_root {
            return Err(invalid());
        }
        let [_, alpha, beta] = component::check(
            transcript(*self, cfg, inputs),
            cfg,
            &self.layout,
            proofs,
            &mut (),
        )?;
        let mut balance: Ext4 = proofs.iter().map(|p| p.claimed_logup_sum).sum();
        for (i, x) in inputs.into_iter().enumerate() {
            balance += public_denominator(i, x.0.map(Ext4::from_base), alpha, beta)
                .try_inv()
                .ok_or_else(invalid)?;
        }
        if !balance.is_zero() {
            return Err(invalid());
        }
        Ok(())
    }

    fn constrain(
        self,
        cfg: &FriConfig,
        inputs: [V; INPUTS],
        proofs: Option<&[ChipStarkProof]>,
    ) -> Result<(), StarkError> {
        let headers: [_; 3] =
            std::array::from_fn(|i| child::Header::read(proofs.map(|p| &p[i]), cfg.zero_knowledge));
        child::equal(headers[0].main, digest(self.code).map(V::from_ext));
        let mut t = Sponge::new(NODE);
        let mut words = Vec::new();
        for x in std::iter::once(V::from_ext(profile(cfg, &self.layout))).chain(inputs) {
            words.extend((0..4).map(|i| x.limb(i)));
        }
        for ((k, _), header) in self.layout.into_iter().zip(&headers) {
            words.extend([
                V::ZERO,
                V::ZERO,
                V::ZERO,
                V::num(k as usize),
                V::ZERO,
                V::ZERO,
            ]);
            for x in header.roots() {
                words.extend((0..4).map(|i| x.limb(i)));
            }
        }
        let [zeta, alpha] = t.base_phase(&words);
        let beta = t.phase(&[])[0];
        let mut balance = V::ZERO;
        let mut edges = [V::ZERO; 4];
        for (i, header) in headers.iter().enumerate() {
            let shared = child::verify(
                self.layout[i],
                header,
                [zeta, alpha, beta],
                None,
                cfg,
                proofs.map(|p| &p[i]),
            )?;
            balance += header.sum;
            for (a, b) in edges.iter_mut().zip(shared) {
                *a += b;
            }
        }
        for x in edges {
            x.equal(V::ZERO);
        }
        for (i, x) in inputs.into_iter().enumerate() {
            balance += public_denominator(i, std::array::from_fn(|j| x.limb(j)), alpha, beta).inv();
        }
        balance.equal(V::ZERO);
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Accumulator {
    root: Pair,
    sum: V,
    edges: [V; 4],
}

impl Child {
    fn constrain(
        &self,
        cfg: &FriConfig,
        global: [V; 3],
        start: V,
        w: Option<&Witness>,
    ) -> Result<Accumulator, StarkError> {
        let proofs = w.map(|w| w.proofs.as_slice());
        let (tables, len) = match self {
            Self::Globals(tables) => (tables.as_slice(), 0),
            Self::Rules { len, n } => (&[(ChipKind::ProofRuleTable, *n)][..], *len),
            Self::Parent(key) => {
                if proofs.is_some_and(|p| p.len() != 3) {
                    return Err(invalid());
                }
                let claim = w.map(|w| w.claim).unwrap_or_default();
                let values = claim.inputs([Ext4::ZERO; 3], 0);
                let inputs = std::array::from_fn(|i| match i {
                    0..=2 => global[i],
                    3 => start,
                    _ => V::private(values[i]),
                });
                key.constrain(cfg, inputs, proofs)?;
                return Ok(Accumulator {
                    root: [inputs[4], inputs[5]],
                    sum: inputs[6],
                    edges: inputs[7..].try_into().unwrap(),
                });
            }
        };
        if proofs.is_some_and(|p| p.len() != tables.len()) {
            return Err(invalid());
        }
        let mut values = vec![start, V::num(len)];
        let mut sum = V::ZERO;
        let mut edges = [V::ZERO; 4];
        for (i, &shape) in tables.iter().enumerate() {
            let cp = proofs.map(|p| &p[i]);
            let header = child::Header::read(cp, cfg.zero_knowledge);
            values.extend([V::num(shape.0 as usize), V::num(shape.1)]);
            values.extend(header.roots());
            let shared = child::verify(
                shape,
                &header,
                global,
                (len > 0).then_some((start, len)),
                cfg,
                cp,
            )?;
            sum += header.sum;
            for (a, b) in edges.iter_mut().zip(shared) {
                *a += b;
            }
        }
        Ok(Accumulator {
            root: Sponge::hash(&values, 4 * values.len()),
            sum,
            edges,
        })
    }
}

fn constrain(
    left: &Child,
    right: Option<&(usize, Child)>,
    cfg: &FriConfig,
    inputs: Inputs,
    children: Option<(&Witness, Option<&Witness>)>,
) -> Result<(), StarkError> {
    let public: [V; INPUTS] = std::array::from_fn(|i| V::public(i, inputs[i]));
    let global = public[..3].try_into().unwrap();
    let start = public[3];
    let mut a = left.constrain(cfg, global, start, children.map(|w| w.0))?;
    if let Some((offset, child)) = right {
        let b = child.constrain(
            cfg,
            global,
            start + V::num(*offset),
            children.and_then(|w| w.1),
        )?;
        a.root = compress(a.root, b.root);
        a.sum += b.sum;
        for (x, y) in a.edges.iter_mut().zip(b.edges) {
            *x += y;
        }
    }
    child::equal(a.root, [public[4], public[5]]);
    a.sum.equal(public[6]);
    for (x, &y) in a.edges.into_iter().zip(&public[7..]) {
        x.equal(y);
    }
    Ok(())
}

fn code_root(code: &[circuit::Code], n: usize) -> Digest {
    let plan = NttPlan::new(n.ilog2() as usize);
    let lde = NttPlan::new(plan.log_n + 2);
    let powers = zkhol_field::ntt::geometric(F::ONE, F::new(GENERATOR), n);
    let mut state = RowHashState::new(lde.n, op::CODE);
    let mut col = vec![F::ZERO; n];
    for j in 0..op::CODE {
        for (x, row) in col.iter_mut().zip(code) {
            *x = row[j];
        }
        state.absorb_column(&coset_lde_fast(&col, &plan, &lde, &powers));
    }
    state.finish_root()
}

impl Reduction {
    fn new(
        left: Child,
        right: Option<(usize, Child)>,
        cfg: &FriConfig,
        admit: &mut impl FnMut(u64) -> Result<(), StarkError>,
    ) -> Result<Self, StarkError> {
        let run = || constrain(&left, right.as_ref(), cfg, [Ext4::ZERO; INPUTS], None);
        let count = circuit::build(None, false, run)?;
        let size = (count.gates, count.calls);
        let n = cfg.trace_rows(size.0.next_power_of_two());
        let hashes = cfg.trace_rows(size.1.next_power_of_two());
        admit(384 * n as u64 + (1 << 20))?;
        let program = circuit::build(Some(size), false, run)?;
        let code = code_root(&program.code, n);
        let layout = [
            (ChipKind::VerifierCode, n),
            (ChipKind::VerifierGate, n),
            (ChipKind::VerifierHash, hashes),
        ];
        Ok(Self {
            #[cfg(feature = "prover")]
            left,
            #[cfg(feature = "prover")]
            right,
            key: Key {
                #[cfg(feature = "prover")]
                size,
                layout,
                code,
            },
        })
    }
}

impl RecursiveKey {
    pub fn new(
        expected: &PublicStatement,
        cfg: &FriConfig,
        cap: usize,
    ) -> Result<Self, StarkError> {
        Self::with_memory_limit(expected, cfg, cap, u64::MAX)
    }

    /// Reject a key whose estimated preprocessing workspace exceeds the
    /// caller's limit. Each distinct subtree shape uses a separate workspace.
    pub fn with_memory_limit(
        expected: &PublicStatement,
        cfg: &FriConfig,
        cap: usize,
        bytes: u64,
    ) -> Result<Self, StarkError> {
        Self::compile(expected, cfg, cap, &mut |needed| {
            if needed > bytes {
                return Err(StarkError::VerificationFailed(format!(
                    "recursive key needs {needed} bytes, limit is {bytes}"
                )));
            }
            Ok(())
        })
    }

    fn compile(
        expected: &PublicStatement,
        cfg: &FriConfig,
        cap: usize,
        admit: &mut impl FnMut(u64) -> Result<(), StarkError>,
    ) -> Result<Self, StarkError> {
        if !expected.validate() || !cfg.supported() || !(1..=MAX_RULE_ROWS).contains(&cap) {
            return Err(invalid());
        }
        let steps = expected.total_proof_steps;
        let domains = expected.table_domains;
        let tables = ChipKind::PROGRAM
            .iter()
            .copied()
            .filter_map(|k| {
                let n = domains[k as usize];
                (k != ChipKind::ProofRuleTable && n > 0).then(|| (k, cfg.trace_rows(n)))
            })
            .collect();
        let mut rules = BTreeMap::new();
        fn subtree(
            len: usize,
            cap: usize,
            rules: &mut BTreeMap<usize, Reduction>,
            cfg: &FriConfig,
            admit: &mut impl FnMut(u64) -> Result<(), StarkError>,
        ) -> Result<Child, StarkError> {
            let leaf = |len: usize| Child::Rules {
                len,
                n: cfg.trace_rows(len.max(8).next_power_of_two()),
            };
            if len <= cap && proof_segment_count(len, cap) == 1 {
                return Ok(leaf(len));
            }
            if let Some(node) = rules.get(&len) {
                return Ok(Child::Parent(node.key));
            }
            // Lowering can split the final partial table once to save padding.
            let (split, a, b) = if len < cap {
                let split = len.next_power_of_two() / 2;
                (split, leaf(split), leaf(len - split))
            } else {
                let split = len.div_ceil(cap).next_power_of_two() / 2 * cap;
                (
                    split,
                    subtree(split, cap, rules, cfg, admit)?,
                    subtree(len - split, cap, rules, cfg, admit)?,
                )
            };
            let node = Reduction::new(a, Some((split, b)), cfg, admit)?;
            let key = node.key;
            rules.insert(len, node);
            Ok(Child::Parent(key))
        }
        let right = if steps > 0 {
            Some((0, subtree(steps, cap, &mut rules, cfg, admit)?))
        } else {
            None
        };
        let root = Reduction::new(Child::Globals(tables), right, cfg, admit)?;
        Ok(Self {
            domains,
            steps,
            cfg: cfg.clone(),
            cap,
            #[cfg(feature = "prover")]
            rules,
            root,
        })
    }

    fn challenges(
        &self,
        expected: &PublicStatement,
        root: Digest,
    ) -> Result<[Ext4; 3], StarkError> {
        if self.domains != expected.table_domains
            || self.steps != expected.total_proof_steps
            || !expected.validate()
        {
            return Err(invalid());
        }
        let mut t = Transcript::new(PROGRAM);
        absorb_statement(&mut t, expected, &self.cfg);
        t.absorb_u64(self.cap as u64);
        t.absorb_digest(&self.root.key.code);
        t.absorb_digest(&root);
        Ok(std::array::from_fn(|_| t.challenge_ext4()))
    }

    pub fn verify(
        &self,
        proof: &RecursiveProof,
        expected: &PublicStatement,
    ) -> Result<(), StarkError> {
        let global = self.challenges(expected, proof.root)?;
        let [z, a, b] = global;
        let claim = Claim {
            root: proof.root,
            sum: -expected.public_logup_sum(z, a, b),
            edges: [Ext4::ZERO; 4],
        };
        self.root
            .key
            .check(&self.cfg, claim.inputs(global, 0), &proof.tables)
    }
}

#[cfg(all(test, feature = "prover"))]
mod tests;
