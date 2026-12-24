//! One fixed verifier circuit per table shape. The prover expands shared
//! Merkle paths locally. Equal draws still execute the same instructions.
use super::*;
use crate::{
    air::{ConstraintFolder, NUM_QUOTIENT_CHUNKS, eval_air_with_buf},
    fri::layer_indices,
    merkle::{Node, visit},
    stark::{CHIP_DOMAIN, RULE_WEIGHT_LOG, rule_boundaries},
};
use circuit::{Pair, Sponge, Wire as V, compress, digest, pack};
use zkhol_field::{AirField, GENERATOR};

pub(super) struct Header {
    pub main: Pair,
    pub mask: Option<Pair>,
    aux: Pair,
    quotient: Pair,
    pub sum: V,
}

fn private_digest(d: Option<Digest>) -> Pair {
    digest(d.unwrap_or_default()).map(V::private)
}

pub(super) fn equal(a: Pair, b: Pair) {
    a[0].equal(b[0]);
    a[1].equal(b[1]);
}

impl Header {
    pub fn read(cp: Option<&ChipStarkProof>, zk: bool) -> Self {
        Self {
            main: private_digest(cp.map(|p| p.main_root)),
            mask: zk.then(|| private_digest(cp.and_then(|p| p.hiding.as_ref()).map(|h| h.root))),
            aux: private_digest(cp.map(|p| p.aux_root)),
            quotient: private_digest(cp.map(|p| p.quotient_root)),
            sum: V::private(cp.map_or(Ext4::ZERO, |p| p.claimed_logup_sum)),
        }
    }
    pub fn roots(&self) -> impl Iterator<Item = V> {
        self.main.into_iter().chain(self.mask.into_iter().flatten())
    }
    fn prefix(&self, shape: Table, global: [V; 3], cfg: &FriConfig) -> Vec<V> {
        let mut words = Vec::new();
        for n in [
            cfg.blowup,
            cfg.num_queries,
            cfg.zero_knowledge as usize,
            shape.0 as usize,
            shape.1,
        ] {
            words.extend([V::num(n), V::ZERO, V::ZERO]);
        }
        for w in global
            .into_iter()
            .chain(self.roots())
            .chain(self.aux)
            .chain([self.sum])
        {
            words.extend((0..4).map(|j| w.limb(j)));
        }
        words
    }
}

struct Evaluations {
    main: Vec<V>,
    next_main: Vec<V>,
    aux: Vec<V>,
    next_aux: Vec<V>,
    quotient: Vec<V>,
    local: [V; 4],
    shared: [V; 4],
}

impl Evaluations {
    fn read(kind: ChipKind, cp: Option<&ChipStarkProof>, zk: bool) -> Self {
        let mut it = cp.into_iter().flat_map(|p| p.evaluations());
        let mut read = || V::private(it.next().unwrap_or_default());
        let mut group = |n| (0..n).map(|_| read()).collect();
        Self {
            main: group(kind.num_cols()),
            next_main: group(kind.num_cols()),
            aux: group(kind.num_aux_cols()),
            next_aux: group(kind.num_aux_cols()),
            quotient: group(4 * NUM_QUOTIENT_CHUNKS),
            local: if zk {
                std::array::from_fn(|_| read())
            } else {
                [V::ZERO; 4]
            },
            shared: if zk {
                std::array::from_fn(|_| read())
            } else {
                [V::ZERO; 4]
            },
        }
    }
    fn message(&self, zk: bool) -> Vec<V> {
        let mut out = Vec::new();
        for v in [
            &self.main,
            &self.next_main,
            &self.aux,
            &self.next_aux,
            &self.quotient,
        ] {
            out.extend_from_slice(v);
        }
        if zk {
            out.extend(self.local);
            out.extend(self.shared);
        }
        out
    }

    fn check(
        &self,
        shape: Table,
        global: [V; 3],
        lambda: V,
        z: V,
        total: V,
        range: Option<(V, usize)>,
    ) {
        let (kind, n) = shape;
        let log = n.ilog2() as usize;
        let g = F::two_adic_generator(log);
        let last = V::from_base(g.inv());
        let zn = z.pow2(log);
        let mut f = ConstraintFolder {
            x: z,
            g_last: last,
            inv_zh: (zn - V::ONE).inv(),
            inv_first: (z - V::ONE).inv(),
            inv_last: (z - last).inv(),
            lambda,
            lambda_pow: V::ONE,
            acc: V::ZERO,
        };
        let aux: Vec<_> = self.aux.chunks_exact(4).map(pack).collect();
        let next = pack(self.next_aux.last_chunk::<4>().unwrap());
        eval_air_with_buf(
            kind,
            &self.main,
            &self.next_main,
            &aux,
            next,
            total - pack(&self.local),
            global[0],
            global[1],
            global[2],
            &mut f,
            &mut Vec::new(),
        );
        if let Some((start, len)) = range {
            let mut weight = lambda.pow2(RULE_WEIGHT_LOG);
            for (col, row, expected) in rule_boundaries(n, len, start + V::ONE, V::ONE, V::ZERO) {
                f.acc += weight
                    * (self.main[col] - expected)
                    * (z - V::from_base(g.pow(row as u64))).inv();
                weight *= lambda;
            }
        }
        let q = self
            .quotient
            .chunks_exact(4)
            .rev()
            .fold(V::ZERO, |a, c| a * zn + pack(c));
        f.acc.equal(q);
    }
}

// Expand a multiproof once. This operation supplies only witness values.
// The circuit authenticates each position against its own transcript bits.
type Paths = Vec<Vec<Digest>>;
fn expand(
    log: usize,
    indices: &[usize],
    proof: &MerkleProof,
    leaf: impl Fn(usize) -> Digest,
) -> Result<Paths, StarkError> {
    let mut paths = vec![vec![[F::ZERO; 8]; log]; indices.len()];
    let mut siblings = proof.siblings.iter();
    struct Branch {
        value: Digest,
        lo: usize,
        hi: usize,
        level: usize,
    }
    visit(log, indices, 0, &mut |node| match node {
        Node::Leaf(i) => Some(Branch {
            value: leaf(i),
            lo: i,
            hi: i + 1,
            level: 0,
        }),
        Node::Sibling(i, l) => Some(Branch {
            value: *siblings.next()?,
            lo: i,
            hi: i,
            level: l,
        }),
        Node::Parent(a, b) => {
            for p in &mut paths[a.lo..a.hi] {
                p[a.level] = b.value;
            }
            for p in &mut paths[b.lo..b.hi] {
                p[b.level] = a.value;
            }
            Some(Branch {
                value: poseidon2_compress(&a.value, &b.value),
                lo: a.lo.min(b.lo),
                hi: a.hi.max(b.hi),
                level: a.level + 1,
            })
        }
    })
    .ok_or_else(invalid)?;
    if siblings.next().is_some() {
        return Err(invalid());
    }
    Ok(paths)
}

fn authenticate(mut hash: Pair, root: Pair, bits: &[V], path: Option<&Vec<Digest>>) {
    for (l, &side) in bits.iter().enumerate() {
        let other = private_digest(path.map(|p| p[l]));
        let left = std::array::from_fn(|j| side.select(hash[j], other[j]));
        let right = std::array::from_fn(|j| hash[j] + other[j] - left[j]);
        hash = compress(left, right);
    }
    equal(hash, root);
}

struct Query {
    bits: Vec<V>,
    index: usize,
    point: V,
    value: V,
}
impl Query {
    fn new(word: V, log: usize) -> Self {
        let raw = word.value.0[0].as_u32() as usize;
        let mut bits = Vec::with_capacity(31);
        for i in 0..31 {
            let bit = V::private(Ext4::from_u32(((raw >> i) & 1) as u32));
            bit.square().equal(bit);
            bits.push(bit);
        }
        // p = 15 * 2^27 + 1. A high nibble of 15 permits only a zero tail.
        let low: V = (0..27).map(|i| bits[i] * V::num(1 << i)).sum();
        let high: V = (27..31).map(|i| bits[i] * V::num(1 << i)).sum();
        word.equal(high + low);
        (bits[27] * bits[28] * bits[29] * bits[30] * low).equal(V::ZERO);
        bits.truncate(log);
        let mut root = F::two_adic_generator(log);
        let mut point = V::from_u32(GENERATOR);
        for &b in &bits {
            point *= b.select(V::ONE, V::from_base(root));
            root = root.square();
        }
        Self {
            bits,
            index: raw % (1 << log),
            point,
            value: V::ZERO,
        }
    }
}

fn opening(p: &ChipStarkProof, k: usize, i: usize) -> &[F] {
    match k {
        0 => &p.openings[i].main_row,
        1 => &p.openings[i].aux_row,
        2 => &p.openings[i].quot_row,
        _ => &p.hiding.as_ref().unwrap().rows[i],
    }
}

struct Deep<'a> {
    header: &'a Header,
    ood: &'a Evaluations,
    z: V,
    shared: V,
    g: V,
    eta: V,
    mask: Option<[V; 2]>,
}

impl Deep<'_> {
    fn bind(&self, queries: &mut [Query], cp: Option<&ChipStarkProof>) -> Result<(), StarkError> {
        let log = queries[0].bits.len();
        let mut indices: Vec<_> = queries.iter().map(|q| q.index).collect();
        indices.sort_unstable();
        indices.dedup();
        let v = self.ood;
        let widths = [v.main.len(), v.aux.len(), v.quotient.len(), 16];
        let h = self.header;
        let roots = [h.main, h.aux, h.quotient].into_iter().chain(h.mask);
        let mut paths = Vec::new();
        if let Some(p) = cp {
            if p.openings.len() != indices.len()
                || p.hiding
                    .as_ref()
                    .is_some_and(|h| h.rows.len() != indices.len())
            {
                return Err(invalid());
            }
            for (k, path) in [&p.main_proof, &p.aux_proof, &p.quot_proof]
                .into_iter()
                .chain(p.hiding.iter().map(|h| &h.path))
                .enumerate()
            {
                if (0..indices.len()).any(|i| opening(p, k, i).len() != widths[k]) {
                    return Err(invalid());
                }
                paths.push(expand(log, &indices, path, |i| {
                    poseidon2_hash(opening(p, k, i))
                })?);
            }
        }
        let common = widths[0] + widths[1];
        let powers: Vec<_> = std::iter::successors(Some(V::ONE), |&p| Some(p * self.eta))
            .take(common + widths[2])
            .collect();
        let at_z: V = v
            .main
            .iter()
            .chain(&v.aux)
            .chain(&v.quotient)
            .zip(&powers)
            .map(|(&x, &p)| x * p)
            .sum();
        let at_gz: V = v
            .next_main
            .iter()
            .chain(&v.next_aux)
            .zip(&powers)
            .map(|(&x, &p)| x * p)
            .sum();
        for query in queries {
            let i = indices.binary_search(&query.index).unwrap();
            let mut row = Vec::new();
            for (k, root) in roots.clone().enumerate() {
                let mut packed = Vec::new();
                for start in (0..widths[k]).step_by(4) {
                    let len = (widths[k] - start).min(4);
                    let mut w = Ext4::ZERO;
                    if let Some(p) = cp {
                        w.0[..len].copy_from_slice(&opening(p, k, i)[start..start + len]);
                    }
                    let x = V::private(w);
                    packed.push(x);
                    for j in 0..len {
                        row.push(x.limb(j));
                    }
                    for j in len..4 {
                        x.limb(j).equal(V::ZERO);
                    }
                }
                authenticate(
                    Sponge::hash(&packed, widths[k]),
                    root,
                    &query.bits,
                    cp.map(|_| &paths[k][i]),
                );
            }
            let acc: V = row[..common]
                .iter()
                .zip(&powers)
                .map(|(&x, &p)| x * p)
                .sum();
            let quotient: V = row[common..]
                .iter()
                .zip(&powers[common..])
                .map(|(&x, &p)| x * p)
                .sum();
            let iz = (query.point - self.z).inv();
            let igz = (query.point - self.z * self.g).inv();
            let mut value = (acc + quotient - at_z) * iz + (acc - at_gz) * igz;
            if let Some([mix, noise]) = self.mask {
                let ishared = (query.point - self.shared).inv();
                let hide = &row[powers.len()..];
                let mut power = V::ONE;
                for j in 0..8 {
                    power *= mix;
                    let (evaluation, inverse) = if j < 4 {
                        (v.local[j], iz)
                    } else {
                        (v.shared[j - 4], ishared)
                    };
                    value += power * (hide[j % 4] - evaluation) * inverse;
                }
                value += noise * pack(&hide[4..8]);
            }
            query.value = value;
        }
        Ok(())
    }
}

fn folds(
    queries: &mut [Query],
    layers: &[(Pair, V)],
    tail: &[V],
    cp: Option<&ChipStarkProof>,
) -> Result<(), StarkError> {
    let log = queries[0].bits.len();
    let indices: Vec<_> = queries.iter().map(|q| q.index).collect();
    for (r, &(root, gamma)) in layers.iter().enumerate() {
        let depth = log - r;
        let half = 1 << (depth - 1);
        let positions = layer_indices(&indices, half);
        let count = positions.len() / 2;
        let layer = cp.map(|p| &p.fri.layers[r]);
        let paths = if let Some(layer) = layer {
            if layer.pairs.len() != count {
                return Err(invalid());
            }
            expand(depth, &positions, &layer.proof, |i| {
                poseidon2_hash(&layer.pairs[i % count][i / count].0)
            })?
        } else {
            Vec::new()
        };
        for q in &mut *queries {
            let slot = positions[..count].binary_search(&(q.index % half)).unwrap();
            let [l, h] = layer
                .map_or([Ext4::ZERO; 2], |layer| layer.pairs[slot])
                .map(V::private);
            let side = q.bits[depth - 1];
            let mut bits = q.bits[..depth].to_vec();
            for (j, x) in [l, h].into_iter().enumerate() {
                bits[depth - 1] = V::num(j);
                authenticate(
                    Sponge::hash(&[x], 4),
                    root,
                    &bits,
                    layer.map(|_| &paths[slot + j * count]),
                );
            }
            side.select(l, h).equal(q.value);
            let x = side.select(q.point, -q.point);
            q.value = (l + h + gamma * (l - h) * x.inv()) * V::from_base(F::TWO.inv());
            q.point = q.point.square();
        }
    }
    for q in queries {
        tail.iter()
            .rev()
            .fold(V::ZERO, |a, &x| a * q.point + x)
            .equal(q.value);
    }
    Ok(())
}

pub(super) fn verify(
    shape: Table,
    header: &Header,
    global: [V; 3],
    range: Option<(V, usize)>,
    cfg: &FriConfig,
    cp: Option<&ChipStarkProof>,
) -> Result<[V; 4], StarkError> {
    let (kind, n) = shape;
    let (tail, width) = cfg.tail();
    let log = (n * cfg.blowup).ilog2() as usize;
    let rounds = log - tail.ilog2() as usize;
    if let Some(p) = cp {
        p.check_shape(cfg)?;
        if (p.chip, p.domain_size) != shape
            || p.fri.layers.len() != rounds
            || p.fri.layer_roots.len() != rounds
            || p.fri.final_coeffs.len() != width
        {
            return Err(invalid());
        }
    }
    let mut t = Sponge::new(CHIP_DOMAIN);
    let lambda = t.base_phase(&header.prefix(shape, global, cfg))[0];
    lambda.inv();
    let z = t.phase(&header.quotient)[0];
    z.quartic();
    if cfg.zero_knowledge {
        global[0].quartic();
    }
    let ood = Evaluations::read(kind, cp, cfg.zero_knowledge);
    ood.check(shape, global, lambda, z, header.sum, range);
    let [eta, mix] = t.phase(&ood.message(cfg.zero_knowledge));
    eta.inv();
    let mask = cfg.zero_knowledge.then(|| {
        let noise = t.phase(&[])[0];
        mix.inv();
        noise.inv();
        [mix, noise]
    });
    let layers: Vec<_> = (0..rounds)
        .map(|i| {
            let root = private_digest(cp.map(|p| p.fri.layer_roots[i]));
            (root, t.phase(&root)[0])
        })
        .collect();
    let coeffs: Vec<_> = (0..width)
        .map(|i| V::private(cp.map_or(Ext4::ZERO, |p| p.fri.final_coeffs[i])))
        .collect();
    let mut draws = t.phase(&coeffs);
    let mut queries = Vec::new();
    for i in 0..cfg.num_queries {
        if i != 0 && i % 8 == 0 {
            draws = t.phase(&[]);
        }
        queries.push(Query::new(draws[i % 8 / 4].limb(i % 4), log));
    }
    let g = F::two_adic_generator(n.ilog2() as usize);
    Deep {
        header,
        ood: &ood,
        z,
        shared: global[0] * V::from_base(g.inv()),
        g: V::from_base(g),
        eta,
        mask,
    }
    .bind(&mut queries, cp)?;
    folds(&mut queries, &layers, &coeffs, cp)?;
    Ok(ood.shared)
}

#[cfg(all(test, feature = "prover"))]
pub(super) fn check_query_points() {
    for log in 5..=27 {
        for word in [
            0,
            1,
            (1 << log) - 1,
            1 << log,
            zkhol_field::P - 2,
            zkhol_field::P - 1,
        ] {
            let run = || {
                let q = Query::new(V::private(Ext4::from_u32(word)), log);
                let i = word as usize % (1 << log);
                assert_eq!(q.index, i);
                assert_eq!(
                    q.point.value,
                    Ext4::from_base(F::new(GENERATOR) * F::two_adic_generator(log).pow(i as u64))
                );
                Ok(())
            };
            let size = circuit::build(None, false, run).unwrap();
            circuit::build(Some((size.gates, size.calls)), true, run).unwrap();
        }
    }
}
