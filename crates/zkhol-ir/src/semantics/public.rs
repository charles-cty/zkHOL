use super::{B, Ext4, F, rlc_tuple, rom, vm};
use crate::{PublicTermAst as T, PublicTypeAst as Ty, symbol_fingerprint};
use serde::{Deserialize, Serialize};
#[cfg(feature = "lowering")]
use zkhol_compute::ComputeTrace;
use zkhol_compute::CvProgram;
#[cfg(feature = "lowering")]
use zkhol_hol::{ClassId, HolKernel, SortId};

/// The theory (including inherited arities) and programs are public assumptions.
/// Do not accept an arbitrary theory as a trusted one: compare it to local policy.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct PublicSemantics {
    pub classes: Vec<String>,
    pub supers: Vec<Vec<u32>>,
    pub sorts: Vec<Vec<u32>>,
    pub arities: Vec<(u32, String, u32, Vec<u32>)>,
    pub calls: Vec<Call>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Call {
    pub program: CvProgram,
    pub trace: u32,
    pub function: u32,
    pub inputs: Vec<u32>,
    pub output: u32,
    /// Specialization path only. Each branch decision is proved by a gate.
    pub branches: Vec<bool>,
}

impl Call {
    pub(crate) fn conclusion(&self) -> Option<T> {
        let function = self.program.functions.get(self.function as usize)?;
        let ty = |name: &str| Ty::TCon {
            name: name.into(),
            args: vec![],
        };
        let num = ty("num");
        let boolean = ty("bool");
        let fun = |a: Ty, b: Ty| Ty::TCon {
            name: "fun".into(),
            args: vec![a, b],
        };
        let app = |f, x, ty| T::Comb {
            func: Box::new(f),
            arg: Box::new(x),
            ty,
        };
        let numeral = |n: u32| T::Const {
            name: format!("NUM_{n}"),
            ty: num.clone(),
        };
        let mut ft = num.clone();
        for _ in &self.inputs {
            ft = fun(num.clone(), ft);
        }
        let mut lhs = T::Const {
            name: function.name.clone(),
            ty: ft.clone(),
        };
        for &x in &self.inputs {
            let Ty::TCon { mut args, .. } = ft else {
                return None;
            };
            ft = args.pop()?;
            lhs = app(lhs, numeral(x), ft.clone());
        }
        let pred = fun(num.clone(), boolean.clone());
        let eq = T::Const {
            name: "=".into(),
            ty: fun(num.clone(), pred.clone()),
        };
        Some(app(app(eq, lhs, pred), numeral(self.output), boolean))
    }
}

impl PublicSemantics {
    #[cfg(feature = "lowering")]
    pub(crate) fn new(k: &HolKernel, traces: &[ComputeTrace]) -> Self {
        let alg = &k.sorts;
        let classes = alg.class_names().to_vec();
        let ids = 0..classes.len() as u32;
        let supers = ids
            .clone()
            .map(|a| {
                ids.clone()
                    .filter(|&b| alg.is_subclass(ClassId(a), ClassId(b)))
                    .collect()
            })
            .collect();
        let sorts = (1..=alg.sort_count() as u32)
            .map(|s| {
                alg.sort_classes(SortId::new(s))
                    .iter()
                    .map(|c| c.0)
                    .collect()
            })
            .collect();
        let arities = alg
            .arity_declarations()
            .iter()
            .map(|d| {
                (
                    d.tcon.0,
                    k.types.tcon_info(d.tcon).name.clone(),
                    d.class.0,
                    d.arg_sorts.iter().map(|s| s.raw()).collect(),
                )
            })
            .collect();
        let calls = traces
            .iter()
            .map(|t| Call {
                program: t.program.clone(),
                trace: t.trace_id,
                function: t.fn_id,
                inputs: t.inputs.clone(),
                output: t.output,
                branches: t.branches.clone(),
            })
            .collect();
        Self {
            classes,
            supers,
            sorts,
            arities,
            calls,
        }
    }

    /// Only static theory facts are in ROM. Recursive judgement proofs and
    /// witness IDs are private and must be supplied by SortClassTable.
    pub(super) fn facts(&self, theory: &crate::theory::Theory) -> Option<Vec<[F; rom::WIDTH]>> {
        let mut rows = Vec::new();
        let mut push = |xs: &[u32]| {
            let mut r = [F::ZERO; rom::WIDTH];
            r[0] = F::ONE;
            for (dst, &v) in r[1..].iter_mut().zip(xs) {
                *dst = F::new(v);
            }
            rows.push(r);
        };
        if !self.sorts.first()?.is_empty() || self.classes.len() != self.supers.len() {
            return None;
        }
        let mut classes = std::collections::HashSet::new();
        if self.classes.first()?.as_str() != "type"
            || self
                .classes
                .iter()
                .any(|n| n.is_empty() || n.contains('+') || !classes.insert(n))
        {
            return None;
        }
        let mut sorts = std::collections::HashSet::new();
        if self
            .sorts
            .iter()
            .any(|s| !sorts.insert(s) || s.contains(&0) || s.windows(2).any(|p| p[0] >= p[1]))
        {
            return None;
        }
        let mut declarations = std::collections::HashSet::new();
        for (con, name, cls, req) in &self.arities {
            if !declarations.insert((*con, *cls))
                || name.contains('\0')
                || *cls as usize >= self.classes.len()
                || F::new(*con).as_u32() != *con
                || req.iter().any(|&s| s == 0 || s as usize > self.sorts.len())
            {
                return None;
            }
        }
        for (id, sup) in self.supers.iter().enumerate() {
            if !sup.contains(&(id as u32)) || sup.iter().any(|&v| v as usize >= self.classes.len())
            {
                return None;
            }
            for &v in sup {
                if self.supers[v as usize].iter().any(|x| !sup.contains(x)) {
                    return None;
                }
            }
        }
        let singleton = |c| {
            self.sorts
                .iter()
                .position(|s| s.as_slice() == [c])
                .map(|p| p as u32 + 1)
        };
        for (idx, s) in self.sorts.iter().enumerate() {
            let id = idx as u32 + 1;
            let mut names = s
                .iter()
                .map(|&c| self.classes.get(c as usize).map(String::as_str))
                .collect::<Option<Vec<_>>>()?;
            names.sort_unstable();
            let key = if names.is_empty() {
                "type".into()
            } else {
                names.join("+")
            };
            let (lo, hi) = symbol_fingerprint(&key);
            push(&[1, id, lo.as_u32(), hi.as_u32()]);
            for (j, req) in self.sorts.iter().enumerate() {
                if req
                    .iter()
                    .all(|c| s.iter().any(|&d| self.supers[d as usize].contains(c)))
                {
                    push(&[2, id, j as u32 + 1]);
                }
            }
            if s.len() > 1 && s.iter().all(|&c| singleton(c).is_some()) {
                push(&[5, id, s.len() as u32]);
                for (j, &class) in s.iter().enumerate() {
                    push(&[4, id, j as u32 + 1, singleton(class)?, u32::from(j == 0)]);
                }
            }
        }
        for (i, decl) in theory.types.iter().enumerate() {
            let name = super::spine::symbol(&decl.name, decl.arity);
            let (lo, hi) = symbol_fingerprint(&name);
            push(&[
                6,
                i as u32,
                lo.as_u32(),
                hi.as_u32(),
                decl.arity.min(2) as u32,
                u32::from(i == zkhol_hol::TCON_FUN.0 as usize),
            ]);
        }
        for (idx, rule) in self.rules().iter().enumerate() {
            if rule.sort == 0 {
                continue;
            }
            let req = &rule.args;
            let (lo, hi) = symbol_fingerprint(&rule.name);
            push(&[
                3,
                idx as u32,
                rule.con,
                lo.as_u32(),
                hi.as_u32(),
                rule.class,
                rule.sort,
                req.len() as u32,
                req.first().copied().unwrap_or(0),
                req.get(1).copied().unwrap_or(0),
            ]);
        }
        Some(rows)
    }

    pub(crate) fn validate(&self, steps: usize, theory: &crate::theory::Theory) -> bool {
        let mut ids = std::collections::HashSet::new();
        let mut defs = std::collections::HashMap::new();
        let mut count = 0usize;
        for call in &self.calls {
            if !ids.insert(call.trace) || F::new(call.trace).as_u32() != call.trace {
                return false;
            }
            let Some(function) = call.program.functions.get(call.function as usize) else {
                return false;
            };
            if let Some(old) = defs.insert(&function.name, (&call.program, call.function))
                && old != (&call.program, call.function)
            {
                return false;
            }
            let Some(gs) = vm::compile(call) else {
                return false;
            };
            count += gs
                .iter()
                .filter(|g| g[super::exec::EVENT] != F::ZERO)
                .count();
        }
        count == steps && self.facts(theory).is_some()
    }

    pub(crate) fn public_sum(
        &self,
        theory: &crate::theory::Theory,
        zeta: Ext4,
        alpha: Ext4,
        beta: Ext4,
    ) -> Ext4 {
        let mut sum = Ext4::ZERO;
        // Batch the public inversions, just as for private LogUp columns.
        // The gate descriptor is wider than a theory fact.
        let sum_rows = |bus, rows: &[&[F]]| {
            let denominators: Vec<_> = rows
                .iter()
                .map(|fields| {
                    let mut values = [Ext4::ZERO; super::exec::A - 1];
                    for (slot, &v) in values.iter_mut().zip(*fields) {
                        *slot = Ext4::from_base(v);
                    }
                    rlc_tuple(bus, &values[..fields.len()], alpha, beta)
                })
                .collect();
            Ext4::batch_inverse(&denominators).into_iter().sum::<Ext4>()
        };
        for chunk in self.facts(theory).unwrap_or_default().chunks(1024) {
            let rows: Vec<_> = chunk.iter().map(|r| &r[1..rom::MULT]).collect();
            sum += sum_rows(B::PublicRom, &rows);
        }
        for call in &self.calls {
            for chunk in vm::compile(call).unwrap_or_default().chunks(1024) {
                let rows: Vec<_> = chunk.iter().map(|r| &r[1..super::exec::A]).collect();
                sum += sum_rows(B::Gate, &rows);
            }
            if let Some(t) = call.conclusion() {
                sum -= rlc_tuple(
                    B::PublicCompute,
                    &[
                        Ext4::from_u32(call.trace),
                        Ext4::from_u32(call.function),
                        t.hash(zeta),
                    ],
                    alpha,
                    beta,
                )
                .inv();
            }
        }
        sum
    }
}
