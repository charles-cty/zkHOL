use serde::{Deserialize, Serialize};
use zkhol_store::{HashConsDag, NodeId};

pub type CvId = NodeId;

/// Universal binary-tree / natural-number value domain `cv` (from "Fast, Verified Computation for HOL ITPs").
/// All HOL datatypes (`num`, `bool`, `pair`, `list`, trees, bitvectors) embed bijectively into `CvVal`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CvVal {
    /// Natural number (restricted to BabyBear-friendly range < 2^30 for single-limb ZK arithmetic).
    Num(u32),
    /// Hash-consed pair `(fst, snd)`.
    Pair(CvId, CvId),
}

/// Hash-consed arena of `CvVal` values.
#[derive(Clone, Debug, Default)]
pub struct CvArena {
    pub dag: HashConsDag<CvVal>,
}

impl CvArena {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn num(&mut self, v: u32) -> CvId {
        self.dag.intern(CvVal::Num(v))
    }

    pub fn pair(&mut self, a: CvId, b: CvId) -> CvId {
        self.dag.intern(CvVal::Pair(a, b))
    }

    pub fn get(&self, id: CvId) -> CvVal {
        *self.dag.get(id)
    }

    pub fn as_num(&self, id: CvId) -> u32 {
        match *self.dag.get(id) {
            CvVal::Num(v) => v,
            CvVal::Pair(_, _) => 0, // HOL cv_compute convention: non-num treated as 0 in arithmetic
        }
    }

    pub fn is_pair(&self, id: CvId) -> bool {
        matches!(*self.dag.get(id), CvVal::Pair(_, _))
    }
}

/// Coprocessor primitive opcode tags (directly matched by selectors in `ComputeChip`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum CvOp {
    Const = 1,
    Add = 2,
    Sub = 3,    // HOL monus: max(0, a - b)
    Mul = 4,
    Div = 5,
    Mod = 6,
    Lt = 7,
    Eq = 8,
    Pair = 9,
    Fst = 10,
    Snd = 11,
    IsPair = 12,
    CallRet = 13,
    CallSite = 14,
}

/// Functional call-by-value expression language compiled from HOL+ equational definitions.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CvExpr {
    Num(u32),
    Var(usize),
    Add(Box<CvExpr>, Box<CvExpr>),
    Sub(Box<CvExpr>, Box<CvExpr>),
    Mul(Box<CvExpr>, Box<CvExpr>),
    Div(Box<CvExpr>, Box<CvExpr>),
    Mod(Box<CvExpr>, Box<CvExpr>),
    Lt(Box<CvExpr>, Box<CvExpr>),
    Eq(Box<CvExpr>, Box<CvExpr>),
    Pair(Box<CvExpr>, Box<CvExpr>),
    Fst(Box<CvExpr>),
    Snd(Box<CvExpr>),
    IsPair(Box<CvExpr>),
    If(Box<CvExpr>, Box<CvExpr>, Box<CvExpr>),
    Let(Box<CvExpr>, Box<CvExpr>),
    Call(u32, Vec<CvExpr>),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CvFn {
    pub id: u32,
    pub name: String,
    pub arity: usize,
    pub body: CvExpr,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CvProgram {
    pub functions: Vec<CvFn>,
}

impl CvProgram {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_fn(&mut self, name: impl Into<String>, arity: usize, body: CvExpr) -> u32 {
        let id = self.functions.len() as u32;
        self.functions.push(CvFn {
            id,
            name: name.into(),
            arity,
            body,
        });
        id
    }

    /// Standard benchmark function: `fib(n)` using iterative tail-call helper `fib_acc(n, a, b)`.
    pub fn with_fib() -> (Self, u32) {
        let mut p = Self::new();
        // fn 0: fib_acc(n, a, b) = if n == 0 then a else fib_acc(n - 1, b, a + b)
        let body_acc = CvExpr::If(
            Box::new(CvExpr::Eq(Box::new(CvExpr::Var(0)), Box::new(CvExpr::Num(0)))),
            Box::new(CvExpr::Var(1)),
            Box::new(CvExpr::Call(
                0,
                vec![
                    CvExpr::Sub(Box::new(CvExpr::Var(0)), Box::new(CvExpr::Num(1))),
                    CvExpr::Var(2),
                    CvExpr::Add(Box::new(CvExpr::Var(1)), Box::new(CvExpr::Var(2))),
                ],
            )),
        );
        p.add_fn("fib_acc", 3, body_acc);

        // fn 1: fib(n) = fib_acc(n, 0, 1)
        let fib_id = p.add_fn(
            "fib",
            1,
            CvExpr::Call(0, vec![CvExpr::Var(0), CvExpr::Num(0), CvExpr::Num(1)]),
        );
        (p, fib_id)
    }

    /// Standard benchmark function: `gcd(a, b)`.
    pub fn with_gcd() -> (Self, u32) {
        let mut p = Self::new();
        let body = CvExpr::If(
            Box::new(CvExpr::Eq(Box::new(CvExpr::Var(1)), Box::new(CvExpr::Num(0)))),
            Box::new(CvExpr::Var(0)),
            Box::new(CvExpr::Call(
                0,
                vec![
                    CvExpr::Var(1),
                    CvExpr::Mod(Box::new(CvExpr::Var(0)), Box::new(CvExpr::Var(1))),
                ],
            )),
        );
        let gcd_id = p.add_fn("gcd", 2, body);
        (p, gcd_id)
    }

    /// Standard benchmark function: `fact(n)`.
    pub fn with_fact() -> (Self, u32) {
        let mut p = Self::new();
        let body = CvExpr::If(
            Box::new(CvExpr::Eq(Box::new(CvExpr::Var(0)), Box::new(CvExpr::Num(0)))),
            Box::new(CvExpr::Num(1)),
            Box::new(CvExpr::Mul(
                Box::new(CvExpr::Var(0)),
                Box::new(CvExpr::Call(
                    0,
                    vec![CvExpr::Sub(Box::new(CvExpr::Var(0)), Box::new(CvExpr::Num(1)))],
                )),
            )),
        );
        let fact_id = p.add_fn("fact", 1, body);
        (p, fact_id)
    }
}
