use crate::cv::{CvArena, CvExpr, CvId, CvOp, CvProgram, CvVal};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use zkhol_field::BabyBear;
use zkhol_hol::{HolError, HolKernel, TermId, ThmId};

#[derive(Error, Debug)]
pub enum ComputeError {
    #[error("unknown CV function id {0}")]
    UnknownFn(u32),
    #[error("arity mismatch calling '{name}': expected {expected}, got {actual}")]
    ArityMismatch {
        name: String,
        expected: usize,
        actual: usize,
    },
    #[error("variable index {0} out of bounds")]
    VarOutOfBounds(usize),
    #[error("step budget exceeded ({0} steps)")]
    StepLimitExceeded(usize),
    #[error("arithmetic overflow outside BabyBear single-limb range (< 2^30)")]
    Overflow,
    #[error("HOL bridge error: {0}")]
    Hol(#[from] HolError),
}

/// Single step row in the verified computation coprocessor trace.
/// Every row satisfies exact degree <= 3 polynomial constraints in `ComputeChip`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComputeStepRow {
    pub trace_id: u32,
    pub step: u32,
    pub fn_id: u32,
    pub op: CvOp,
    pub arg0: u32,
    pub arg1: u32,
    pub out: u32,
    /// Auxiliary algebraic witness 0 (e.g., `borrow` bit for Sub, `quot` for Div/Mod, `inv(a-b)` for Eq).
    pub aux0: u32,
    /// Auxiliary algebraic witness 1 (e.g., `abs_diff` for Sub, `rem` for Div/Mod).
    pub aux1: u32,
}

/// Completed coprocessor evaluation trace linked to HOL+ proof step `COMPUTE_EVAL`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ComputeTrace {
    pub trace_id: u32,
    pub fn_id: u32,
    pub fn_name: String,
    pub inputs: Vec<u32>,
    pub output: u32,
    pub lhs_term_id: u32,
    pub rhs_term_id: u32,
    pub rows: Vec<ComputeStepRow>,
}

const MAX_LIMB: u64 = (1u64 << 30) - 1;

/// Call-by-value CV coprocessor evaluator with ZK trace generation.
pub struct CvEvaluator<'a> {
    program: &'a CvProgram,
    pub arena: CvArena,
    rows: Vec<ComputeStepRow>,
    trace_id: u32,
    max_steps: usize,
}

impl<'a> CvEvaluator<'a> {
    pub fn new(program: &'a CvProgram, trace_id: u32, max_steps: usize) -> Self {
        Self {
            program,
            arena: CvArena::new(),
            rows: Vec::new(),
            trace_id,
            max_steps,
        }
    }

    pub fn eval_call(
        &mut self,
        fn_id: u32,
        arg_nums: &[u32],
    ) -> Result<(CvId, ComputeTrace), ComputeError> {
        let f = self
            .program
            .functions
            .get(fn_id as usize)
            .ok_or(ComputeError::UnknownFn(fn_id))?;
        if f.arity != arg_nums.len() {
            return Err(ComputeError::ArityMismatch {
                name: f.name.clone(),
                expected: f.arity,
                actual: arg_nums.len(),
            });
        }
        let fn_name = f.name.clone();
        let arg_ids: Vec<CvId> = arg_nums.iter().map(|&v| self.arena.num(v)).collect();
        let res_id = self.call_fn(fn_id, &arg_ids)?;
        let out_num = self.arena.as_num(res_id);

        // Emit final CallRet bridge row summarizing (fn_id, arg0, arg1 -> out)
        let a0 = arg_nums.first().copied().unwrap_or(0);
        let a1 = arg_nums.get(1).copied().unwrap_or(0);
        self.emit(fn_id, CvOp::CallRet, a0, a1, out_num, 0, 0)?;

        let trace = ComputeTrace {
            trace_id: self.trace_id,
            fn_id,
            fn_name,
            inputs: arg_nums.to_vec(),
            output: out_num,
            lhs_term_id: 0,
            rhs_term_id: 0,
            rows: self.rows.clone(),
        };
        Ok((res_id, trace))
    }

    fn emit(
        &mut self,
        fn_id: u32,
        op: CvOp,
        arg0: u32,
        arg1: u32,
        out: u32,
        aux0: u32,
        aux1: u32,
    ) -> Result<(), ComputeError> {
        if self.rows.len() >= self.max_steps {
            return Err(ComputeError::StepLimitExceeded(self.max_steps));
        }
        let step = (self.rows.len() + 1) as u32;
        self.rows.push(ComputeStepRow {
            trace_id: self.trace_id,
            step,
            fn_id,
            op,
            arg0,
            arg1,
            out,
            aux0,
            aux1,
        });
        Ok(())
    }

    fn call_fn(&mut self, fn_id: u32, env: &[CvId]) -> Result<CvId, ComputeError> {
        let body = self
            .program
            .functions
            .get(fn_id as usize)
            .ok_or(ComputeError::UnknownFn(fn_id))?
            .body
            .clone();
        self.eval_expr(fn_id, &body, env)
    }

    fn eval_expr(&mut self, fn_id: u32, expr: &CvExpr, env: &[CvId]) -> Result<CvId, ComputeError> {
        match expr {
            CvExpr::Num(n) => {
                self.emit(fn_id, CvOp::Const, *n, 0, *n, 0, 0)?;
                Ok(self.arena.num(*n))
            }
            CvExpr::Var(idx) => env
                .get(*idx)
                .copied()
                .ok_or(ComputeError::VarOutOfBounds(*idx)),
            CvExpr::Add(a, b) => {
                let va = self.eval_expr(fn_id, a, env)?;
                let vb = self.eval_expr(fn_id, b, env)?;
                let x = self.arena.as_num(va);
                let y = self.arena.as_num(vb);
                let sum = (x as u64) + (y as u64);
                if sum > MAX_LIMB {
                    return Err(ComputeError::Overflow);
                }
                let out = sum as u32;
                self.emit(fn_id, CvOp::Add, x, y, out, 0, 0)?;
                Ok(self.arena.num(out))
            }
            CvExpr::Sub(a, b) => {
                let va = self.eval_expr(fn_id, a, env)?;
                let vb = self.eval_expr(fn_id, b, env)?;
                let x = self.arena.as_num(va);
                let y = self.arena.as_num(vb);
                let (out, borrow, abs_diff) = if x >= y {
                    (x - y, 0u32, x - y)
                } else {
                    (0u32, 1u32, y - x)
                };
                self.emit(fn_id, CvOp::Sub, x, y, out, borrow, abs_diff)?;
                Ok(self.arena.num(out))
            }
            CvExpr::Mul(a, b) => {
                let va = self.eval_expr(fn_id, a, env)?;
                let vb = self.eval_expr(fn_id, b, env)?;
                let x = self.arena.as_num(va);
                let y = self.arena.as_num(vb);
                let prod = (x as u64) * (y as u64);
                if prod > MAX_LIMB {
                    return Err(ComputeError::Overflow);
                }
                let out = prod as u32;
                self.emit(fn_id, CvOp::Mul, x, y, out, 0, 0)?;
                Ok(self.arena.num(out))
            }
            CvExpr::Div(a, b) => {
                let va = self.eval_expr(fn_id, a, env)?;
                let vb = self.eval_expr(fn_id, b, env)?;
                let x = self.arena.as_num(va);
                let y = self.arena.as_num(vb);
                let (q, r) = if y == 0 { (0, x) } else { (x / y, x % y) };
                self.emit(fn_id, CvOp::Div, x, y, q, q, r)?;
                Ok(self.arena.num(q))
            }
            CvExpr::Mod(a, b) => {
                let va = self.eval_expr(fn_id, a, env)?;
                let vb = self.eval_expr(fn_id, b, env)?;
                let x = self.arena.as_num(va);
                let y = self.arena.as_num(vb);
                let (q, r) = if y == 0 { (0, x) } else { (x / y, x % y) };
                self.emit(fn_id, CvOp::Mod, x, y, r, q, r)?;
                Ok(self.arena.num(r))
            }
            CvExpr::Lt(a, b) => {
                let va = self.eval_expr(fn_id, a, env)?;
                let vb = self.eval_expr(fn_id, b, env)?;
                let x = self.arena.as_num(va);
                let y = self.arena.as_num(vb);
                let (out, diff) = if x < y { (1u32, y - x - 1) } else { (0u32, x - y) };
                self.emit(fn_id, CvOp::Lt, x, y, out, diff, 0)?;
                Ok(self.arena.num(out))
            }
            CvExpr::Eq(a, b) => {
                let va = self.eval_expr(fn_id, a, env)?;
                let vb = self.eval_expr(fn_id, b, env)?;
                let x = self.arena.as_num(va);
                let y = self.arena.as_num(vb);
                let (out, inv_diff) = if x == y {
                    (1u32, 0u32)
                } else {
                    let diff = BabyBear::new(x) - BabyBear::new(y);
                    (0u32, diff.inv().as_u32())
                };
                self.emit(fn_id, CvOp::Eq, x, y, out, inv_diff, 0)?;
                Ok(self.arena.num(out))
            }
            CvExpr::Pair(a, b) => {
                let va = self.eval_expr(fn_id, a, env)?;
                let vb = self.eval_expr(fn_id, b, env)?;
                let pid = self.arena.pair(va, vb);
                self.emit(fn_id, CvOp::Pair, va.raw(), vb.raw(), pid.raw(), 0, 0)?;
                Ok(pid)
            }
            CvExpr::Fst(e) => {
                let ve = self.eval_expr(fn_id, e, env)?;
                let out = match self.arena.get(ve) {
                    CvVal::Pair(f, _) => f,
                    CvVal::Num(_) => self.arena.num(0),
                };
                self.emit(fn_id, CvOp::Fst, ve.raw(), 0, out.raw(), 0, 0)?;
                Ok(out)
            }
            CvExpr::Snd(e) => {
                let ve = self.eval_expr(fn_id, e, env)?;
                let out = match self.arena.get(ve) {
                    CvVal::Pair(_, s) => s,
                    CvVal::Num(_) => self.arena.num(0),
                };
                self.emit(fn_id, CvOp::Snd, ve.raw(), 0, out.raw(), 0, 0)?;
                Ok(out)
            }
            CvExpr::IsPair(e) => {
                let ve = self.eval_expr(fn_id, e, env)?;
                let flag = self.arena.is_pair(ve) as u32;
                self.emit(fn_id, CvOp::IsPair, ve.raw(), 0, flag, 0, 0)?;
                Ok(self.arena.num(flag))
            }
            CvExpr::If(cond, then_e, else_e) => {
                let vc = self.eval_expr(fn_id, cond, env)?;
                if self.arena.as_num(vc) != 0 {
                    self.eval_expr(fn_id, then_e, env)
                } else {
                    self.eval_expr(fn_id, else_e, env)
                }
            }
            CvExpr::Let(val_e, body_e) => {
                let vv = self.eval_expr(fn_id, val_e, env)?;
                let mut next_env = env.to_vec();
                next_env.push(vv);
                self.eval_expr(fn_id, body_e, &next_env)
            }
            CvExpr::Call(callee, args) => {
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(self.eval_expr(fn_id, a, env)?);
                }
                self.call_fn(*callee, &vals)
            }
        }
    }
}

/// Encode a natural number as a canonical HOL+ numeral constant `NUM_<n> : num`.
pub fn encode_num_term(kernel: &mut HolKernel, n: u32) -> TermId {
    let ty_num = kernel.types.ty_num;
    let name = format!("NUM_{n}");
    let cid = kernel.terms.declare_const(&name, ty_num, false);
    kernel.terms.mk_const(cid, ty_num)
}

/// Execute a verified CV function and bridge the result directly into `HolKernel`
/// as an official `COMPUTE_EVAL` theorem `|- fn arg0 ... = result`!
pub fn eval_and_bridge_to_hol(
    kernel: &mut HolKernel,
    program: &CvProgram,
    fn_id: u32,
    args: &[u32],
    trace_id: u32,
) -> Result<(ThmId, ComputeTrace), ComputeError> {
    let mut ev = CvEvaluator::new(program, trace_id, 1_000_000);
    let (_, mut trace) = ev.eval_call(fn_id, args)?;

    // Build curried HOL function type `num -> ... -> num`
    let ty_num = kernel.types.ty_num;
    let mut fn_ty = ty_num;
    for _ in 0..args.len() {
        fn_ty = kernel.types.mk_fun(ty_num, fn_ty);
    }
    let fn_const = kernel.terms.declare_const(&trace.fn_name, fn_ty, false);
    let mut lhs = kernel.terms.mk_const(fn_const, fn_ty);
    for &a in args {
        let a_tm = encode_num_term(kernel, a);
        lhs = kernel
            .terms
            .mk_comb(lhs, a_tm, &kernel.types, &kernel.sorts)?;
    }
    let rhs = encode_num_term(kernel, trace.output);

    trace.lhs_term_id = lhs.raw();
    trace.rhs_term_id = rhs.raw();
    if let Some(last) = trace.rows.last_mut() {
        if last.op == CvOp::CallRet {
            last.aux0 = lhs.raw();
            last.aux1 = rhs.raw();
        }
    }

    let thm_id = kernel.rule_compute_eval(lhs, rhs, trace_id, fn_id)?;
    Ok((thm_id, trace))
}
