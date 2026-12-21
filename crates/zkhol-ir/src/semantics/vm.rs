//! Compile public CV syntax and a branch path to SSA wiring, not values.
//! Only the prover fills A/B/C/OUT. All emitted instructions are matched
//! one-for-one with the arithmetic table, including their frame and clock.
use super::{B, Check, Emit, F, Flow::*, K, exec as e, nat as n, public::Call};
use crate::compute_cols as c;
use std::rc::Rc;
#[cfg(feature = "lowering")]
use zkhol_compute::ComputeTrace;
use zkhol_compute::{CvExpr as X, CvOp as Op};
use zkhol_field::AirField;

type Gate = [F; e::WIDTH];
#[derive(Clone, Default)]
struct Value {
    wire: usize,
    pair: Option<Rc<(Value, Value)>>,
}
struct Compiler<'a> {
    call: &'a Call,
    gates: Vec<Gate>,
    step: u32,
    frame: u32,
    branch: usize,
    fuel: usize,
}
impl Compiler<'_> {
    fn gate(
        &mut self,
        event: Option<(u32, u32, Op, bool)>,
        inputs: [usize; 3],
        fixed: Option<u32>,
        copy: bool,
        check: bool,
    ) -> Value {
        let mut r = [F::ZERO; e::WIDTH];
        r[0] = F::ONE;
        r[e::TRACE] = F::new(self.call.trace);
        if let Some((frame, function, op, top)) = event {
            self.step += 1;
            r[e::STEP] = F::new(self.step);
            r[e::FRAME] = F::new(frame);
            r[e::FN] = F::new(function);
            r[e::OP] = F::new(op as u32);
            r[e::TOP] = F::from(top);
            r[e::EVENT] = F::ONE;
        }
        r[e::RA..=e::RC].copy_from_slice(&inputs.map(F::from));
        r[e::FIX] = F::from(fixed.is_some());
        r[e::IMM] = F::new(fixed.unwrap_or(0));
        r[e::COPY] = F::from(copy);
        r[e::CHECK] = F::from(check);
        let wire = self.gates.len();
        r[e::RD] = F::from(wire);
        self.gates.push(r);
        Value { wire, pair: None }
    }
    fn function(&mut self, id: u32, env: &[Value], depth: usize) -> Option<Value> {
        let def = self.call.program.functions.get(id as usize)?;
        if def.id != id || def.arity != env.len() {
            return None;
        }
        self.frame += 1;
        let frame = self.frame;
        let result = self.expr(&def.body, env, frame, id, depth)?;
        let args = [
            env.first().map_or(0, |x| x.wire),
            env.get(1).map_or(0, |x| x.wire),
            result.wire,
        ];
        let mut v = self.gate(
            Some((frame, id, Op::CallRet, frame == 1)),
            args,
            if frame == 1 {
                Some(self.call.output)
            } else {
                None
            },
            true,
            false,
        );
        if frame != 1 {
            v = self.gate(
                Some((frame, id, Op::CallSite, false)),
                [args[0], args[1], v.wire],
                None,
                true,
                false,
            );
        }
        v.pair = result.pair;
        Some(v)
    }
    fn expr(&mut self, x: &X, env: &[Value], frame: u32, id: u32, depth: usize) -> Option<Value> {
        if depth > 256 {
            return None;
        }
        self.fuel = self.fuel.checked_sub(1)?;
        let event = |op| Some((frame, id, op, false));
        let sub = |this: &mut Self, y: &X| this.expr(y, env, frame, id, depth + 1);
        Some(match x {
            X::Num(n) => {
                if *n >= 1 << 30 {
                    return None;
                }
                let lit = self.gate(None, [0; 3], Some(*n), false, false);
                self.gate(event(Op::Const), [lit.wire, 0, 0], Some(*n), false, false)
            }
            X::Var(index) => env.get(*index)?.clone(),
            X::Let(value, body) => {
                let mut scope = env.to_vec();
                scope.push(sub(self, value)?);
                self.expr(body, &scope, frame, id, depth + 1)?
            }
            X::If(cond, t, f) => {
                let pred = sub(self, cond)?;
                let taken = *self.call.branches.get(self.branch)?;
                self.branch += 1;
                self.gate(None, [pred.wire, 0, 0], Some(taken as u32), false, true);
                sub(self, if taken { t } else { f })?
            }
            X::Call(callee, args) => {
                let vals = args
                    .iter()
                    .map(|arg| sub(self, arg))
                    .collect::<Option<Vec<_>>>()?;
                self.function(*callee, &vals, depth + 1)?
            }
            X::Pair(a, b) => {
                let (l, r) = (sub(self, a)?, sub(self, b)?);
                let mut v = self.gate(event(Op::Pair), [l.wire, r.wire, 0], Some(0), false, false);
                v.pair = Some(Rc::new((l, r)));
                v
            }
            X::Fst(y) | X::Snd(y) | X::IsPair(y) => {
                let v = sub(self, y)?;
                if matches!(x, X::IsPair(_)) {
                    self.gate(
                        event(Op::IsPair),
                        [v.wire, 0, 0],
                        Some(v.pair.is_some() as u32),
                        false,
                        false,
                    )
                } else {
                    let first = matches!(x, X::Fst(_));
                    let field = v
                        .pair
                        .as_ref()
                        .map(|p| if first { p.0.clone() } else { p.1.clone() })
                        .unwrap_or_default();
                    let mut out = self.gate(
                        event(if first { Op::Fst } else { Op::Snd }),
                        [v.wire, 0, field.wire],
                        None,
                        true,
                        false,
                    );
                    out.pair = field.pair;
                    out
                }
            }
            X::Add(a, b)
            | X::Sub(a, b)
            | X::Mul(a, b)
            | X::Div(a, b)
            | X::Mod(a, b)
            | X::Lt(a, b)
            | X::Eq(a, b) => {
                let op = match x {
                    X::Add(..) => Op::Add,
                    X::Sub(..) => Op::Sub,
                    X::Mul(..) => Op::Mul,
                    X::Div(..) => Op::Div,
                    X::Mod(..) => Op::Mod,
                    X::Lt(..) => Op::Lt,
                    _ => Op::Eq,
                };
                let (l, r) = (sub(self, a)?, sub(self, b)?);
                self.gate(event(op), [l.wire, r.wire, 0], None, false, false)
            }
        })
    }
}

pub(super) fn compile(call: &Call) -> Option<Vec<Gate>> {
    if call.output >= 1 << 30
        || call.inputs.iter().any(|&v| v >= 1 << 30)
        || call.inputs.len() > 256
    {
        return None;
    }
    let mut compiler = Compiler {
        call,
        gates: vec![],
        frame: 0,
        step: 0,
        branch: 0,
        fuel: 1_000_000,
    };
    compiler.gate(None, [0; 3], Some(0), false, false);
    let env = call
        .inputs
        .iter()
        .map(|&v| compiler.gate(None, [0; 3], Some(v), false, false))
        .collect::<Vec<_>>();
    compiler.function(call.function, &env, 0)?;
    if compiler.branch != call.branches.len() {
        return None;
    }
    let mut gates = compiler.gates;
    for i in 0..gates.len() {
        for j in e::RA..=e::RC {
            let source = gates[i][j].as_u32() as usize;
            gates[source][e::MULT] += F::ONE;
        }
    }
    Some(gates)
}

#[cfg(feature = "lowering")]
pub(super) fn fill(call: &Call, trace: &ComputeTrace) -> Vec<Gate> {
    let mut gates = compile(call).unwrap_or_default();
    for i in 0..gates.len() {
        let mut r = gates[i];
        for j in 0..3 {
            r[e::A + j] = gates[r[e::RA + j].as_u32() as usize][e::OUT];
        }
        r[e::OUT] = if r[e::EVENT] == F::ONE {
            trace
                .rows
                .get(r[e::STEP].as_u32() as usize - 1)
                .map_or(F::ZERO, |s| F::new(s.out))
        } else {
            r[e::IMM]
        };
        if r[e::CHECK] == F::ONE && !r[e::A].is_zero() {
            r[e::INV] = r[e::A].inv();
        }
        gates[i] = r;
    }
    gates
}

// For each nontrivial natural equation a*b+c=d check the low and high
// base-2^15 digits separately. The high-high product must vanish.
fn equations<E: AirField>(r: &[E], mut push: impl FnMut(E, [E; 4])) {
    let (one, z) = (E::from_u32(1), E::from_u32(0));
    let (x, y, d, a, b) = (r[c::ARG0], r[c::ARG1], r[c::OUT], r[c::AUX0], r[c::AUX1]);
    push(r[c::IS_ADD], [x, one, y, d]);
    push(r[c::IS_MUL], [x, y, z, d]);
    push(r[c::IS_DIVMOD], [a, y, b, x]);
    push(r[c::IS_DIV_NZ], [b, one, r[c::RANGE_VAL], y - one]);
    for (gate, borrow, gap) in [(r[c::IS_SUB], a, b), (r[c::IS_LT], d, a)] {
        push(
            gate,
            [y + borrow * (x - y), one, gap, x + borrow * (y - x - one)],
        );
    }
}
#[cfg(feature = "lowering")]
pub(super) fn naturals(r: &[F]) -> Vec<[F; n::WIDTH]> {
    let mut rows = Vec::new();
    // Use scalar extension arithmetic to share the exact lookup expressions.
    let ext: Vec<_> = r
        .iter()
        .copied()
        .map(zkhol_field::Ext4::from_base)
        .collect();
    equations(&ext, |gate, args| {
        if gate.is_zero() {
            return;
        }
        let mut row = [F::ZERO; n::WIDTH];
        row[0] = F::ONE;
        let vals = args.map(|v| v.0[0].as_u32());
        for (i, v) in vals.into_iter().enumerate() {
            row[n::A + i] = F::new(v);
            for (j, shift) in [0, 8, 15, 23].into_iter().enumerate() {
                row[n::A0 + i * 4 + j] = F::new((v >> shift) & if j % 2 == 0 { 255 } else { 127 });
            }
        }
        let low = |i: usize| vals[i] & 32767;
        let carry = (low(0) * low(1) + low(2)) >> 15;
        row[n::CARRY] = F::new(carry);
        row[n::K0] = F::new(carry & 255);
        row[n::K1] = F::new(carry >> 8);
        rows.push(row);
    });
    rows
}

pub(super) fn links<E: AirField>(k: K, r: &[E], emit: &mut Emit<E>) {
    let a = r[0];
    match k {
        K::ComputeTable => {
            emit(
                B::InstructionEvent,
                a,
                &[
                    r[c::TRACE_ID],
                    r[c::STEP],
                    r[c::CALL_ID],
                    r[c::FN_ID],
                    r[c::OP_TAG],
                    r[c::IS_TOP_BRIDGE],
                    r[c::ARG0],
                    r[c::ARG1],
                    r[c::OUT],
                ],
                Read,
            );
            equations(r, |g, args| emit(B::NatEquation, g, &args, Read));
        }
        K::Execution => {
            let trace = r[e::TRACE];
            emit(B::Gate, a, &r[1..e::A], Read);
            for j in 0..3 {
                emit(B::Wire, a, &[trace, r[e::RA + j], r[e::A + j]], Read);
            }
            emit(B::Wire, a, &[trace, r[e::RD], r[e::OUT]], Write(e::MULT));
            let x = r[e::A];
            emit(
                B::InstructionEvent,
                r[e::EVENT],
                &[
                    trace,
                    r[e::STEP],
                    r[e::FRAME],
                    r[e::FN],
                    r[e::OP],
                    r[e::TOP],
                    x,
                    r[e::B],
                    r[e::OUT],
                ],
                Once,
            );
        }
        K::NatEquation => {
            emit(B::NatEquation, a, &r[n::A..=n::D], Once);
            for (idx, &b) in r[n::A0..=n::K1].iter().enumerate() {
                emit(B::Range8, a, &[b], Read);
                if idx % 2 == 1 {
                    emit(B::Range8, a, &[b + b], Read);
                }
            }
        }
        _ => {}
    }
}

pub(super) fn constraints<E: AirField>(k: K, r: &[E], f: &mut impl Check<E>) {
    let c = E::from_u32;
    let one = c(1);
    if k == K::Execution {
        f.zero(r[e::FIX] * (r[e::OUT] - r[e::IMM]));
        f.zero(r[e::COPY] * (r[e::OUT] - r[e::C]));
        f.zero(r[e::CHECK] * (r[e::A] * r[e::INV] - r[e::IMM]));
        f.zero(r[e::CHECK] * (one - r[e::IMM]) * r[e::A]);
    }
    if k == K::NatEquation {
        let limb = |i: usize| r[i] + c(256) * r[i + 1];
        let base = c(32768);
        for j in 0..4 {
            let i = n::A0 + j * 4;
            f.zero(r[n::A + j] - limb(i) - base * limb(i + 2));
        }
        f.zero(r[n::CARRY] - limb(n::K0));
        f.zero(limb(n::A2) * limb(n::B2));
        f.zero(limb(n::A0) * limb(n::B0) + limb(n::C0) - limb(n::D0) - base * r[n::CARRY]);
        f.zero(
            limb(n::A0) * limb(n::B2) + limb(n::A2) * limb(n::B0) + limb(n::C2) + r[n::CARRY]
                - limb(n::D2),
        );
    }
}
