//! Run the same generic AIR and slot definitions as the CPU with symbolic
//! field elements. Each expression becomes a typed CUDA local. The compiler
//! can keep base-field operations scalar and eliminate unused column loads.
use std::{
    cell::RefCell,
    fmt::{self, Write},
    iter::Sum,
    ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub},
};
use zkhol_field::{AirField, BabyBear, Ext4};
use zkhol_ir::{
    ChipKind,
    air::{ConstraintFolder, eval_air_with_buf},
    eval_chip_logup_slots,
};

// Emit dependencies on first use so the compiler can release input
// registers between constraints. Powers are common to the whole grid.
thread_local! {
    static LOCALS: RefCell<Vec<Option<Node>>> = const { RefCell::new(Vec::new()) };
}

enum Node {
    Input(String),
    Slot { column: usize, prefix: Option<Expr> },
    Binary(&'static str, Expr, Expr),
}

#[derive(Clone, Copy, PartialEq)]
enum Expr {
    One,
    Power(&'static str, usize),
    Local(usize),
}

// Keep even the permutation kernel within the 4 KiB argument limit.
// Reconstruct high powers from two entries in the parameter cache.
const LAMBDA_LIMIT: usize = 192;

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::One => write!(f, "1u"),
            Self::Power("lambda", k) if *k > LAMBDA_LIMIT => {
                write!(
                    f,
                    "mul(powers.lambda[{}],powers.lambda[{}])",
                    LAMBDA_LIMIT - 1,
                    k - LAMBDA_LIMIT - 1
                )
            }
            Self::Power(name, k) => write!(f, "powers.{name}[{}]", k - 1),
            Self::Local(i) => write!(f, "v{i}"),
        }
    }
}

fn local(node: Node) -> Expr {
    LOCALS.with_borrow_mut(|locals| {
        locals.push(Some(node));
        Expr::Local(locals.len() - 1)
    })
}

fn expr(code: impl Into<String>) -> Expr {
    local(Node::Input(code.into()))
}

#[derive(Default)]
struct Kernel {
    code: String,
    beta: usize,
    lambda: usize,
}

impl Kernel {
    fn emit(&mut self, e: Expr) {
        match e {
            Expr::One => (),
            Expr::Power("beta", k) => self.beta = self.beta.max(k),
            Expr::Power("lambda", k) => {
                assert!(k <= 2 * LAMBDA_LIMIT);
                self.lambda = self.lambda.max(k.min(LAMBDA_LIMIT));
            }
            Expr::Power(..) => unreachable!(),
            Expr::Local(i) => match LOCALS.with_borrow_mut(|l| l[i].take()) {
                None => (),
                Some(Node::Input(input)) => {
                    writeln!(self.code, "const auto {e} = {input};").unwrap()
                }
                Some(Node::Slot { column, prefix }) => {
                    writeln!(self.code, "const auto {e} = r.aux({column},i);").unwrap();
                    if let Some(sum) = prefix {
                        self.emit(sum);
                    }
                }
                Some(Node::Binary(op, a, b)) => {
                    self.emit(a);
                    self.emit(b);
                    writeln!(self.code, "const auto {e} = {op}({a},{b});").unwrap();
                }
            },
        }
    }
}

impl Expr {
    fn operands(self, op: &str) -> Option<(Self, Self)> {
        let Self::Local(i) = self else { return None };
        LOCALS.with_borrow(|locals| match &locals[i] {
            Some(Node::Binary(name, a, b)) if *name == op => Some((*a, *b)),
            _ => None,
        })
    }

    fn weighted_row(self, inv_zh: Self) -> Option<(Self, Self)> {
        let (weight, value) = match self.operands("mul") {
            Some((w @ Self::Power("lambda", _), v)) => (w, v),
            _ => (Self::One, self),
        };
        let (c, d) = value.operands("mul")?;
        (d == inv_zh).then_some((weight, c))
    }

    // Combine consecutive LogUp constraints with the same slot q:
    // L^k (q*d - m) + L^(k+1) (g*q) = L^k (q*(d + L*g) - m).
    // Check both the expression shape and the exact challenge powers.
    fn combine_slot(self, weight: Self, next: Self, inv_zh: Self) -> Option<Self> {
        let (next_weight, next_value) = next.weighted_row(inv_zh)?;
        let lambda = Self::Power("lambda", 1);
        let (product, mult) = self.operands("sub")?;
        let (q, denom) = product.operands("mul")?;
        let (gate, other) = next_value.operands("mul")?;
        if q == other && next_weight == weight * lambda {
            Some(q * (denom + lambda * gate) - mult)
        } else {
            None
        }
    }

    // Factor the common vanishing polynomial inverse out of the sum.
    // Terms with a different shape or denominator pass through unchanged.
    fn factor_zh(mut self, inv_zh: Self) -> Self {
        let mut terms = Vec::new();
        while let Some((acc, term)) = self.operands("add") {
            terms.push(term);
            self = acc;
        }
        let mut numerator = Self::from_u32(0);
        while let Some(term) = terms.pop() {
            if let Some((weight, mut c)) = term.weighted_row(inv_zh) {
                if let Some(&next) = terms.last()
                    && let Some(combined) = c.combine_slot(weight, next, inv_zh)
                {
                    c = combined;
                    terms.pop();
                }
                numerator += weight * c;
            } else {
                self += term;
            }
        }
        // Emit the row constraints before the boundary terms. This avoids
        // loading all LogUp slots at the start of the kernel.
        numerator * inv_zh + self
    }
}

impl AirField for Expr {
    fn from_base(x: BabyBear) -> Self {
        if x == BabyBear::ONE {
            Self::One
        } else {
            expr(format!("{}u", x.0))
        }
    }
    fn from_ext(x: Ext4) -> Self {
        let [a, b, c, d] = x.0.map(|v| v.0);
        expr(format!("Ext{{{a}u,{b}u,{c}u,{d}u}}"))
    }
}
impl Add for Expr {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        local(Node::Binary("add", self, rhs))
    }
}
impl Sub for Expr {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        local(Node::Binary("sub", self, rhs))
    }
}
impl Neg for Expr {
    type Output = Self;
    fn neg(self) -> Self {
        Self::from_u32(0) - self
    }
}
impl Mul for Expr {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::One, x) | (x, Self::One) => x,
            (Self::Power(x, i), Self::Power(y, j)) if x == y => Self::Power(x, i + j),
            _ => local(Node::Binary("mul", self, rhs)),
        }
    }
}
impl AddAssign for Expr {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}
impl MulAssign for Expr {
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}
impl Sum for Expr {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        // Accumulate the row sum as each LogUp slot is loaded. Otherwise
        // all four coordinates of every slot stay live until the transition.
        iter.fold(Self::from_u32(0), |acc, value| {
            let sum = acc + value;
            if let Self::Local(i) = value {
                LOCALS.with_borrow_mut(|locals| {
                    if let Some(Node::Slot { prefix, .. }) = &mut locals[i] {
                        *prefix = Some(sum);
                    }
                });
            }
            sum
        })
    }
}

fn kernel(chip: ChipKind, logup: bool, code: &mut String) -> (usize, usize) {
    let m = chip.num_cols();
    let d = chip.num_aux_digests();
    let a = chip.num_aux_cols() / 4;
    let cur: Vec<_> = (0..m).map(|k| expr(format!("r.main({k},i)"))).collect();
    let aux: Vec<_> = (0..if logup { d } else { a })
        .map(|k| {
            if (d..a - 1).contains(&k) {
                local(Node::Slot {
                    column: k,
                    prefix: None,
                })
            } else {
                expr(format!("r.aux({k},i)"))
            }
        })
        .collect();
    let alpha = expr("r.alpha");
    let beta = Expr::Power("beta", 1);
    let mut body = Kernel::default();
    if logup {
        let slots = eval_chip_logup_slots(chip, &cur, &aux, alpha, beta);
        assert_eq!(slots.len(), chip.num_logup_slots());
        for (k, s) in slots.iter().enumerate() {
            for e in [s.gate, s.mult, s.denom] {
                body.emit(e);
            }
            writeln!(
                body.code,
                "r.slot({},i,{},{},{});",
                d + k,
                s.gate,
                s.mult,
                s.denom
            )
            .unwrap();
        }
    } else {
        let next: Vec<_> = (0..m).map(|k| expr(format!("r.main({k},j)"))).collect();
        let phi = expr(format!("r.aux({},j)", a - 1));
        let mut f = ConstraintFolder {
            x: expr("x"),
            g_last: expr("r.last"),
            inv_zh: expr("den.zh"),
            inv_first: expr("den.first"),
            inv_last: expr("den.last"),
            lambda: Expr::Power("lambda", 1),
            lambda_pow: Expr::from_u32(1),
            acc: Expr::from_u32(0),
        };
        eval_air_with_buf(
            chip,
            &cur,
            &next,
            &aux,
            phi,
            expr("r.claim"),
            expr("r.zeta"),
            alpha,
            beta,
            &mut f,
            &mut Vec::new(),
        );
        f.acc = f.acc.factor_zh(f.inv_zh);
        body.emit(f.acc);
        writeln!(body.code, "r.out[i] = {};", f.acc).unwrap();
    }
    let name = if logup { "slots" } else { "air" };
    let b = body.beta.max(1);
    let l = body.lambda.max(1);
    writeln!(
        code,
        "__global__ void {name}_{}(Rows r, Powers<{b},{l}> powers) {{",
        chip as u8
    )
    .unwrap();
    code.push_str("unsigned i = blockIdx.x*blockDim.x+threadIdx.x; if(i>=r.n) return;\n");
    if !logup {
        code.push_str("unsigned j=(i+r.blowup)%r.stride; unsigned x=r.points[i];\n");
        code.push_str("const auto den=denominators(x,r.domain,r.last);\n");
    }
    LOCALS.with_borrow_mut(Vec::clear);
    code.push_str(&body.code);
    code.push_str("}\n");
    (b, l)
}

pub fn generate() -> String {
    let mut code = String::new();
    let mut dispatch = String::new();
    for chip in ChipKind::ALL {
        let id = chip as u8;
        let (ab, al) = kernel(chip, false, &mut code);
        let (sb, sl) = kernel(chip, true, &mut code);
        writeln!(
            dispatch,
            "case {id}: if (main != {} || aux != {} || digests != {}) return cudaErrorInvalidValue;
            if (logup) slots_{id}<<<grid,threads,0,stream>>>(r, make_powers<{sb},{sl}>(r));
            else air_{id}<<<grid,threads,0,stream>>>(r, make_powers<{ab},{al}>(r));
            break;",
            chip.num_cols(),
            chip.num_aux_cols(),
            4 * chip.num_aux_digests()
        )
        .unwrap();
    }
    code.push_str(
        "cudaError_t launch_rows(cudaStream_t stream, Rows r, unsigned chip, unsigned main,
                   unsigned aux, unsigned digests, bool logup, unsigned threads) {
                   unsigned grid=(r.n+threads-1)/threads; switch(chip) {\n",
    );
    code.push_str(&dispatch);
    code.push_str("default: return cudaErrorInvalidValue; } return cudaGetLastError(); }\n");
    code
}
