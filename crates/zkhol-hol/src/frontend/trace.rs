use super::{ScriptResult, define_type, lookup_thm};
use crate::{HolError, HolKernel, TermId, TermKey, ThmId, TypeId, TypeKey};
use hashbrown::{HashMap, HashSet};

fn error(message: impl Into<String>) -> HolError {
    HolError::ParseError(message.into())
}

// Only the HOL Light profile uses percent escapes. Legacy traces keep literal names.
fn decode(token: &str) -> Result<String, HolError> {
    let mut out = Vec::new();
    let mut bytes = token.bytes();
    while let Some(b) = bytes.next() {
        let value = if b == b'%' {
            let mut digit = || {
                bytes
                    .next()
                    .and_then(|b| (b as char).to_digit(16))
                    .ok_or_else(|| error("invalid percent escape"))
            };
            (digit()? * 16 + digit()?) as u8
        } else {
            b
        };
        if value == 0 {
            return Err(error("NUL in name"));
        }
        out.push(value);
    }
    String::from_utf8(out).map_err(|_| error("invalid UTF-8"))
}

#[derive(Default)]
struct Trace {
    types: HashMap<String, TypeId>,
    terms: HashMap<String, TermId>,
    thms: HashMap<String, ThmId>,
    exports: Vec<(String, ThmId)>,
    ids: HashSet<String>,
    light: bool,
}

impl Trace {
    fn ty(&self, id: &str) -> Result<TypeId, HolError> {
        self.types
            .get(id)
            .copied()
            .ok_or_else(|| error(format!("unknown type ID {id}")))
    }

    fn tm(&self, id: &str) -> Result<TermId, HolError> {
        self.terms
            .get(id)
            .copied()
            .ok_or_else(|| error(format!("unknown term ID {id}")))
    }

    // fusion.ml starts with bool, fun and equality. Keep all later declarations
    // separate from the native HOL+ symbols used by the computation backend.
    fn symbol(&self, name: &str, is_type: bool) -> String {
        if self.light && !matches!((is_type, name), (true, "bool" | "fun") | (false, "=")) {
            format!("hol_light.{name}")
        } else {
            name.to_owned()
        }
    }

    fn reserve(&mut self, id: &str) -> Result<(), HolError> {
        if !self.ids.insert(id.into()) {
            return Err(error(format!("duplicate ID {id}")));
        }
        Ok(())
    }

    fn line(&mut self, k: &mut HolKernel, words: &[&str]) -> Result<(), HolError> {
        let (id, op, args) = match words {
            ["EXPORT", p] | ["EXPORT", p, _] => {
                let th = lookup_thm(&self.thms, p)?;
                let name = words.last().unwrap().to_string();
                if self.exports.iter().any(|(n, t)| *n == name || *t == th) {
                    return Err(error("duplicate export"));
                }
                self.exports.push((name, th));
                return Ok(());
            }
            ["CHECK", p, c, hs @ ..] => {
                let step = k.get_thm(lookup_thm(&self.thms, p)?);
                let expected = hs
                    .iter()
                    .map(|h| self.tm(h))
                    .collect::<Result<HashSet<_>, _>>()?;
                let actual = k.hyps.to_vec(step.hyps).into_iter().collect::<HashSet<_>>();
                if self.tm(c)? != step.concl || actual != expected {
                    return Err(error(format!("source judgement mismatch for {p}")));
                }
                return Ok(());
            }
            ["NEW_TYPE", n, arity] => {
                let n = self.symbol(n, true);
                if k.types.lookup_tcon(&n).is_some() {
                    return Err(error(format!("type {n} already declared")));
                }
                let arity = arity.parse().map_err(|_| error("invalid type arity"))?;
                k.types.declare_tcon(&n, arity, false);
                return Ok(());
            }
            ["NEW_CONSTANT", n, ty] => {
                let n = self.symbol(n, false);
                if k.terms.lookup_const(&n).is_some() {
                    return Err(error(format!("constant {n} already declared")));
                }
                k.terms.declare_const(&n, self.ty(ty)?, false);
                return Ok(());
            }
            [id, "=", op, args @ ..] => (*id, *op, args),
            _ => {
                return Err(error(
                    "expected a declaration, id = OP args, CHECK or EXPORT",
                ));
            }
        };
        self.reserve(id)?;
        let th = |name: &str| lookup_thm(&self.thms, name);
        let theorem = match (op, args) {
            ("TYVAR", [n]) => {
                self.types
                    .insert(id.into(), k.types.mk_tvar(n, k.sorts.top_sort));
                return Ok(());
            }
            ("TYAPP", [n, args @ ..]) => {
                let n = self.symbol(n, true);
                let con = k.types.lookup_tcon(&n).ok_or(HolError::UnknownSymbol(n))?;
                let args = args.iter().map(|a| self.ty(a)).collect::<Result<_, _>>()?;
                self.types.insert(id.into(), k.types.mk_tcon(con, args)?);
                return Ok(());
            }
            ("VAR" | "CONST" | "COMB" | "EQ" | "ABS", _) => {
                let t = match (op, args) {
                    ("VAR", [n, t]) => k.terms.mk_fvar(n, self.ty(t)?),
                    ("CONST", [n, t]) => {
                        let n = self.symbol(n, false);
                        let cid = k
                            .terms
                            .lookup_const(&n)
                            .ok_or_else(|| HolError::UnknownSymbol(n.clone()))?;
                        let ty = self.ty(t)?;
                        if k.types
                            .match_type(k.terms.const_info(cid).poly_ty, ty)
                            .is_none()
                        {
                            return Err(error(format!("invalid type instance for {n}")));
                        }
                        k.terms.mk_const(cid, ty)
                    }
                    ("COMB", [f, x]) => {
                        k.terms
                            .mk_comb(self.tm(f)?, self.tm(x)?, &k.types, &k.sorts)?
                    }
                    ("EQ", [x, y]) => {
                        k.terms
                            .mk_eq(self.tm(x)?, self.tm(y)?, &mut k.types, &k.sorts)?
                    }
                    ("ABS", [v, t, b]) => {
                        let name = k.terms.intern_var_name(v);
                        k.terms
                            .mk_abs_var(name, self.ty(t)?, self.tm(b)?, &mut k.types)
                    }
                    _ => return Err(error(format!("invalid arguments to {op}"))),
                };
                self.terms.insert(id.into(), t);
                return Ok(());
            }
            ("REFL", [x]) => k.rule_refl(self.tm(x)?)?,
            ("TRANS", [a, b]) => k.rule_trans(th(a)?, th(b)?)?,
            ("MK_COMB", [a, b]) => k.rule_mk_comb(th(a)?, th(b)?)?,
            ("ABS_THM", [v, t, p]) => {
                let name = k.terms.intern_var_name(v);
                k.rule_abs(name, self.ty(t)?, th(p)?)?
            }
            ("BETA", [x]) => k.rule_beta(self.tm(x)?)?,
            ("ASSUME", [x]) => k.rule_assume(self.tm(x)?)?,
            ("EQ_MP", [a, b]) => k.rule_eq_mp(th(a)?, th(b)?)?,
            ("DEDUCT_ANTISYM" | "DEDUCT_ANTISYM_RULE", [a, b]) => {
                k.rule_deduct_antisym(th(a)?, th(b)?)?
            }
            ("INST", [p, pairs @ ..]) if pairs.len() % 2 == 0 => {
                let mut map = HashMap::new();
                for pair in pairs.chunks_exact(2) {
                    let TermKey::FVar { name_id, ty } = *k.terms.get(self.tm(pair[0])?) else {
                        return Err(error("INST expects a free variable"));
                    };
                    if map.insert((name_id, ty), self.tm(pair[1])?).is_some() {
                        return Err(error("duplicate INST variable"));
                    }
                }
                k.rule_inst(&map, th(p)?)?
            }
            ("INST_TYPE", [p, pairs @ ..]) if pairs.len() % 2 == 0 => {
                let mut map = HashMap::new();
                for pair in pairs.chunks_exact(2) {
                    let TypeKey::TVar { name_id, sort_id } = *k.types.get(self.ty(pair[0])?) else {
                        return Err(error("INST_TYPE expects a type variable"));
                    };
                    if map.insert((name_id, sort_id), self.ty(pair[1])?).is_some() {
                        return Err(error("duplicate INST_TYPE variable"));
                    }
                }
                k.rule_inst_type(&map, th(p)?)?
            }
            ("NEW_BASIC_DEFINITION", [n, t, b]) => {
                let n = self.symbol(n, false);
                let ty = self.ty(t)?;
                let body = self.tm(b)?;
                if k.terms.lookup_const(&n).is_some() {
                    return Err(error(format!("constant {n} already declared")));
                }
                let cid = k.terms.declare_const(&n, ty, false);
                k.rule_define_const(cid, ty, body)?
            }
            ("TYPEDEF" | "NEW_BASIC_TYPE_DEFINITION", [extra @ .., n, a, r, p])
                if extra.len() <= 1 =>
            {
                let (n, a, r) = (
                    self.symbol(n, true),
                    self.symbol(a, false),
                    self.symbol(r, false),
                );
                let mut args = extra.to_vec();
                if let [second] = extra {
                    self.reserve(second)?;
                }
                args.extend([n.as_str(), a.as_str(), r.as_str(), *p]);
                return define_type(k, &mut self.thms, id, &args);
            }
            ("AXIOM", [name, t]) => k.rule_axiom(name, self.tm(t)?)?,
            _ => {
                return Err(error(format!(
                    "unknown opcode or invalid arguments for {op}"
                )));
            }
        };
        self.thms.insert(id.into(), theorem);
        Ok(())
    }
}

/// Replay the line-oriented proof DAG described in docs/HOL_LIGHT.md.
pub fn import_holtrace(kernel: &mut HolKernel, src: &str) -> Result<ScriptResult, HolError> {
    let mut trace = Trace::default();
    let mut first = true;
    for (i, raw) in src.lines().enumerate() {
        let line = raw.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        if first && line == "PROFILE HOL_LIGHT" {
            first = false;
            trace.light = true;
            continue;
        }
        first = false;
        let context = |e| error(format!("line {} ({line}): {e}", i + 1));
        let decoded;
        let words: Vec<_> = if trace.light && line.contains('%') {
            decoded = line
                .split_whitespace()
                .map(decode)
                .collect::<Result<Vec<_>, _>>()
                .map_err(context)?;
            decoded.iter().map(String::as_str).collect()
        } else {
            line.split_whitespace().collect()
        };
        trace.line(kernel, &words).map_err(context)?;
    }
    Ok(ScriptResult {
        exported_theorems: trace.exports,
        named_theorems: trace.thms,
    })
}
