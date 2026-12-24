//! HOLTrace 1 import. Keep the four numeric ID spaces separate. In particular,
//! an inference can introduce symbols before its theorem appears in the file.
mod tools;

use super::ScriptResult;
use crate::{HolError, HolKernel, TermId, TermKey, ThmId, TypeId, TypeKey};
use hashbrown::{HashMap, HashSet};
use smallvec::SmallVec;

fn error(message: impl Into<String>) -> HolError {
    HolError::ParseError(message.into())
}

/// An argument can be a single punctuation mark or a signed base-32 number.
/// A space after a base-32 number separates it from the next argument.
struct Args<'a>(&'a str);

impl Args<'_> {
    fn number(&mut self, base: Option<usize>) -> Result<usize, HolError> {
        let invalid = || error("invalid HOLTrace number");
        let first = *self.0.as_bytes().first().ok_or_else(invalid)?;
        let relative = |n| base.and_then(|b| b.checked_sub(n)).ok_or_else(invalid);
        const OFFSETS: [u8; 256] = {
            let mut table = [0; 256];
            let marks = b"!@#$%^&*()";
            let mut i = 0;
            while i < marks.len() {
                table[marks[i] as usize] = i as u8 + 1;
                i += 1;
            }
            table
        };
        let offset = OFFSETS[first as usize];
        if offset != 0 {
            self.0 = &self.0[1..];
            return relative(offset as usize);
        }
        let digits = self.0.strip_prefix('-').unwrap_or(self.0);
        let mut value = 0usize;
        let mut len = 0;
        for c in digits.bytes() {
            let digit = match c {
                b'0'..=b'9' => c - b'0',
                b'A'..=b'V' => c - b'A' + 10,
                _ => break,
            };
            value = value.checked_mul(32).ok_or_else(invalid)? | digit as usize;
            len += 1;
        }
        if len == 0 {
            return Err(invalid());
        }
        let rest = &digits[len..];
        self.0 = rest.strip_prefix(' ').unwrap_or(rest);
        if first == b'-' {
            relative(value)
        } else {
            Ok(value)
        }
    }

    fn id(&mut self, limit: usize) -> Result<usize, HolError> {
        let id = self.number(Some(limit))?;
        if id >= limit {
            return Err(error("HOLTrace reference out of range"));
        }
        Ok(id)
    }

    fn get<T: Copy>(&mut self, table: &[T]) -> Result<T, HolError> {
        Ok(table[self.id(table.len())?])
    }
}

// The checker has verified printable ASCII, nonempty records and a final LF.
// Keep the original zero-based line numbers for axiom labels and diagnostics.
fn records(src: &str) -> impl Iterator<Item = (usize, &str)> {
    let mut start = 0;
    memchr::memchr_iter(b'\n', src.as_bytes())
        .map(move |end| {
            let line = &src[start..end];
            start = end + 1;
            line
        })
        .enumerate()
        .skip(1)
}

// Names can follow their theorem by many lines. Index them before creating
// the public axiom records. Prefer standard labels when aliases exist.
struct Names<'a> {
    entries: Vec<(&'a str, usize)>,
    axiom_labels: HashMap<usize, &'a str>,
}

impl<'a> Names<'a> {
    fn read(src: &'a str, requested: &[String]) -> Result<Self, HolError> {
        let mut entries = Vec::new();
        let mut axiom_labels = HashMap::new();
        let mut axiom_lines = HashMap::new();
        let mut last_axiom = None;
        let mut seen = HashSet::new();
        let mut count = 0;
        // The C checker has already enforced LF and printable ASCII.
        for (i, line) in records(src) {
            let tag = line.as_bytes()[0];
            if tag.is_ascii_uppercase() {
                last_axiom = (tag == b'X').then_some(i);
            } else if tag == b't' {
                if let Some(line) = last_axiom {
                    axiom_lines.insert(count, line);
                }
                count += 1;
            } else if let Some(rest) = line.strip_prefix('/') {
                let mut args = Args(rest);
                let id = args.id(count)?;
                let name = args.0;
                if name.is_empty() || !seen.insert(name) {
                    return Err(error(format!("empty or duplicate theorem name {name:?}")));
                }
                entries.push((name, id));
                if let Some(&line) = axiom_lines.get(&id) {
                    if matches!(name, "ETA_AX" | "SELECT_AX" | "INFINITY_AX") {
                        axiom_labels.insert(line, name);
                    } else {
                        axiom_labels.entry(line).or_insert(name);
                    }
                }
            }
        }
        for name in requested {
            if !seen.remove(name.as_str()) {
                return Err(error(format!(
                    "unknown or repeated HOLTrace theorem {name:?}"
                )));
            }
        }
        Ok(Self {
            entries,
            axiom_labels,
        })
    }
}

#[derive(Default)]
struct Replay {
    types: Vec<TypeId>,
    terms: Vec<TermId>,
    thms: Vec<ThmId>,
    // A defines both equations. D refers to the saved second equation.
    typedefs: Vec<ThmId>,
    last: Option<ThmId>,
    term_map: HashMap<(u32, TypeId), TermId>,
    type_map: HashMap<(u32, crate::SortId), TypeId>,
}

fn variable(k: &HolKernel, term: TermId) -> Result<(u32, TypeId), HolError> {
    match *k.terms.get(term) {
        TermKey::FVar { name_id, ty } => Ok((name_id, ty)),
        _ => Err(error("expected a variable")),
    }
}

impl Replay {
    fn line(
        &mut self,
        k: &mut HolKernel,
        line: &str,
        index: usize,
        names: &Names<'_>,
    ) -> Result<(), HolError> {
        let (tag, rest) = line.split_at(1); // C has checked printable ASCII and nonempty lines.
        let mut args = Args(rest);
        let ty = &self.types;
        let tm = &self.terms;
        let th = &self.thms;
        let result = match tag {
            "a" => {
                self.types.push(k.types.mk_tvar(rest, k.sorts.top_sort));
                return Ok(());
            }
            "b" => {
                let arity = args.number(None)?;
                let mut params = SmallVec::new();
                for _ in 0..arity {
                    params.push(args.get(ty)?);
                }
                let name = args.0;
                let con = match name {
                    "bool" => crate::TCON_BOOL,
                    "fun" => crate::TCON_FUN,
                    "ind" => k.types.declare_tcon("hol_light.ind", 0, false),
                    _ => k
                        .types
                        .lookup_tcon(&format!("hol_light.{name}"))
                        .ok_or_else(|| HolError::UnknownSymbol(name.into()))?,
                };
                self.types.push(k.types.mk_tcon(con, params)?);
                return Ok(());
            }
            "c" | "d" | "e" | "f" => {
                let output = args.get(ty)?;
                let term = match tag {
                    "c" => {
                        let name = args.0;
                        let cid = match name {
                            "=" => k.terms.lookup_const("=").unwrap(),
                            "@" => {
                                let choice = k.terms.lookup_const("@").unwrap();
                                let scheme = k.terms.const_info(choice).poly_ty;
                                k.terms.declare_const("hol_light.@", scheme, false)
                            }
                            _ => k
                                .terms
                                .lookup_const(&format!("hol_light.{name}"))
                                .ok_or_else(|| HolError::UnknownSymbol(name.into()))?,
                        };
                        if k.types
                            .match_type(k.terms.const_info(cid).poly_ty, output)
                            .is_none()
                        {
                            return Err(error(format!("invalid type instance for {name}")));
                        }
                        k.terms.mk_const(cid, output)
                    }
                    "d" => k.terms.mk_fvar(args.0, output),
                    "e" => k
                        .terms
                        .mk_comb(args.get(tm)?, args.get(tm)?, &k.types, &k.sorts)?,
                    _ => {
                        let (name, domain) = variable(k, args.get(tm)?)?;
                        k.terms.parse_abs(name, domain, args.get(tm)?, &mut k.types)
                    }
                };
                if k.terms.type_of(term) != output {
                    return Err(error("term result type mismatch"));
                }
                self.terms.push(term);
                return Ok(());
            }
            "R" => k.rule_refl(args.get(tm)?)?,
            "B" => k.rule_beta(args.get(tm)?)?,
            "U" => k.rule_assume(args.get(tm)?)?,
            "E" => k.rule_mk_comb(args.get(th)?, args.get(th)?)?,
            "P" => k.rule_eq_mp(args.get(th)?, args.get(th)?)?,
            "V" => k.rule_trans(args.get(th)?, args.get(th)?)?,
            "Z" => k.rule_deduct_antisym(args.get(th)?, args.get(th)?)?,
            "F" => {
                let (name, domain) = variable(k, args.get(tm)?)?;
                k.rule_abs(name, domain, args.get(th)?)?
            }
            "S" => {
                let parent = args.get(th)?;
                let map = &mut self.term_map;
                // Avoid scanning an exceptionally large allocation on every later rule.
                if map.capacity() > 256 {
                    *map = HashMap::new();
                } else {
                    map.clear();
                }
                while !args.0.is_empty() {
                    let key = variable(k, args.get(tm)?)?;
                    map.entry(key).or_insert(args.get(tm)?);
                }
                k.rule_inst(map, parent)?
            }
            "T" => {
                let parent = args.get(th)?;
                let map = &mut self.type_map;
                // Avoid scanning an exceptionally large allocation on every later rule.
                if map.capacity() > 256 {
                    *map = HashMap::new();
                } else {
                    map.clear();
                }
                while !args.0.is_empty() {
                    let TypeKey::TVar { name_id, sort_id } = *k.types.get(args.get(ty)?) else {
                        return Err(error("expected a type variable"));
                    };
                    map.entry((name_id, sort_id)).or_insert(args.get(ty)?);
                }
                k.rule_inst_type(map, parent)?
            }
            "C" => {
                let (lhs, body) = k
                    .terms
                    .dest_eq(args.get(tm)?)
                    .ok_or(HolError::NotAnEquality)?;
                let (id, scheme) = variable(k, lhs)?;
                let name = format!("hol_light.{}", args.0);
                if k.terms.var_name(id) != args.0 || k.terms.lookup_const(&name).is_some() {
                    return Err(error("invalid definition name"));
                }
                let cid = k.terms.declare_const(&name, scheme, false);
                k.rule_define_const(cid, scheme, body)?
            }
            "A" => {
                let rep_ty = args.get(ty)?;
                let pred = args.get(tm)?;
                let parent = args.get(th)?;
                if !matches!(*k.terms.get(k.get_thm(parent).concl), TermKey::Comb {func, arg, ..}
                    if func == pred && k.terms.type_of(arg) == rep_ty)
                {
                    return Err(error("type definition witness mismatch"));
                }
                let mut parts = args.0.split(']').skip(1);
                let mut symbol = || {
                    parts
                        .next()
                        .filter(|s| !s.is_empty())
                        .map(|s| format!("hol_light.{s}"))
                        .ok_or_else(|| error("missing typedef name"))
                };
                let (_, first, second) =
                    k.rule_define_type_pair(&symbol()?, &symbol()?, &symbol()?, parent)?;
                self.typedefs.push(second);
                first
            }
            "D" => args.get(&self.typedefs)?,
            "X" => {
                let label = names
                    .axiom_labels
                    .get(&index)
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("HOLTRACE_AXIOM_{}", index + 1));
                k.rule_axiom(&label, args.get(tm)?)?
            }
            "t" => {
                let id = self.last.ok_or_else(|| error("missing inference"))?;
                let step = k.get_thm(id);
                let mut concl = args.get(tm)?;
                let mut hyps = SmallVec::<[TermId; 4]>::new();
                while !args.0.is_empty() {
                    hyps.push(concl);
                    concl = args.get(tm)?;
                }
                hyps.sort_unstable();
                if concl != step.concl || hyps.iter().copied().ne(k.hyps.iter(step.hyps)) {
                    return Err(error(format!(
                        "source judgement mismatch for theorem {}",
                        th.len()
                    )));
                }
                self.thms.push(id);
                return Ok(());
            }
            "/" | "," | ";" => return Ok(()),
            _ => return Err(error("invalid HOLTrace record")),
        };
        self.last = Some(result);
        Ok(())
    }
}

/// Check a native HOLTrace 1 file and import the requested derivations.
/// An empty selection exports every named theorem, or the final unnamed one.
pub fn import_holtrace(
    k: &mut HolKernel,
    src: &str,
    requested: &[String],
) -> Result<ScriptResult, HolError> {
    if !src.starts_with("HOLTrace 1\n") {
        return Err(error("expected HOLTrace 1 followed by LF"));
    }
    let tools = tools::Tools::new()?;
    let profile = std::env::var_os("ZKHOL_PROFILE").is_some();
    let start = std::time::Instant::now();
    tools.verify(src)?;
    let verified = std::time::Instant::now();
    let pruned;
    let mut pruned_at = verified;
    let src = if requested.is_empty() {
        src
    } else {
        // Reject duplicate names even if pruning would discard one of them.
        Names::read(src, requested)?;
        pruned = tools.prune(src, requested)?;
        pruned_at = std::time::Instant::now();
        tools.verify(&pruned)?;
        &pruned
    };
    let selected_at = std::time::Instant::now();
    let names = Names::read(src, requested)?;

    let indexed = std::time::Instant::now();
    let mut replay = Replay::default();
    let mut counts = [0usize; 128];
    for (i, line) in records(src) {
        if profile {
            counts[line.as_bytes()[0] as usize] += 1;
        }
        replay
            .line(k, line, i, &names)
            .map_err(|e| error(format!("HOLTrace line {}: {e}", i + 1)))?;
    }
    let mut named_theorems = HashMap::new();
    let mut exported_theorems = Vec::new();
    let mut exported = HashSet::new();
    let selected: HashSet<_> = requested.iter().map(String::as_str).collect();
    for (name, index) in names.entries {
        let mut id = replay.thms[index];
        if selected.is_empty() || selected.contains(name) {
            // The public lookup consumes one proof row per exported name.
            if !exported.insert(id) {
                id = k.rule_inst(&HashMap::new(), id)?;
            }
            exported_theorems.push((name.to_owned(), id));
        }
        named_theorems.insert(name.to_owned(), id);
    }
    if exported_theorems.is_empty() {
        let id = replay
            .thms
            .last()
            .ok_or_else(|| error("HOLTrace contains no theorems"))?;
        exported_theorems.push((format!("HOLTRACE_{}", replay.thms.len() - 1), *id));
    }
    if profile {
        eprintln!(
            "[rules] INST={} INST_TYPE={} ABS={} BETA={}",
            counts[b'S' as usize],
            counts[b'T' as usize],
            counts[b'F' as usize],
            counts[b'B' as usize]
        );
        eprintln!(
            "[HOLTrace] Verify {:.2} ms | Select {:.2} ms | Recheck {:.2} ms | Name index {:.2} ms | Parse and replay {:.2} ms",
            (verified - start).as_secs_f64() * 1000.0,
            (pruned_at - verified).as_secs_f64() * 1000.0,
            (selected_at - pruned_at).as_secs_f64() * 1000.0,
            (indexed - selected_at).as_secs_f64() * 1000.0,
            indexed.elapsed().as_secs_f64() * 1000.0,
        );
    }
    Ok(ScriptResult {
        named_theorems,
        exported_theorems,
    })
}

#[cfg(test)]
mod tests {
    use super::Args;

    #[test]
    fn checked_base32_and_relative_references() {
        let mut args = Args("!@#$%^&*()000V -10 1A!x");
        for n in 1..=10 {
            assert_eq!(args.id(64).unwrap(), 64 - n);
        }
        for id in [31, 32, 42, 63] {
            assert_eq!(args.id(64).unwrap(), id);
        }
        assert_eq!(args.0, "x");
        for invalid in ["", "-", " ", "W", "-21", "20", "1VVVVVVVVVVVVVVVVV"] {
            assert!(Args(invalid).id(64).is_err());
        }
        assert!(Args("!").number(None).is_err());
    }
}
