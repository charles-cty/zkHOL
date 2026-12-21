use crate::error::HolError;
use crate::kernel::{HolKernel, ThmId};
use crate::sorts::{ClassId, SortId};
use crate::terms::TermId;
use crate::types::TypeId;
use hashbrown::HashMap;
use smallvec::SmallVec;

/// Lightweight S-expression AST for `.holp` proof scripts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SExpr {
    Atom(String),
    List(Vec<SExpr>),
}

/// Tokenize and parse a `.holp` script into top-level S-expressions.
pub fn parse_sexprs(src: &str) -> Result<Vec<SExpr>, HolError> {
    let mut tokens = Vec::new();
    let mut chars = src.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
        } else if c == ';' {
            // Line comment
            while let Some(ch) = chars.next() {
                if ch == '\n' {
                    break;
                }
            }
        } else if c == '(' || c == ')' {
            tokens.push(c.to_string());
            chars.next();
        } else if c == '"' {
            chars.next();
            let mut s = String::new();
            while let Some(ch) = chars.next() {
                if ch == '"' {
                    break;
                }
                s.push(ch);
            }
            tokens.push(s);
        } else {
            let mut atom = String::new();
            while let Some(&ch) = chars.peek() {
                if ch.is_whitespace() || ch == '(' || ch == ')' || ch == ';' {
                    break;
                }
                atom.push(ch);
                chars.next();
            }
            tokens.push(atom);
        }
    }

    let mut idx = 0usize;
    let mut out = Vec::new();
    while idx < tokens.len() {
        out.push(parse_one(&tokens, &mut idx)?);
    }
    Ok(out)
}

fn parse_one(tokens: &[String], idx: &mut usize) -> Result<SExpr, HolError> {
    if *idx >= tokens.len() {
        return Err(HolError::ParseError("unexpected EOF".into()));
    }
    match tokens[*idx].as_str() {
        "(" => {
            *idx += 1;
            let mut items = Vec::new();
            while *idx < tokens.len() && tokens[*idx] != ")" {
                items.push(parse_one(tokens, idx)?);
            }
            if *idx >= tokens.len() {
                return Err(HolError::ParseError("unclosed '('".into()));
            }
            *idx += 1; // consume ')'
            Ok(SExpr::List(items))
        }
        ")" => Err(HolError::ParseError("unexpected ')'".into())),
        atom => {
            *idx += 1;
            Ok(SExpr::Atom(atom.to_string()))
        }
    }
}

fn expect_atom(e: &SExpr) -> Result<&str, HolError> {
    match e {
        SExpr::Atom(s) => Ok(s.as_str()),
        SExpr::List(_) => Err(HolError::ParseError("expected atom, got list".into())),
    }
}

fn expect_list(e: &SExpr) -> Result<&[SExpr], HolError> {
    match e {
        SExpr::List(v) => Ok(v.as_slice()),
        SExpr::Atom(s) => Err(HolError::ParseError(format!(
            "expected list, got atom '{s}'"
        ))),
    }
}

/// Output of executing a `.holp` script or HOLTrace import against `HolKernel`.
#[derive(Clone, Debug)]
pub struct ScriptResult {
    pub exported_theorems: Vec<(String, ThmId)>,
    pub named_theorems: HashMap<String, ThmId>,
}

/// Execute a `.holp` HOL+ script into `kernel`.
pub fn execute_holp_script(kernel: &mut HolKernel, src: &str) -> Result<ScriptResult, HolError> {
    let forms = parse_sexprs(src)?;
    let mut thms: HashMap<String, ThmId> = HashMap::new();
    let mut exported = Vec::new();

    for form in &forms {
        let list = expect_list(form)?;
        if list.is_empty() {
            continue;
        }
        let head = expect_atom(&list[0])?;
        match head {
            "class" => {
                // (class Name [Super1 Super2 ...])
                if list.len() < 2 {
                    return Err(HolError::ParseError("class expects name".into()));
                }
                let name = expect_atom(&list[1])?;
                let mut supers = Vec::new();
                for s in &list[2..] {
                    let sname = expect_atom(s)?;
                    let cid = kernel
                        .sorts
                        .lookup_class(sname)
                        .ok_or_else(|| HolError::UnknownSymbol(sname.to_string()))?;
                    supers.push(cid);
                }
                kernel.declare_class(name, &supers);
            }
            "subclass" => {
                let sub = kernel
                    .sorts
                    .lookup_class(expect_atom(&list[1])?)
                    .ok_or_else(|| HolError::UnknownSymbol("subclass".into()))?;
                let sup = kernel
                    .sorts
                    .lookup_class(expect_atom(&list[2])?)
                    .ok_or_else(|| HolError::UnknownSymbol("superclass".into()))?;
                kernel.add_subclass(sub, sup);
            }
            "arity" => {
                // (arity TCon Class (Sort1 Sort2 ...))
                let tcon_name = expect_atom(&list[1])?;
                let class_name = expect_atom(&list[2])?;
                let tcon = kernel
                    .types
                    .lookup_tcon(tcon_name)
                    .ok_or_else(|| HolError::UnknownSymbol(tcon_name.into()))?;
                let class = kernel
                    .sorts
                    .lookup_class(class_name)
                    .ok_or_else(|| HolError::UnknownSymbol(class_name.into()))?;
                let mut arg_sorts = SmallVec::new();
                if list.len() >= 4 {
                    for s in expect_list(&list[3])? {
                        arg_sorts.push(parse_sort(kernel, s)?);
                    }
                }
                kernel.declare_arity(tcon, class, arg_sorts);
            }
            "type_con" => {
                let name = expect_atom(&list[1])?;
                let arity: usize = expect_atom(&list[2])?
                    .parse()
                    .map_err(|_| HolError::ParseError("invalid arity integer".into()))?;
                kernel.types.declare_tcon(name, arity, false);
            }
            "const" | "overload_const" => {
                let name = expect_atom(&list[1])?;
                let ty = parse_type(kernel, &list[2])?;
                kernel
                    .terms
                    .declare_const(name, ty, head == "overload_const");
            }
            "def" | "overload_def" => {
                // (def BindName ConstName ConstTy RhsTerm)
                let bind = expect_atom(&list[1])?;
                let cname = expect_atom(&list[2])?;
                let cty = parse_type(kernel, &list[3])?;
                let rhs = parse_term(kernel, &list[4])?;
                let cid = match kernel.terms.lookup_const(cname) {
                    Some(id) => id,
                    None => kernel
                        .terms
                        .declare_const(cname, cty, head == "overload_def"),
                };
                let tid = kernel.rule_define_const(cid, cty, rhs)?;
                thms.insert(bind.to_string(), tid);
            }
            "typedef" => {
                let [_, bind, ty, abs, rep, nonempty] = list else {
                    return Err(HolError::ParseError(
                        "expected (typedef theorem type abs rep nonempty)".into(),
                    ));
                };
                let premise = lookup_thm(&thms, expect_atom(nonempty)?)?;
                let (_, tid) = kernel.rule_define_type(
                    expect_atom(ty)?,
                    expect_atom(abs)?,
                    expect_atom(rep)?,
                    premise,
                )?;
                thms.insert(expect_atom(bind)?.to_owned(), tid);
            }
            "axiom" => {
                // (axiom BindName Label PropTerm)
                let bind = expect_atom(&list[1])?;
                let label = expect_atom(&list[2])?;
                let prop = parse_term(kernel, &list[3])?;
                let tid = kernel.rule_axiom(label, prop)?;
                thms.insert(bind.to_string(), tid);
            }
            "refl" => {
                let bind = expect_atom(&list[1])?;
                let t = parse_term(kernel, &list[2])?;
                let tid = kernel.rule_refl(t)?;
                thms.insert(bind.to_string(), tid);
            }
            "trans" => {
                let bind = expect_atom(&list[1])?;
                let t1 = lookup_thm(&thms, expect_atom(&list[2])?)?;
                let t2 = lookup_thm(&thms, expect_atom(&list[3])?)?;
                let tid = kernel.rule_trans(t1, t2)?;
                thms.insert(bind.to_string(), tid);
            }
            "mk_comb" => {
                let bind = expect_atom(&list[1])?;
                let t1 = lookup_thm(&thms, expect_atom(&list[2])?)?;
                let t2 = lookup_thm(&thms, expect_atom(&list[3])?)?;
                let tid = kernel.rule_mk_comb(t1, t2)?;
                thms.insert(bind.to_string(), tid);
            }
            "abs" => {
                let bind = expect_atom(&list[1])?;
                let vname = expect_atom(&list[2])?;
                let vty = parse_type(kernel, &list[3])?;
                let prem = lookup_thm(&thms, expect_atom(&list[4])?)?;
                let vid = kernel.terms.intern_var_name(vname);
                let tid = kernel.rule_abs(vid, vty, prem)?;
                thms.insert(bind.to_string(), tid);
            }
            "beta" => {
                let bind = expect_atom(&list[1])?;
                let redex = parse_term(kernel, &list[2])?;
                let tid = kernel.rule_beta(redex)?;
                thms.insert(bind.to_string(), tid);
            }
            "assume" => {
                let bind = expect_atom(&list[1])?;
                let p = parse_term(kernel, &list[2])?;
                let tid = kernel.rule_assume(p)?;
                thms.insert(bind.to_string(), tid);
            }
            "eq_mp" => {
                let bind = expect_atom(&list[1])?;
                let t1 = lookup_thm(&thms, expect_atom(&list[2])?)?;
                let t2 = lookup_thm(&thms, expect_atom(&list[3])?)?;
                let tid = kernel.rule_eq_mp(t1, t2)?;
                thms.insert(bind.to_string(), tid);
            }
            "deduct_antisym" => {
                let bind = expect_atom(&list[1])?;
                let t1 = lookup_thm(&thms, expect_atom(&list[2])?)?;
                let t2 = lookup_thm(&thms, expect_atom(&list[3])?)?;
                let tid = kernel.rule_deduct_antisym(t1, t2)?;
                thms.insert(bind.to_string(), tid);
            }
            "inst_type" => {
                // (inst_type BindName ((TVarName Sort TargetType) ...) Thm)
                let bind = expect_atom(&list[1])?;
                let mut subst = HashMap::new();
                for entry in expect_list(&list[2])? {
                    let pair = expect_list(entry)?;
                    let vname = expect_atom(&pair[0])?;
                    let vsort = parse_sort(kernel, &pair[1])?;
                    let target = parse_type(kernel, &pair[2])?;
                    let nid = kernel.types.intern_tvar_name(vname);
                    subst.insert((nid, vsort), target);
                }
                let prem = lookup_thm(&thms, expect_atom(&list[3])?)?;
                let tid = kernel.rule_inst_type(&subst, prem)?;
                thms.insert(bind.to_string(), tid);
            }
            "inst" => {
                // (inst BindName ((VarName VarType TargetTerm) ...) Thm)
                let bind = expect_atom(&list[1])?;
                let mut subst = HashMap::new();
                for entry in expect_list(&list[2])? {
                    let triple = expect_list(entry)?;
                    let vname = expect_atom(&triple[0])?;
                    let vty = parse_type(kernel, &triple[1])?;
                    let target = parse_term(kernel, &triple[2])?;
                    let vid = kernel.terms.intern_var_name(vname);
                    subst.insert((vid, vty), target);
                }
                let prem = lookup_thm(&thms, expect_atom(&list[3])?)?;
                let tid = kernel.rule_inst(&subst, prem)?;
                thms.insert(bind.to_string(), tid);
            }
            "export" => {
                let name = expect_atom(&list[1])?;
                let tid = lookup_thm(&thms, name)?;
                exported.push((name.to_string(), tid));
            }
            other => {
                return Err(HolError::ParseError(format!("unknown directive '{other}'")));
            }
        }
    }

    Ok(ScriptResult {
        exported_theorems: exported,
        named_theorems: thms,
    })
}

fn lookup_thm(map: &HashMap<String, ThmId>, name: &str) -> Result<ThmId, HolError> {
    map.get(name)
        .copied()
        .ok_or_else(|| HolError::UnknownSymbol(format!("theorem '{name}'")))
}

fn parse_sort(kernel: &mut HolKernel, expr: &SExpr) -> Result<SortId, HolError> {
    match expr {
        SExpr::Atom(s) => {
            if s == "type" || s == "_" {
                return Ok(kernel.sorts.top_sort);
            }
            let c = kernel
                .sorts
                .lookup_class(s)
                .ok_or_else(|| HolError::UnknownSymbol(s.clone()))?;
            Ok(kernel.sorts.intern_sort(&[c]))
        }
        SExpr::List(items) => {
            let mut cs: SmallVec<[ClassId; 4]> = SmallVec::new();
            for item in items {
                let s = expect_atom(item)?;
                let c = kernel
                    .sorts
                    .lookup_class(s)
                    .ok_or_else(|| HolError::UnknownSymbol(s.to_string()))?;
                cs.push(c);
            }
            Ok(kernel.sorts.intern_sort(&cs))
        }
    }
}

fn parse_type(kernel: &mut HolKernel, expr: &SExpr) -> Result<TypeId, HolError> {
    match expr {
        SExpr::Atom(s) => {
            if let Some(rest) = s.strip_prefix('\'') {
                if let Some((vname, sname)) = rest.split_once("::") {
                    let sort = parse_sort(kernel, &SExpr::Atom(sname.to_string()))?;
                    Ok(kernel.types.mk_tvar(vname, sort))
                } else {
                    Ok(kernel.types.mk_tvar(rest, kernel.sorts.top_sort))
                }
            } else {
                let con = kernel
                    .types
                    .lookup_tcon(s)
                    .ok_or_else(|| HolError::UnknownSymbol(s.clone()))?;
                kernel.types.mk_tcon(con, SmallVec::new())
            }
        }
        SExpr::List(items) => {
            if items.is_empty() {
                return Err(HolError::ParseError("empty type list".into()));
            }
            let head = expect_atom(&items[0])?;
            if head == "->" || head == "fun" {
                let dom = parse_type(kernel, &items[1])?;
                let cod = parse_type(kernel, &items[2])?;
                Ok(kernel.types.mk_fun(dom, cod))
            } else if head == "tvar" {
                let name = expect_atom(&items[1])?;
                let sort = parse_sort(kernel, &items[2])?;
                Ok(kernel.types.mk_tvar(name, sort))
            } else {
                let con = kernel
                    .types
                    .lookup_tcon(head)
                    .ok_or_else(|| HolError::UnknownSymbol(head.into()))?;
                let mut args = SmallVec::new();
                for a in &items[1..] {
                    args.push(parse_type(kernel, a)?);
                }
                kernel.types.mk_tcon(con, args)
            }
        }
    }
}

fn parse_term(kernel: &mut HolKernel, expr: &SExpr) -> Result<TermId, HolError> {
    let list = expect_list(expr)?;
    if list.is_empty() {
        return Err(HolError::ParseError("empty term list".into()));
    }
    let head = expect_atom(&list[0])?;
    match head {
        "var" => {
            let name = expect_atom(&list[1])?;
            let ty = parse_type(kernel, &list[2])?;
            Ok(kernel.terms.mk_fvar(name, ty))
        }
        "const" => {
            let name = expect_atom(&list[1])?;
            let ty = parse_type(kernel, &list[2])?;
            let cid = kernel
                .terms
                .lookup_const(name)
                .ok_or_else(|| HolError::UnknownSymbol(name.into()))?;
            Ok(kernel.terms.mk_const(cid, ty))
        }
        "app" => {
            let f = parse_term(kernel, &list[1])?;
            let x = parse_term(kernel, &list[2])?;
            kernel.terms.mk_comb(f, x, &kernel.types, &kernel.sorts)
        }
        "eq" | "=" => {
            let l = parse_term(kernel, &list[1])?;
            let r = parse_term(kernel, &list[2])?;
            kernel.terms.mk_eq(l, r, &mut kernel.types, &kernel.sorts)
        }
        "lam" => {
            // (lam VarName VarType BodyTerm)
            let vname = expect_atom(&list[1])?;
            let vty = parse_type(kernel, &list[2])?;
            let body = parse_term(kernel, &list[3])?;
            let vid = kernel.terms.intern_var_name(vname);
            Ok(kernel.terms.mk_abs_var(vid, vty, body, &mut kernel.types))
        }
        other => Err(HolError::ParseError(format!("unknown term form '{other}'"))),
    }
}

/// Importer for HOLTrace / HOL Light line-oriented proof traces.
///
/// Format (one SSA instruction per line, `#` comments ignored):
///   `t1 = TYVAR A`
///   `t2 = TYAPP bool`
///   `t3 = TYAPP fun t1 t2`
///   `m1 = VAR x t1`
///   `m2 = CONST = t3`
///   `m3 = COMB m2 m1`
///   `m4 = ABS x t1 m1`
///   `p1 = REFL m1`
///   `p2 = TRANS p1 p1`
///   `p3 = MK_COMB p1 p2`
///   `p4 = ABS_THM x t1 p1`
///   `p5 = BETA m_redex`
///   `p6 = ASSUME m_bool`
///   `p7 = EQ_MP p_eq p_p`
///   `p8 = DEDUCT_ANTISYM p_a p_b`
///   `p9 = AXIOM label m_bool`
///   `EXPORT p9`
pub fn import_holtrace(kernel: &mut HolKernel, trace_src: &str) -> Result<ScriptResult, HolError> {
    let mut ty_env: HashMap<String, TypeId> = HashMap::new();
    let mut tm_env: HashMap<String, TermId> = HashMap::new();
    let mut thm_env: HashMap<String, ThmId> = HashMap::new();
    let mut exported = Vec::new();

    for (line_no, raw) in trace_src.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts[0] == "EXPORT" {
            let name = parts.get(1).ok_or_else(|| {
                HolError::ParseError(format!("line {}: EXPORT missing theorem id", line_no + 1))
            })?;
            let tid = lookup_thm(&thm_env, name)?;
            exported.push(((*name).to_string(), tid));
            continue;
        }
        if parts.len() < 3 || parts[1] != "=" {
            return Err(HolError::ParseError(format!(
                "line {}: expected `id = OP args...`",
                line_no + 1
            )));
        }
        let lhs = parts[0].to_string();
        let op = parts[2];
        let args = &parts[3..];

        match op {
            "TYVAR" => {
                let id = kernel.types.mk_tvar(args[0], kernel.sorts.top_sort);
                ty_env.insert(lhs, id);
            }
            "TYAPP" => {
                let con_name = args[0];
                let con = kernel
                    .types
                    .lookup_tcon(con_name)
                    .ok_or_else(|| HolError::UnknownSymbol(con_name.into()))?;
                let mut targs = SmallVec::new();
                for &a in &args[1..] {
                    let tid = *ty_env
                        .get(a)
                        .ok_or_else(|| HolError::UnknownSymbol(a.into()))?;
                    targs.push(tid);
                }
                let id = kernel.types.mk_tcon(con, targs)?;
                ty_env.insert(lhs, id);
            }
            "VAR" => {
                let ty = *ty_env
                    .get(args[1])
                    .ok_or_else(|| HolError::UnknownSymbol(args[1].into()))?;
                let id = kernel.terms.mk_fvar(args[0], ty);
                tm_env.insert(lhs, id);
            }
            "CONST" => {
                let ty = *ty_env
                    .get(args[1])
                    .ok_or_else(|| HolError::UnknownSymbol(args[1].into()))?;
                let cid = kernel
                    .terms
                    .lookup_const(args[0])
                    .ok_or_else(|| HolError::UnknownSymbol(args[0].into()))?;
                let id = kernel.terms.mk_const(cid, ty);
                tm_env.insert(lhs, id);
            }
            "COMB" => {
                let f = *tm_env
                    .get(args[0])
                    .ok_or_else(|| HolError::UnknownSymbol(args[0].into()))?;
                let x = *tm_env
                    .get(args[1])
                    .ok_or_else(|| HolError::UnknownSymbol(args[1].into()))?;
                let id = kernel.terms.mk_comb(f, x, &kernel.types, &kernel.sorts)?;
                tm_env.insert(lhs, id);
            }
            "EQ" => {
                let l = *tm_env
                    .get(args[0])
                    .ok_or_else(|| HolError::UnknownSymbol(args[0].into()))?;
                let r = *tm_env
                    .get(args[1])
                    .ok_or_else(|| HolError::UnknownSymbol(args[1].into()))?;
                let id = kernel.terms.mk_eq(l, r, &mut kernel.types, &kernel.sorts)?;
                tm_env.insert(lhs, id);
            }
            "ABS" => {
                let vty = *ty_env
                    .get(args[1])
                    .ok_or_else(|| HolError::UnknownSymbol(args[1].into()))?;
                let body = *tm_env
                    .get(args[2])
                    .ok_or_else(|| HolError::UnknownSymbol(args[2].into()))?;
                let vid = kernel.terms.intern_var_name(args[0]);
                let id = kernel.terms.mk_abs_var(vid, vty, body, &mut kernel.types);
                tm_env.insert(lhs, id);
            }
            "REFL" => {
                let t = *tm_env
                    .get(args[0])
                    .ok_or_else(|| HolError::UnknownSymbol(args[0].into()))?;
                let id = kernel.rule_refl(t)?;
                thm_env.insert(lhs, id);
            }
            "TRANS" => {
                let p1 = lookup_thm(&thm_env, args[0])?;
                let p2 = lookup_thm(&thm_env, args[1])?;
                let id = kernel.rule_trans(p1, p2)?;
                thm_env.insert(lhs, id);
            }
            "MK_COMB" => {
                let p1 = lookup_thm(&thm_env, args[0])?;
                let p2 = lookup_thm(&thm_env, args[1])?;
                let id = kernel.rule_mk_comb(p1, p2)?;
                thm_env.insert(lhs, id);
            }
            "ABS_THM" => {
                let vty = *ty_env
                    .get(args[1])
                    .ok_or_else(|| HolError::UnknownSymbol(args[1].into()))?;
                let p = lookup_thm(&thm_env, args[2])?;
                let vid = kernel.terms.intern_var_name(args[0]);
                let id = kernel.rule_abs(vid, vty, p)?;
                thm_env.insert(lhs, id);
            }
            "BETA" => {
                let redex = *tm_env
                    .get(args[0])
                    .ok_or_else(|| HolError::UnknownSymbol(args[0].into()))?;
                let id = kernel.rule_beta(redex)?;
                thm_env.insert(lhs, id);
            }
            "ASSUME" => {
                let p = *tm_env
                    .get(args[0])
                    .ok_or_else(|| HolError::UnknownSymbol(args[0].into()))?;
                let id = kernel.rule_assume(p)?;
                thm_env.insert(lhs, id);
            }
            "EQ_MP" => {
                let p1 = lookup_thm(&thm_env, args[0])?;
                let p2 = lookup_thm(&thm_env, args[1])?;
                let id = kernel.rule_eq_mp(p1, p2)?;
                thm_env.insert(lhs, id);
            }
            "DEDUCT_ANTISYM" => {
                let p1 = lookup_thm(&thm_env, args[0])?;
                let p2 = lookup_thm(&thm_env, args[1])?;
                let id = kernel.rule_deduct_antisym(p1, p2)?;
                thm_env.insert(lhs, id);
            }
            "AXIOM" => {
                let prop = *tm_env
                    .get(args[1])
                    .ok_or_else(|| HolError::UnknownSymbol(args[1].into()))?;
                let id = kernel.rule_axiom(args[0], prop)?;
                thm_env.insert(lhs, id);
            }
            other => {
                return Err(HolError::ParseError(format!(
                    "line {}: unknown HOLTrace opcode '{other}'",
                    line_no + 1
                )));
            }
        }
    }

    Ok(ScriptResult {
        exported_theorems: exported,
        named_theorems: thm_env,
    })
}
