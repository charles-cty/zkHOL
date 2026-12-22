//! Exact HOL Light axioms from class.ml and nums.ml. The caller separately
//! pins the definitions and signatures in the approved public statement.
use zkhol_ir::{PublicAxiom, PublicTermAst as Term, PublicTypeAst as Ty};

fn arrow(domain: &Ty, codomain: &Ty) -> Ty {
    Ty::TCon {
        name: "fun".into(),
        args: vec![domain.clone(), codomain.clone()],
    }
}

fn var(index: u32, ty: &Ty) -> Term {
    Term::BVar {
        index,
        ty: ty.clone(),
    }
}

fn ty(term: &Term) -> &Ty {
    match term {
        Term::BVar { ty, .. }
        | Term::FVar { ty, .. }
        | Term::Const { ty, .. }
        | Term::Comb { ty, .. }
        | Term::Abs { ty, .. } => ty,
    }
}

fn app(func: Term, arg: Term, result: &Ty) -> Term {
    Term::Comb {
        func: Box::new(func),
        arg: Box::new(arg),
        ty: result.clone(),
    }
}

fn abs(domain: &Ty, body: Term) -> Term {
    Term::Abs {
        binder_ty: domain.clone(),
        ty: arrow(domain, ty(&body)),
        body: Box::new(body),
    }
}

fn unary(name: &str, arg: Term, result: &Ty) -> Term {
    let c = Term::Const {
        name: name.into(),
        ty: arrow(ty(&arg), result),
    };
    app(c, arg, result)
}

fn binary(name: &str, x: Term, y: Term, result: &Ty) -> Term {
    app(unary(name, x, &arrow(ty(&y), result)), y, result)
}

fn proposition(label: &str) -> Option<Term> {
    let bool_ty = Ty::TCon {
        name: "bool".into(),
        args: vec![],
    };
    let a = Ty::TVar {
        name: "A".into(),
        sort: "type".into(),
    };
    let forall = |domain, body| unary("hol_light.!", abs(domain, body), &bool_ty);
    Some(match label {
        "ETA_AX" => {
            // !t:A->B. (\x. t x) = t
            let b = Ty::TVar {
                name: "B".into(),
                sort: "type".into(),
            };
            let f = arrow(&a, &b);
            let eta = abs(&a, app(var(1, &f), var(0, &a), &b));
            forall(&f, binary("=", eta, var(0, &f), &bool_ty))
        }
        "SELECT_AX" => {
            // !P x:A. P x ==> P ((@) P)
            let p = arrow(&a, &bool_ty);
            let pred = || var(1, &p);
            let px = app(pred(), var(0, &a), &bool_ty);
            let selected = app(pred(), unary("hol_light.@", pred(), &a), &bool_ty);
            forall(
                &p,
                forall(&a, binary("hol_light.==>", px, selected, &bool_ty)),
            )
        }
        "INFINITY_AX" => {
            // ?f:ind->ind. ONE_ONE f /\ ~(ONTO f)
            let ind = Ty::TCon {
                name: "hol_light.ind".into(),
                args: vec![],
            };
            let f = arrow(&ind, &ind);
            let one = unary("hol_light.ONE_ONE", var(0, &f), &bool_ty);
            let onto = unary("hol_light.ONTO", var(0, &f), &bool_ty);
            let body = binary(
                "hol_light./\\",
                one,
                unary("hol_light.~", onto, &bool_ty),
                &bool_ty,
            );
            unary("hol_light.?", abs(&f, body), &bool_ty)
        }
        _ => return None,
    })
}

/// Use source notation only for the exact standard proposition.
pub(super) fn source(ax: &PublicAxiom) -> Option<&'static str> {
    if proposition(&ax.label)? != ax.prop_ast {
        return None;
    }
    match ax.label.as_str() {
        "ETA_AX" => Some(r"!t:A->B. (\x. t x) = t"),
        "SELECT_AX" => Some("!P (x:A). P x ==> P ((@) P)"),
        "INFINITY_AX" => Some(r"?f:ind->ind. ONE_ONE f /\ ~(ONTO f)"),
        _ => None,
    }
}

pub(super) fn allowed(axioms: &[PublicAxiom]) -> bool {
    axioms.len() <= 3
        && axioms.iter().enumerate().all(|(i, ax)| {
            !axioms[..i].iter().any(|prev| prev.label == ax.label)
                && proposition(&ax.label).as_ref() == Some(&ax.prop_ast)
        })
}
