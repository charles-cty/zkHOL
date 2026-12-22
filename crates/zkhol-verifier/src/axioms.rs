//! Display the public propositions directly from their typed syntax trees.
use std::fmt::{self, Display, Formatter};
use zkhol_ir::{PublicAxiom, PublicTermAst as Term, PublicTypeAst as Ty};

struct Name<'a>(&'a str);

impl Display for Name<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        if !self.0.is_empty()
            && self
                .0
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.')
        {
            f.write_str(self.0)
        } else {
            write!(f, "{:?}", self.0)
        }
    }
}

struct Type<'a>(&'a Ty);

impl Display for Type<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self.0 {
            Ty::TVar { name, sort } if sort == "type" => write!(f, "'{}", Name(name)),
            Ty::TVar { name, sort } => write!(f, "'{}::{}", Name(name), Name(sort)),
            Ty::TCon { name, args } => match (name.as_str(), args.as_slice()) {
                ("fun", [a, b]) => write!(f, "({} -> {})", Type(a), Type(b)),
                (_, []) => write!(f, "{}", Name(name)),
                _ => {
                    write!(f, "({}", Name(name))?;
                    for arg in args {
                        write!(f, " {}", Type(arg))?;
                    }
                    write!(f, ")")
                }
            },
        }
    }
}

struct Proposition<'a>(&'a Term);

impl Display for Proposition<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self.0 {
            Term::BVar { index, .. } => write!(f, "#{index}"),
            Term::FVar { name, ty } => write!(f, "({} : {})", Name(name), Type(ty)),
            Term::Const { name, ty } => write!(f, "({} :: {})", Name(name), Type(ty)),
            Term::Comb { func, arg, .. } => {
                write!(f, "({} {})", Proposition(func), Proposition(arg))
            }
            Term::Abs {
                binder_ty, body, ..
            } => write!(f, "(λ:{} . {})", Type(binder_ty), Proposition(body)),
        }
    }
}

/// Print each axiom in statement order. Labels can repeat and are not unique keys.
pub fn print_axioms(axioms: &[PublicAxiom]) {
    println!("[zkHOL] Axioms ({})", axioms.len());
    for (i, ax) in axioms.iter().enumerate() {
        match crate::hol_light::source(ax) {
            Some(source) => println!("  [{}] {:?}  ⊢ {source}", i + 1, ax.label),
            None => println!(
                "  [{}] {:?}  ⊢ {}",
                i + 1,
                ax.label,
                Proposition(&ax.prop_ast)
            ),
        }
    }
}
