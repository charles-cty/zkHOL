#![cfg(feature = "frontend")]
use zkhol_hol::{HolKernel, RuleTag, TypeKey, import_holtrace};

const LIB: &str = include_str!("../../../examples/hol_light_abs_simp.50");
const TYPEDEF: &str = include_str!("../../../examples/hol_light_typedef.50");

#[test]
fn hol_light_library_exercises_all_ten_rules() {
    let mut k = HolKernel::new();
    let res = import_holtrace(&mut k, LIB, &[]).unwrap();
    assert_eq!(res.exported_theorems.len(), 4);
    assert_eq!(k.format_thm(res.named_theorems["TRUTH"]), "|- hol_light.T");
    assert!(k.axioms_used().is_empty());
    for rule in [
        RuleTag::Refl,
        RuleTag::Trans,
        RuleTag::MkComb,
        RuleTag::Abs,
        RuleTag::Beta,
        RuleTag::Assume,
        RuleTag::EqMp,
        RuleTag::DeductAntisym,
        RuleTag::Inst,
        RuleTag::InstType,
    ] {
        assert!(k.steps().iter().any(|s| s.rule == rule), "{rule:?}");
    }
}

#[test]
fn selection_prunes_unrelated_proofs_and_keeps_definition_dependencies() {
    let mut k = HolKernel::new();
    let res = import_holtrace(&mut k, LIB, &["TRUTH".into()]).unwrap();
    assert_eq!(k.steps().len(), 8);
    assert_eq!(
        res.exported_theorems,
        [("TRUTH".into(), res.named_theorems["TRUTH"])]
    );
    assert!(res.named_theorems.contains_key("T_DEF"));
    assert!(!res.named_theorems.contains_key("ABS_SIMP"));
    assert!(k.terms.lookup_const("hol_light.!").is_none());
    for bad in [vec!["unknown".into()], vec!["TRUTH".into(), "TRUTH".into()]] {
        assert!(import_holtrace(&mut HolKernel::new(), LIB, &bad).is_err());
    }
}

#[test]
fn c_checker_rejects_bad_input_before_pruning_or_mutating_the_kernel() {
    for src in [
        LIB.replace("U!\nt!!", "U!\nt!"),
        LIB.replace("C!T", "C!Q"),
        LIB.replace("c!=", "c!T"),
        LIB.replace("b0bool", "b0num"),
        LIB.trim_end().into(),
        format!("{LIB}t0\n"),
        format!("{LIB};extra\n"),
        format!("{LIB}R \n"),
        format!("{LIB}R-VVVVVVVVVVVVVVVV\n"),
    ] {
        let mut k = HolKernel::new();
        let err = import_holtrace(&mut k, &src, &["TRUTH".into()]).unwrap_err();
        assert!(err.to_string().contains("holtrace-verify"), "{err}");
        assert!(k.steps().is_empty());
    }
    for bad in [
        "HOLTrace 2\n",
        "HOLTrace 1\r\n",
        "HOLTrace 1\n",
        "invalid\n",
    ] {
        assert!(import_holtrace(&mut HolKernel::new(), bad, &[]).is_err());
    }
}

#[test]
fn names_can_follow_later_theorems_and_contain_punctuation() {
    let src = "HOLTrace 1\nb0bool\nd!x# %\nX!\nt!\n,!!\n;\nd!y\nU!\nt!!\n/@my # axiom\n/!Y\n";
    let mut k = HolKernel::new();
    let res = import_holtrace(&mut k, src, &[]).unwrap();
    assert_eq!(
        k.axioms_used(),
        &[("my # axiom".into(), res.named_theorems["my # axiom"])]
    );
    let duplicate = format!("{src}/@Y\n");
    assert!(import_holtrace(&mut HolKernel::new(), &duplicate, &[]).is_err());
    assert!(import_holtrace(&mut HolKernel::new(), &duplicate, &["my # axiom".into()]).is_err());
}

#[test]
fn selection_keeps_exact_names_in_trace_order_across_index_growth() {
    let mut src = String::from("HOLTrace 1\nb0bool\n");
    let mut expected = Vec::new();
    for i in 0..128 {
        let name = format!("lemma # {i}");
        src.push_str(&format!("d!v{i}\nU!\nt!!\n/!{name}\n"));
        if i % 3 == 0 {
            expected.push(name);
        }
    }
    let requested: Vec<_> = expected.iter().rev().cloned().collect();
    let mut k = HolKernel::new();
    let res = import_holtrace(&mut k, &src, &requested).unwrap();
    assert_eq!(k.steps().len(), expected.len());
    assert_eq!(res.exported_theorems.len(), expected.len());
    assert_eq!(res.named_theorems.len(), expected.len());
    for ((name, id), want) in res.exported_theorems.iter().zip(&expected) {
        assert_eq!(name, want);
        assert_eq!(k.get_thm(*id).rule, RuleTag::Assume);
    }
}

#[test]
fn substitution_takes_first_image_and_preserves_hypotheses() {
    let src = "HOLTrace 1\nb0bool\nd!x\nd!y\nU@\nt@@\nS!@!@@\nt!!\n/!swap\n";
    let mut k = HolKernel::new();
    let res = import_holtrace(&mut k, src, &[]).unwrap();
    let y = k.terms.mk_fvar("y", k.types.ty_bool);
    let step = k.get_thm(res.named_theorems["swap"]);
    assert_eq!(step.concl, y);
    assert_eq!(k.hyps.to_vec(step.hyps), [y]);
}

#[test]
fn polymorphic_typedef_parameters_follow_hol_light_name_order() {
    let mut k = HolKernel::new();
    let res = import_holtrace(&mut k, TYPEDEF, &["rep_abs".into()]).unwrap();
    assert_eq!(k.overloading.type_defs().len(), 1);
    assert_eq!(
        k.get_thm(res.named_theorems["rep_abs"]).rule,
        RuleTag::DefineType
    );
    let abs = k.terms.lookup_const("hol_light.abs").unwrap();
    let (_, ty) = k.types.dest_fun(k.terms.const_info(abs).poly_ty).unwrap();
    let TypeKey::TCon { args, .. } = k.types.get(ty) else {
        panic!()
    };
    let names: Vec<_> = args
        .iter()
        .map(|id| {
            let TypeKey::TVar { name_id, .. } = k.types.get(*id) else {
                panic!()
            };
            k.types.tvar_name(*name_id)
        })
        .collect();
    assert_eq!(names, ["C", "Z"]);
    let bad = TYPEDEF.replace("]C]Z]", "]Z]C]");
    assert!(import_holtrace(&mut HolKernel::new(), &bad, &[]).is_err());
}

#[test]
fn fresh_definitions_do_not_expand_transitive_paths() {
    let mut k = HolKernel::new();
    let mut src = LIB.split_once("/!T_DEF").unwrap().0.to_owned();
    // Each new constant is equal to its predecessor. Reuse the equality type.
    src.push_str("c0 T\n");
    for i in 1..=80 {
        src.push_str(&format!("d0c{i}\ne1 0!\ne0!#\nC!c{i}\nc0c{i}\n"));
    }
    import_holtrace(&mut k, &src, &[]).unwrap();
    assert_eq!(k.overloading.const_defs().len(), 81);
    src.push_str("X!\nt!\n/!last\n");
    let mut selected = HolKernel::new();
    import_holtrace(&mut selected, &src, &["last".into()]).unwrap();
    assert_eq!(selected.overloading.const_defs().len(), 81);

    // The checker must still find an early declaration after several resizes.
    let duplicate = format!("{src}d0c1\ne1 0!\ne0!#\nC!c1\n");
    let mut k = HolKernel::new();
    let err = import_holtrace(&mut k, &duplicate, &["last".into()]).unwrap_err();
    assert!(err.to_string().contains("colliding const name"), "{err}");
    assert!(k.steps().is_empty());
}

#[test]
fn checker_matches_both_operands_and_the_exact_binder_before_selection() {
    // Terms 0 and 1 are x and y. Terms 5 and 6 are x = x and x = y.
    let src = "HOLTrace 1\nb0bool\nb2!!fun\nb2@!fun\nb2@#fun\nb2#!fun\n\
               d0x\nd0y\nc2=\nc4=\ne1 2 0\ne0 4 0\ne0 4 1\n\
               R0\nt5\n/!keep\nf1 0 0\nf1 1 0\ne3 3 7\ne0 9 7\n";
    let src = format!("{src}e3 3 8\ne0 B 8\nF0 0\ntA\n");
    import_holtrace(&mut HolKernel::new(), &src, &[]).unwrap();
    for bad in [src.replace("t5", "t6"), src.replace("tA", "tC")] {
        let err = import_holtrace(&mut HolKernel::new(), &bad, &["keep".into()]).unwrap_err();
        assert!(err.to_string().contains("conclusion mismatch"), "{err}");
    }
}
