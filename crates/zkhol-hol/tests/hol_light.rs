#![cfg(feature = "frontend")]
use zkhol_hol::{HolKernel, TypeKey, import_holtrace};

#[test]
fn light_starts_with_equality_bool_and_fun() {
    for input in [
        "t = TYAPP num",
        "t = TYAPP list b",
        "c = CONST T b",
        "c = CONST @ b",
    ] {
        let src = format!("PROFILE HOL_LIGHT\nb = TYAPP bool\n{input}");
        assert!(import_holtrace(&mut HolKernel::new(), &src).is_err());
    }
    let mut k = HolKernel::new();
    let src = "PROFILE HOL_LIGHT
        b = TYAPP bool
        NEW_TYPE ind 0
        i = TYAPP ind
        NEW_CONSTANT zero i
        z = CONST zero i
        p = REFL z
        a = NEW_BASIC_TYPE_DEFINITION r num mk_num dest_num p
        n = TYAPP num
        list_abs = TYPEDEF list_rep list mk_list dest_list p
        t = EQ z z
        d = NEW_BASIC_DEFINITION T b t
        tt = CONST T b
        eq = EQ tt t
        CHECK d eq
        EXPORT d T_DEF";
    let res = import_holtrace(&mut k, src).unwrap();
    assert_eq!(res.exported_theorems[0].0, "T_DEF");
    assert_eq!(k.terms.declarations().last().unwrap().name, "hol_light.T");
    for name in ["ind", "num", "list"] {
        assert_ne!(
            k.types.lookup_tcon(name).unwrap(),
            k.types.lookup_tcon(&format!("hol_light.{name}")).unwrap()
        );
    }
    assert!(k.axioms_used().is_empty());
}

#[test]
fn simultaneous_substitution_checks_the_source_judgement() {
    let src = "PROFILE HOL_LIGHT
        a = TYVAR A
        b = TYAPP bool
        x = VAR x%23%20%25 a
        y = VAR y a
        eq = EQ x y
        p = ASSUME eq
        q = INST p x y y x
        s = INST_TYPE q a b
        u = VAR x%23%20%25 b
        v = VAR y b
        flipped = EQ v u
        CHECK s flipped flipped
        EXPORT s swapped";
    let mut k = HolKernel::new();
    let res = import_holtrace(&mut k, src).unwrap();
    let step = k.get_thm(res.exported_theorems[0].1);
    let (_, x) = k.terms.dest_eq(step.concl).unwrap();
    assert_eq!(x, k.terms.mk_fvar("x# %", k.types.ty_bool));
    for wrong in [
        "CHECK s flipped",
        "CHECK s eq flipped",
        "CHECK s flipped eq",
    ] {
        let bad = src.replace("CHECK s flipped flipped", wrong);
        assert!(import_holtrace(&mut HolKernel::new(), &bad).is_err());
    }
}

#[test]
fn malformed_instructions_fail_at_the_source_line() {
    let prefix = "PROFILE HOL_LIGHT\na = TYVAR A\nb = TYAPP bool\nx = VAR x b\np = REFL x\n";
    for op in [
        "t = TYAPP",
        "u = ABS x b",
        "t = REFL",
        "t = INST p x",
        "t = INST p x x x x",
        "t = INST_TYPE p b a",
        "t = INST_TYPE p a b a b",
        "t = NEW_BASIC_DEFINITION T b x",
        "NEW_TYPE bool 0",
        "NEW_CONSTANT = b",
        "t = CONST = b",
        "p = TRANS p p",
        "p1 = TYPEDEF p n a r p",
        "EXPORT missing",
        "PROFILE HOL_LIGHT",
        "t = VAR bad%xy b",
    ] {
        let err = import_holtrace(&mut HolKernel::new(), &format!("{prefix}{op}")).unwrap_err();
        assert!(err.to_string().contains("line 6"), "{op}: {err}");
    }
}

#[test]
fn polymorphic_typedef_parameters_follow_hol_light_name_order() {
    let mut k = HolKernel::new();
    let src = "PROFILE HOL_LIGHT
        z = TYVAR Z
        c = TYVAR C
        f = TYAPP fun z c
        NEW_CONSTANT arbitrary f
        v = CONST arbitrary f
        p = REFL v
        x = TYPEDEF y prod abs rep p
        EXPORT y";
    import_holtrace(&mut k, src).unwrap();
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
}

#[test]
fn fresh_definitions_do_not_expand_transitive_paths() {
    let mut k = HolKernel::new();
    let mut trace =
        String::from("PROFILE HOL_LIGHT\nb = TYAPP bool\nNEW_CONSTANT root b\nm0 = CONST root b\n");
    for i in 1..=80 {
        trace.push_str(&format!(
            "p{i} = NEW_BASIC_DEFINITION c{i} b m{}\nm{i} = CONST c{i} b\n",
            i - 1
        ));
    }
    import_holtrace(&mut k, &trace).unwrap();
    assert_eq!(k.overloading.const_defs().len(), 80);
}
