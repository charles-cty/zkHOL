//! Row constraints for inductive relations and arithmetic. All lookup gates
//! are derived here from the same case selectors that choose the recurrence.
use super::ConstraintFolder;
use zkhol_field::AirField;
use zkhol_ir::{
    EMPTY_HYPS_ID, TAG_ABS, TAG_BVAR, TAG_COMB, TAG_CONST, TAG_FVAR, compute_cols as c,
    hyp_cols as h, sort_cols as k, subst_cols as s,
};

fn one_hot<E: AirField>(f: &mut ConstraintFolder<E>, selectors: &[E], active: E) {
    for &flag in selectors {
        f.assert_bool(flag);
    }
    f.assert_zero_everywhere(selectors.iter().copied().sum::<E>() - active);
}

fn from_bytes<E: AirField>(b0: E, b1: E, b2: E, b3: E) -> E {
    b0 + E::from_u32(256) * b1 + E::from_u32(65536) * b2 + E::from_u32(1 << 24) * b3
}

pub(super) fn hypothesis<E: AirField>(r: &[E], next: &[E], f: &mut ConstraintFolder<E>) {
    let one = E::from_u32(1);
    let empty = E::from_u32(EMPTY_HYPS_ID);
    // Node rows are the numbered prefix Empty, Cons(2), Cons(3), ... .
    let node = r[h::IS_EMPTY] + r[h::IS_CONS];
    f.assert_zero_first_row(r[h::IS_EMPTY] - r[h::ACTIVE]);
    f.assert_zero_transition(next[h::IS_EMPTY]);
    f.assert_zero_transition(next[h::IS_CONS] * (one - node));
    f.assert_zero_transition(next[h::IS_CONS] * (next[h::SET_ID] - r[h::SET_ID] - one));
    f.assert_zero_everywhere((one - r[h::IS_CONS]) * r[h::STRUCT_MULT]);
    let cases = &r[h::C_SING..=h::C_NFV_CONS];
    one_hot(f, cases, r[h::IS_OP]);
    let [sing, ul, ur, eq, lt, gt, re, hit, past, rec, ne, nc] = *cases else {
        unreachable!()
    };
    let merge = eq + lt + gt;
    let remove = re + hit + past + rec;
    let not_fv = ne + nc;
    f.assert_zero_everywhere(
        r[h::OP_TAG]
            - sing
            - E::from_u32(2) * (ul + ur + merge)
            - E::from_u32(3) * remove
            - E::from_u32(4) * not_fv,
    );
    f.assert_zero_everywhere((one - not_fv) * r[h::VAR_TY]);
    f.assert_zero_everywhere(r[h::HAS_HS_A] - merge - hit - past - rec - nc);
    f.assert_zero_everywhere(r[h::HAS_HS_B] - merge);
    f.assert_zero_everywhere(r[h::HAS_HS_RES] - sing - merge - rec);
    f.assert_zero_everywhere(r[h::HAS_SUB_OP] - merge - rec - nc);
    f.assert_zero_everywhere(r[h::HAS_DIFF_RANGE] - lt - gt - past - rec);

    let (a, b, res) = (r[h::LHS_ID], r[h::RHS_ID], r[h::RES_ID]);
    let (ha, hb) = (r[h::HA], r[h::HB]);
    f.assert_zero_everywhere((sing + ul + re + ne) * (a - empty));
    f.assert_zero_everywhere(ul * (res - b));
    f.assert_zero_everywhere(ur * (b - empty) * (b - a));
    f.assert_zero_everywhere((ur + past) * (res - a));
    f.assert_zero_everywhere((re + not_fv) * (res - empty));
    f.assert_zero_everywhere(eq * (ha - hb));
    f.assert_zero_everywhere(hit * (ha - b));
    f.assert_zero_everywhere(hit * (res - r[h::TA]));
    let gap = one + from_bytes(r[h::DIFF_B0], r[h::DIFF_B1], r[h::DIFF_B2], r[h::DIFF_B3]);
    f.assert_zero_everywhere(lt * (hb - ha - gap));
    f.assert_zero_everywhere(gt * (ha - hb - gap));
    f.assert_zero_everywhere(past * (ha - b - gap));
    f.assert_zero_everywhere(rec * (b - ha - gap));
}

pub(super) fn sort<E: AirField>(r: &[E], f: &mut ConstraintFolder<E>) {
    let kinds = &r[k::K_TOP..=k::K_CONJ];
    one_hot(f, kinds, r[k::ACTIVE]);
    let tag = kinds
        .iter()
        .enumerate()
        .map(|(i, &flag)| E::from_u32(i as u32 + 1) * flag)
        .sum::<E>();
    f.assert_zero_everywhere(r[k::KIND_TAG] - tag);
    f.assert_zero_everywhere(r[k::K_TOP] * (r[k::SORT_ID] - E::from_u32(1)));
    f.assert_zero_everywhere(r[k::K_TOP] * r[k::ARG0]);
    f.assert_zero_everywhere((r[k::ACTIVE] - r[k::K_ARITY]) * r[k::ARG1]);
}

pub(super) fn substitution<E: AirField>(r: &[E], f: &mut ConstraintFolder<E>) {
    let one = E::from_u32(1);
    let active = r[s::ACTIVE];
    let (leaf, comb, abs) = (r[s::S_LEAF], r[s::S_COMB], r[s::S_ABS]);
    let (open, close, term, ty) = (r[s::K_OPEN], r[s::K_CLOSE], r[s::K_TSUB], r[s::K_TINST]);
    let (hit, dec, id) = (r[s::LEAF_HIT], r[s::LEAF_DEC], r[s::LEAF_ID]);
    let (bv, fv) = (r[s::SRC_BVAR], r[s::SRC_FVAR]);
    one_hot(f, &[leaf, comb, abs], active);
    one_hot(f, &[open, close, term, ty], active);
    one_hot(f, &[hit, dec, id], leaf);
    one_hot(f, &[bv, fv, leaf - bv - fv], leaf);
    f.assert_zero_everywhere(
        r[s::KIND_TAG]
            - open
            - E::from_u32(2) * close
            - E::from_u32(3) * term
            - E::from_u32(4) * ty,
    );
    f.assert_zero_everywhere(r[s::HAS_DST_TS] - active);
    f.assert_zero_everywhere(r[s::HAS_SUB0] - comb - abs);
    f.assert_zero_everywhere(r[s::HAS_SUB1] - comb);
    let src_tag = bv * E::from_u32(TAG_BVAR)
        + fv * E::from_u32(TAG_FVAR)
        + (leaf - bv - fv) * E::from_u32(TAG_CONST)
        + comb * E::from_u32(TAG_COMB)
        + abs * E::from_u32(TAG_ABS);
    let (src, dst, aux) = (r[s::SRC_TERM], r[s::DST_TERM], r[s::AUX_PARAM]);
    let (a, b, depth) = (r[s::SRC_A0], r[s::DST_A0], r[s::DEPTH]);
    let (sty, dty) = (r[s::SRC_TY], r[s::DST_TY]);
    f.assert_zero_everywhere(r[s::SRC_TAG] - src_tag);
    f.assert_zero_everywhere((comb + abs + ty * leaf) * (r[s::DST_TAG] - r[s::SRC_TAG]));
    f.assert_zero_everywhere(abs * (one - ty) * (a - b));
    f.assert_zero_everywhere((term + ty) * depth);
    f.assert_zero_everywhere((active - ty) * (sty - dty));
    f.assert_zero_everywhere(ty * leaf * (a - b));
    f.assert_zero_everywhere((one - ty) * id * (src - dst));
    f.assert_zero_everywhere(ty * hit);
    f.assert_zero_everywhere(term * hit * (one - fv));

    // Open: exactly one of index == depth, index > depth and index < depth.
    let opening = open * hit;
    f.assert_zero_everywhere(opening * (one - bv));
    f.assert_zero_everywhere(opening * (a - depth));
    f.assert_zero_everywhere(opening * (dst - aux));
    f.assert_zero_everywhere(dec * (one - open));
    f.assert_zero_everywhere(dec * (one - bv));
    f.assert_zero_everywhere(dec * (b + one - a));
    f.assert_zero_everywhere(r[s::HAS_DIFF] - open * bv + opening);
    let gap = one + r[s::DIFF_B0] + E::from_u32(256) * r[s::DIFF_B1];
    f.assert_zero_everywhere(dec * (a - depth - gap));
    f.assert_zero_everywhere((r[s::HAS_DIFF] - dec) * (depth - a - gap));

    // Close: the name and type must both match. A mismatch is witnessed
    // by a linear combination of the two differences equalling one.
    let closing = close * hit;
    let type_diff = sty - r[s::SUBST_ID];
    f.assert_zero_everywhere(closing * (one - fv));
    f.assert_zero_everywhere(closing * (a - aux));
    f.assert_zero_everywhere(closing * type_diff);
    f.assert_zero_everywhere(closing * (b - depth));
    f.assert_zero_everywhere((closing + dec) * (r[s::DST_TAG] - E::from_u32(TAG_BVAR)));
    f.assert_zero_everywhere(
        (a - aux) * r[s::NAME_INV] + type_diff * r[s::TYPE_INV] - close * fv + closing,
    );
}

pub(super) fn compute<E: AirField>(r: &[E], f: &mut ConstraintFolder<E>) {
    let one = E::from_u32(1);
    let (x, y, out, a, b) = (r[c::ARG0], r[c::ARG1], r[c::OUT], r[c::AUX0], r[c::AUX1]);
    let (add, sub, mul) = (r[c::IS_ADD], r[c::IS_SUB], r[c::IS_MUL]);
    let (divmod, nz, modulo) = (r[c::IS_DIVMOD], r[c::IS_DIV_NZ], r[c::IS_MOD]);
    let (eq, lt, constant) = (r[c::IS_EQ], r[c::IS_LT], r[c::IS_CONST]);
    let top = r[c::IS_TOP_BRIDGE];
    let ret = r[c::IS_INTERNAL_RET];
    // Ordered as CvOp, with separate selectors for internal and outer returns.
    let ops = [
        constant,
        add,
        sub,
        mul,
        divmod - modulo,
        modulo,
        lt,
        eq,
        r[c::IS_PAIR],
        r[c::IS_FST],
        r[c::IS_SND],
        r[c::IS_PAIR_TEST],
        top + ret,
        r[c::IS_CALLSITE],
    ];
    one_hot(f, &ops, r[c::ACTIVE]);
    let tag = ops
        .iter()
        .enumerate()
        .map(|(i, &flag)| E::from_u32(i as u32 + 1) * flag)
        .sum::<E>();
    f.assert_zero_everywhere(r[c::OP_TAG] - tag);
    f.assert_bool(top);
    f.assert_bool(ret);
    f.assert_zero_everywhere((one - top) * r[c::BRIDGE_MULT]);
    f.assert_zero_everywhere(top * (r[c::CALL_ID] - one));
    f.assert_zero_everywhere(constant * (out - x));
    f.assert_zero_everywhere(add * (x + y - out));
    f.assert_zero_everywhere(mul * (x * y - out));
    f.assert_zero_everywhere(sub * a * (a - one));
    f.assert_zero_everywhere(sub * ((one - a) * b - out));
    f.assert_zero_everywhere(sub * (x - y - b + a * (b + b + one)));
    f.assert_zero_everywhere((eq + lt + r[c::IS_PAIR_TEST]) * out * (out - one));
    f.assert_zero_everywhere(eq * out * (x - y));
    f.assert_zero_everywhere(eq * ((x - y) * a + out - one));
    f.assert_zero_everywhere(lt * (x - y - a + out * (a + a + one)));

    // HOL division by zero returns quotient zero and remainder x.
    f.assert_bool(nz);
    f.assert_zero_everywhere(nz * (one - divmod));
    f.assert_zero_everywhere(y * r[c::DIV_INV] - nz);
    f.assert_zero_everywhere((divmod - nz) * y);
    f.assert_zero_everywhere((divmod - nz) * a);
    f.assert_zero_everywhere(divmod * (a * y + b - x));
    f.assert_zero_everywhere((divmod - modulo) * (out - a));
    f.assert_zero_everywhere(modulo * (out - b));

    let range = r[c::RANGE_VAL];
    f.assert_zero_everywhere(r[c::HAS_RANGE] - constant - add - mul - sub - lt - nz);
    f.assert_zero_everywhere(
        range - (constant + add + mul) * out - sub * b - lt * a - nz * (y - b - one),
    );
    f.assert_zero_everywhere(range - from_bytes(r[c::RB0], r[c::RB1], r[c::RB2], r[c::RB3]));
}
