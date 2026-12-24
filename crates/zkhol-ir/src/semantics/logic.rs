use super::{B, Check, Emit, Flow::*, K, bind as m, image as i, part as p, scan as q, ty as u};
use crate::tables::{
    proof_cols as pr, sort_cols as s, subst_cols as w, term_cols as v, type_cols as t,
};
use zkhol_field::AirField;

pub(super) fn links<E: zkhol_field::packed::LookupValue>(k: K, r: &[E], emit: &mut Emit<E>) {
    let c = E::constant;
    let (z, one, a) = (c(0), c(1), r[0]);
    match k {
        K::TypeTable => {
            emit(
                B::TypeShape,
                a,
                &[
                    r[t::TYPE_ID],
                    r[t::IS_TVAR],
                    r[t::SORT_ID],
                    r[t::SYM_LO],
                    r[t::SYM_HI],
                    r[t::CON_ID],
                    r[t::HAS_ARG0],
                    r[t::HAS_ARG1],
                    r[t::ARG0],
                    r[t::ARG1],
                ],
                Write(t::SHAPE_MULT),
            );
            emit(
                B::Rom,
                r[t::IS_TCON],
                &[
                    c(6),
                    r[t::CON_ID],
                    r[t::SYM_LO],
                    r[t::SYM_HI],
                    r[t::ARITY],
                    r[t::IS_FUN],
                ],
                Read,
            );
            emit(
                B::Rom,
                r[t::IS_TVAR],
                &[one, r[t::SORT_ID], r[t::SORT_LO], r[t::SORT_HI]],
                Read,
            );
        }
        K::TermTable => {
            emit(
                B::Variable,
                a,
                &[r[v::TERM_ID], r[v::IS_FVAR], r[v::TY_ID]],
                Write(v::VARIABLE_MULT),
            );
            emit(
                B::TermSymbol,
                r[v::IS_FVAR] + r[v::IS_CONST],
                &[r[v::TERM_ID], r[v::SYM_LO], r[v::SYM_HI]],
                Write(v::SYMBOL_MULT),
            );
        }
        K::Binding => {
            emit(
                B::MapStart,
                r[m::START],
                &r[m::ADDR..=m::LEFT],
                Write(m::START_MULT),
            );
            for &d in &r[m::D0..=m::D3] {
                emit(B::Range8, r[m::HAS_NEXT], &[d], Read);
            }
            emit(B::Range8, r[m::HAS_NEXT], &[r[m::D3] * c(4)], Read);
            emit(
                B::Binding,
                a,
                &[
                    r[m::ADDR],
                    r[m::KIND],
                    r[m::LEFT],
                    r[m::KEY],
                    r[m::VALUE],
                    r[m::END],
                ],
                Write(m::MULT),
            );
            emit(B::Variable, r[m::TERM], &[r[m::KEY], one, r[m::TY]], Read);
            emit(
                B::Variable,
                r[m::TERM],
                &[r[m::VALUE], r[m::DST_FV], r[m::TY]],
                Read,
            );
            emit(
                B::TypeShape,
                r[m::TYPE],
                &[r[m::KEY], one, r[m::TY], r[m::LO], r[m::HI]],
                Read,
            );
            emit(
                B::SortCheck,
                r[m::TYPE],
                &[r[m::WID], r[m::VALUE], r[m::TY]],
                Read,
            );
        }
        K::Resolve => {
            emit(B::Resolve, a, &r[q::ADDR..=q::DST], Write(q::MULT));
            emit(
                B::Binding,
                a,
                &[
                    r[q::ADDR],
                    r[q::KIND],
                    r[q::LEFT],
                    r[q::KEY],
                    r[q::VALUE],
                    r[q::END],
                ],
                Read,
            );
            emit(
                B::Resolve,
                r[q::MORE],
                &[
                    r[q::ADDR] + one,
                    r[q::KIND],
                    r[q::LEFT] - one,
                    r[q::SRC],
                    r[q::DST],
                ],
                Read,
            );
        }
        K::SubstTable => {
            let symbol = r[w::K_TINST] * (r[w::S_LEAF] - r[w::SRC_BVAR]);
            for col in [w::SRC_TERM, w::DST_TERM] {
                emit(
                    B::TermSymbol,
                    symbol,
                    &[r[col], r[w::SYM_LO], r[w::SYM_HI]],
                    Read,
                );
            }
            let (addr, len) = (r[w::SUBST_ID], r[w::AUX_PARAM]);
            emit(
                B::Resolve,
                r[w::K_TSUB] * r[w::SRC_FVAR],
                &[addr, c(3), len, r[w::SRC_TERM], r[w::DST_TERM]],
                Read,
            );
            emit(
                B::TypeImage,
                r[w::K_TINST],
                &[addr, len, r[w::SRC_TY], r[w::DST_TY]],
                Read,
            );
            emit(
                B::TypeImage,
                r[w::K_TINST] * r[w::S_ABS],
                &[addr, len, r[w::SRC_A0], r[w::DST_A0]],
                Read,
            );
        }
        K::TypeImage => {
            let (addr, len, src, dst) = (r[u::ADDR], r[u::LEFT], r[u::SRC], r[u::DST]);
            emit(B::TypeImage, a, &r[u::ADDR..=u::DST], Write(u::MULT));
            emit(
                B::TypeShape,
                a,
                &[
                    src,
                    r[u::TV],
                    r[u::SORT],
                    r[u::LO],
                    r[u::HI],
                    r[u::CON],
                    r[u::HAS0],
                    r[u::HAS1],
                    r[u::A],
                    r[u::B],
                ],
                Read,
            );
            emit(
                B::TypeShape,
                a - r[u::TV],
                &[
                    dst,
                    z,
                    z,
                    r[u::LO],
                    r[u::HI],
                    r[u::CON],
                    r[u::HAS0],
                    r[u::HAS1],
                    r[u::X],
                    r[u::Y],
                ],
                Read,
            );
            emit(B::Resolve, r[u::TV], &[addr, c(4), len, src, dst], Read);
            emit(
                B::TypeImage,
                r[u::HAS0],
                &[addr, len, r[u::A], r[u::X]],
                Read,
            );
            emit(
                B::TypeImage,
                r[u::HAS1],
                &[addr, len, r[u::B], r[u::Y]],
                Read,
            );
        }
        K::ProofRuleTable => {
            emit(B::ProofIndex, a, &[r[pr::THM_ID]], Once);
            emit(B::ProofIndex, a, &[r[pr::THM_ID] + one], Read);
            for (gate, start) in [(pr::HAS_PREM1, pr::GAP1), (pr::HAS_PREM2, pr::GAP2)] {
                for &b in &r[start..start + 4] {
                    emit(B::Range8, r[gate], &[b], Read);
                }
                emit(B::Range8, r[gate], &[r[start + 3] * c(64)], Read);
            }
            let inst = r[pr::R_INST] + r[pr::R_INST_TYPE];
            emit(
                B::MapStart,
                inst,
                &[r[pr::AUX1], c(3) + r[pr::R_INST_TYPE], r[pr::AUX3]],
                Read,
            );
            emit(
                B::HypImage,
                inst,
                &[
                    r[pr::AUX1],
                    c(3) + r[pr::R_INST_TYPE],
                    r[pr::AUX3],
                    r[pr::PREM1_H],
                    r[pr::HYPS_ID],
                ],
                Read,
            );
            emit(
                B::PublicCompute,
                r[pr::R_COMPUTE],
                &[r[pr::AUX1], r[pr::AUX2]],
                Once,
            );
        }
        K::HypImage => {
            let cons = a - r[i::EMPTY];
            let (addr, kind, len) = (r[i::ADDR], r[i::KIND], r[i::LEFT]);
            emit(B::HypImage, a, &r[i::ADDR..=i::DST], Once);
            emit(
                B::HypStruct,
                cons,
                &[r[i::SRC], r[i::HEAD], r[i::TAIL]],
                Read,
            );
            emit(
                B::SubstRel,
                cons,
                &[addr, kind, r[i::HEAD], r[i::RESULT], len, z],
                Read,
            );
            emit(
                B::HypOp,
                cons,
                &[one, one, r[i::RESULT], r[i::SINGLE], z],
                Read,
            );
            emit(
                B::HypOp,
                cons,
                &[c(2), r[i::SINGLE], r[i::SUB], r[i::DST], z],
                Read,
            );
            emit(
                B::HypImage,
                cons,
                &[addr, kind, len, r[i::TAIL], r[i::SUB]],
                Read,
            );
        }
        K::SortClassTable => {
            let (tv, ar) = (r[s::K_TVAR], r[s::K_ARITY]);
            let (tid, sid) = (r[s::TYPE_ID], r[s::SORT_ID]);
            emit(
                B::TypeShape,
                tv + ar,
                &[
                    tid,
                    tv,
                    tv * r[s::ARG0],
                    r[s::LO],
                    r[s::HI],
                    ar * r[s::ARG0],
                    r[s::HAS0],
                    r[s::HAS1],
                    r[s::TY0],
                    r[s::TY1],
                ],
                Read,
            );
            emit(B::Rom, tv, &[c(2), r[s::ARG0], sid], Read);
            emit(
                B::Rom,
                ar,
                &[
                    c(3),
                    r[s::ARITY_ID],
                    r[s::ARG0],
                    r[s::LO],
                    r[s::HI],
                    r[s::CLASS],
                    sid,
                    r[s::HAS0] + r[s::HAS1],
                    r[s::REQ0],
                    r[s::REQ1],
                ],
                Read,
            );
            emit(
                B::SortCheck,
                r[s::HAS0],
                &[r[s::W0], r[s::TY0], r[s::REQ0]],
                Read,
            );
            emit(
                B::SortCheck,
                r[s::HAS1],
                &[r[s::W1], r[s::TY1], r[s::REQ1]],
                Read,
            );
            emit(B::Rom, r[s::K_CONJ], &[c(5), sid, r[s::ARG0]], Read);
            emit(
                B::SortPart,
                r[s::K_CONJ],
                &[r[s::WITNESS_ID], tid, sid, r[s::ARG0]],
                Read,
            );
        }
        K::SortPart => {
            emit(B::SortPart, a, &r[p::WID..=p::POS], Once);
            emit(
                B::Rom,
                a,
                &[c(4), r[p::SORT], r[p::POS], r[p::SINGLE], r[p::LAST]],
                Read,
            );
            emit(
                B::SortCheck,
                a,
                &[r[p::SUB_WID], r[p::TY], r[p::SINGLE]],
                Read,
            );
            emit(
                B::SortPart,
                a - r[p::LAST],
                &[r[p::WID], r[p::TY], r[p::SORT], r[p::POS] - one],
                Read,
            );
        }
        _ => {}
    }
}

pub(super) fn constraints<E: AirField>(k: K, r: &[E], n: &[E], f: &mut impl Check<E>) {
    let c = E::from_u32;
    let (one, a) = (c(1), r[0]);
    match k {
        K::TypeTable => {
            f.first(r[t::TYPE_ID] - a);
            f.first(r[t::IS_TCON] - one);
            f.first(r[t::CON_ID]); // TypeId 1 is the built-in bool.
            f.transition(n[0] * (n[t::TYPE_ID] - r[t::TYPE_ID] - one));
            f.zero(r[t::ARITY] - r[t::HAS_ARG0] - r[t::HAS_ARG1]);
            f.zero((one - r[t::HAS_ARG0]) * r[t::HAS_ARG1]);
            f.zero((one - r[t::HAS_ARG0]) * r[t::ARG0]);
            f.zero((one - r[t::HAS_ARG1]) * r[t::ARG1]);
            f.zero((one - r[t::IS_TVAR]) * r[t::SORT_ID]);
            f.zero(r[t::IS_TVAR] * r[t::CON_ID]);
        }
        K::TermTable => {
            f.first(r[v::TERM_ID] - a);
            f.transition(n[0] * (n[v::TERM_ID] - r[v::TERM_ID] - one));
        }
        K::Binding => {
            let end = r[m::END];
            for j in [m::END, m::TERM, m::TYPE] {
                f.bit(r[j]);
            }
            f.zero(end + r[m::TERM] + r[m::TYPE] - a);
            f.zero(r[m::TERM] * (r[m::KIND] - c(3)));
            f.zero(r[m::TYPE] * (r[m::KIND] - c(4)));
            f.zero(end * r[m::LEFT]);
            f.first(r[m::ADDR] - a);
            f.first(r[m::START] - a);
            f.transition(n[m::START] - end * n[0]);
            f.bit(r[m::HAS_NEXT]);
            f.transition(r[m::HAS_NEXT] - (a - end) * (one - n[m::END]));
            f.last(r[m::HAS_NEXT]);
            let gap =
                one + r[m::D0] + c(256) * r[m::D1] + c(65536) * r[m::D2] + c(1 << 24) * r[m::D3];
            f.transition(r[m::HAS_NEXT] * (n[m::KEY] - r[m::KEY] - gap));
            f.transition(n[0] * (n[m::ADDR] - r[m::ADDR] - one));
            f.transition((a - end) * (one - n[0]));
            f.transition((a - end) * (n[m::KIND] - r[m::KIND]));
            f.transition((a - end) * (n[m::LEFT] - r[m::LEFT] + one));
            f.last(a - end);
        }
        K::Resolve => {
            let (end, hit, more) = (r[q::END], r[q::HIT], r[q::MORE]);
            f.bit(hit);
            f.bit(more);
            f.zero(end + hit + more - a);
            let delta = r[q::SRC] - r[q::KEY];
            f.zero(hit * delta);
            f.zero(delta * r[q::INV] - more);
            f.zero(hit * (r[q::DST] - r[q::VALUE]));
            f.zero(end * (r[q::DST] - r[q::SRC]));
        }
        K::HypImage => {
            f.bit(r[i::EMPTY]);
            f.zero(r[i::EMPTY] * (r[i::SRC] - one));
            f.zero(r[i::EMPTY] * (r[i::DST] - one));
        }
        K::SortClassTable => {
            let ar = r[s::K_ARITY];
            f.zero(ar * (r[s::ARG1] - r[s::CLASS] * c(65536) - r[s::ARITY_ID]));
            for j in [s::HAS0, s::HAS1] {
                f.zero((one - ar) * r[j]);
            }
        }
        K::ProofRuleTable => {
            for (gate, id, start) in [
                (pr::HAS_PREM1, pr::PREM1_ID, pr::GAP1),
                (pr::HAS_PREM2, pr::PREM2_ID, pr::GAP2),
            ] {
                let gap = r[start]
                    + c(256) * r[start + 1]
                    + c(65536) * r[start + 2]
                    + c(1 << 24) * r[start + 3];
                f.zero(r[gate] * (r[pr::THM_ID] - r[id] - one - gap));
            }
        }
        K::SortPart => f.bit(r[p::LAST]),
        _ => {}
    }
}
