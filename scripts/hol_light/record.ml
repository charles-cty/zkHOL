(* Load immediately after fusion.ml. Distinct proofs can have the same sequent. *)
module Zk_key = struct
  type t = thm
  let equal a b = a == b
  let hash = Hashtbl.hash_param 48 128
end;;
module Zk_steps = Hashtbl.Make(Zk_key);;

type zk_rule =
  | Unary_term of string * term
  | Binary_rule of string * thm * thm
  | Abstract_rule of term * thm
  | Subst_types of (hol_type * hol_type) list * thm
  | Subst_terms of (term * term) list * thm
  | Basic_def of string * hol_type * term
  | Type_def of string * string * string * thm * thm * thm
  | Primitive_axiom of term;;

let zk_steps : zk_rule Zk_steps.t = Zk_steps.create 4096;;
let zk_constants : (string,thm) Hashtbl.t = Hashtbl.create 128;;
let zk_types : (string,thm) Hashtbl.t = Hashtbl.create 32;;
let zk_primitive_types : (string,int) Hashtbl.t = Hashtbl.create 8;;
let zk_primitive_constants : (string,hol_type) Hashtbl.t = Hashtbl.create 8;;
let zk_record rule th = Zk_steps.add zk_steps th rule; th;;

module Hol = struct
  include Hol
  let REFL t = zk_record (Unary_term ("REFL",t)) (Hol.REFL t)
  let BETA t = zk_record (Unary_term ("BETA",t)) (Hol.BETA t)
  let ASSUME t = zk_record (Unary_term ("ASSUME",t)) (Hol.ASSUME t)
  let ABS v p = zk_record (Abstract_rule (v,p)) (Hol.ABS v p)
  let TRANS a b = zk_record (Binary_rule ("TRANS",a,b)) (Hol.TRANS a b)
  let MK_COMB (a,b) = zk_record (Binary_rule ("MK_COMB",a,b)) (Hol.MK_COMB (a,b))
  let EQ_MP a b = zk_record (Binary_rule ("EQ_MP",a,b)) (Hol.EQ_MP a b)
  let DEDUCT_ANTISYM_RULE a b =
    zk_record (Binary_rule ("DEDUCT_ANTISYM",a,b)) (Hol.DEDUCT_ANTISYM_RULE a b)
  let INST_TYPE s p = zk_record (Subst_types (s,p)) (Hol.INST_TYPE s p)
  let INST s p = zk_record (Subst_terms (s,p)) (Hol.INST s p)
  let new_type (n,arity) =
    Hol.new_type (n,arity); Hashtbl.add zk_primitive_types n arity
  let new_constant (n,ty) =
    Hol.new_constant (n,ty); Hashtbl.add zk_primitive_constants n ty
  let new_axiom t = zk_record (Primitive_axiom t) (Hol.new_axiom t)
  let new_basic_definition t =
    let th = Hol.new_basic_definition t in
    let lhs,rhs = dest_eq (concl th) in
    let n,ty = dest_const lhs in
    Hashtbl.add zk_constants n th;
    zk_record (Basic_def (n,ty,rhs)) th
  let new_basic_type_definition n (a,r) p =
    let x,y = Hol.new_basic_type_definition n (a,r) p in
    let rule = Type_def (n,a,r,p,x,y) in
    Hashtbl.add zk_types n x;
    Hashtbl.add zk_constants a x;
    Hashtbl.add zk_constants r y;
    zk_record rule x,zk_record rule y
end;;
include Hol;;
