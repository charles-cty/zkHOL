(* A trace contains only the selected derivations and their symbol dependencies. *)
let zk_atom s =
  let buf = Buffer.create 16 in
  if s = "" then failwith "empty HOL Light identifier";
  String.iter (fun c ->
    if Char.code c <= 32 || Char.code c >= 127 || c = '#' || c = '%'
    then Printf.bprintf buf "%%%02X" (Char.code c)
    else Buffer.add_char buf c) s;
  Buffer.contents buf;;

let zk_primitive table n =
  match Hashtbl.find_opt table n with
  | Some value -> value
  | None -> failwith ("unrecorded declaration: " ^ n);;

let zk_export path standard_axioms roots =
  let channel = open_out path in
  let emit words = output_string channel (String.concat " " words ^ "\n") in
  let ids = Zk_steps.create 1024 and types = Hashtbl.create 128
  and terms = Hashtbl.create 1024 and declared = Hashtbl.create 128 in
  let counter = ref 0 in
  let fresh prefix = incr counter; prefix ^ string_of_int !counter in
  let assign id op args = emit (id :: "=" :: op :: args) in
  let intern table key prefix build =
    match Hashtbl.find_opt table key with
    | Some id -> id
    | None -> let id = fresh prefix in
              let op,args = build () in
              assign id op args; Hashtbl.add table key id; id in
  let subst encode pairs =
    (* HOL Light takes the first image of each variable. *)
    let rec loop seen = function
      | [] -> []
      | (_,src)::rest when List.mem src seen -> loop seen rest
      | (dst,src)::rest ->
          let x = encode src in let y = encode dst in
          x :: y :: loop (src::seen) rest in
    loop [] pairs in
  let rec ty t = intern types t "t" (fun () ->
    match t with
    | Tyvar n -> "TYVAR",[zk_atom n]
    | Tyapp (n,args) ->
        if n <> "bool" && n <> "fun" then
          declare "type" zk_types n (fun () ->
            emit ["NEW_TYPE";zk_atom n;string_of_int (zk_primitive zk_primitive_types n)]);
        "TYAPP",zk_atom n :: List.map ty args)
  and tm t = intern terms t "m" (fun () ->
    match t with
    | Var (n,t) -> "VAR",[zk_atom n;ty t]
    | Const (n,t) ->
        if n <> "=" then
          declare "const" zk_constants n (fun () ->
            emit ["NEW_CONSTANT";zk_atom n;ty (zk_primitive zk_primitive_constants n)]);
        "CONST",[zk_atom n;ty t]
    | Comb (f,x) -> "COMB",[tm f;tm x]
    | Abs (v,b) -> let n,t = dest_var v in "ABS",[zk_atom n;ty t;tm b])
  and declare kind table name primitive =
    if not (Hashtbl.mem declared (kind,name)) then begin
      (match Hashtbl.find_opt table name with
       | Some th -> ignore (visit th)
       | None -> primitive ());
      Hashtbl.add declared (kind,name) ()
    end
  and visit th =
    match Zk_steps.find_opt ids th with
    | Some id -> id
    | None ->
      let record op args =
        let id = fresh "p" in assign id op args; Zk_steps.add ids th id; id in
      match Zk_steps.find_opt zk_steps th with
      | None -> failwith "missing HOL Light kernel step"
      | Some (Unary_term (op,t)) -> record op [tm t]
      | Some (Binary_rule (op,a,b)) -> record op [visit a;visit b]
      | Some (Abstract_rule (v,p)) ->
          let n,t = dest_var v in record "ABS_THM" [zk_atom n;ty t;visit p]
      | Some (Subst_types (s,p)) ->
          let pairs = List.filter (fun (_,v) -> is_vartype v) s in
          record "INST_TYPE" (visit p :: subst ty pairs)
      | Some (Subst_terms (s,p)) -> record "INST" (visit p :: subst tm s)
      | Some (Basic_def (n,t,b)) -> record "NEW_BASIC_DEFINITION" [zk_atom n;ty t;tm b]
      | Some (Type_def (n,a,r,p,x,y)) ->
          let prem = visit p in
          let i = fresh "p" and j = fresh "p" in
          assign i "TYPEDEF" [j;zk_atom n;zk_atom a;zk_atom r;prem];
          Zk_steps.add ids x i; Zk_steps.add ids y j;
          Zk_steps.find ids th
      | Some (Primitive_axiom t) ->
          (* new_axiom has no name argument. Use a selected binding if available. *)
          let prop = tm t in
          let name = match List.find_opt (fun (_,ax) -> ax == th) (standard_axioms @ roots) with
            | Some (name,_) -> name
            | None -> "HOL_LIGHT_AXIOM_" ^ prop in
          record "AXIOM" [zk_atom name;prop] in
  Fun.protect ~finally:(fun () -> close_out channel) (fun () ->
    emit ["PROFILE";"HOL_LIGHT"];
    List.iter (fun (name,th) ->
      let id = visit th in
      let hs,c = dest_thm th in
      emit ("CHECK" :: id :: tm c :: List.map tm hs);
      emit ["EXPORT";id;zk_atom name]) roots);;
