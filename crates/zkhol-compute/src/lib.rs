pub mod cv;
#[cfg(feature = "evaluator")]
pub mod eval;

pub use cv::{CvArena, CvExpr, CvFn, CvId, CvOp, CvProgram, CvVal};
#[cfg(feature = "evaluator")]
pub use eval::{
    ComputeError, ComputeStepRow, ComputeTrace, CvEvaluator, encode_num_term,
    eval_and_bridge_to_hol,
};

#[cfg(all(test, feature = "evaluator"))]
mod tests {
    use super::*;
    use zkhol_hol::HolKernel;

    #[test]
    fn independent_calls_and_limb_bounds() {
        let (mut program, id) = CvProgram::with_gcd();
        let literal = program.add_fn("large", 0, CvExpr::Num(1 << 30));
        let mut ev = CvEvaluator::new(&program, 1, 1000);
        for _ in 0..2 {
            let (_, trace) = ev.eval_call(id, &[1071, 462]).unwrap();
            assert_eq!(trace.rows.iter().filter(|r| r.is_top_bridge).count(), 1);
            assert_eq!(trace.rows.last().unwrap().call_id, 1);
            assert_eq!(trace.rows[0].step, 1);
        }
        assert!(matches!(
            ev.eval_call(id, &[1 << 30, 0]),
            Err(ComputeError::Overflow)
        ));
        assert!(matches!(
            ev.eval_call(literal, &[]),
            Err(ComputeError::Overflow)
        ));
    }

    #[test]
    fn test_fib_gcd_fact_and_hol_bridge() {
        let (fib_prog, fib_id) = CvProgram::with_fib();
        let mut kernel = HolKernel::new();
        let (thm, trace) =
            eval_and_bridge_to_hol(&mut kernel, &fib_prog, fib_id, &[20], 1).unwrap();
        assert_eq!(trace.output, 6765);
        assert!(!trace.rows.is_empty());
        assert_eq!(kernel.steps().len(), 1);
        assert_eq!(kernel.get_thm(thm).aux1, 1);

        let (gcd_prog, gcd_id) = CvProgram::with_gcd();
        let mut ev = CvEvaluator::new(&gcd_prog, 2, 10000);
        let (_, gcd_trace) = ev.eval_call(gcd_id, &[1071, 462]).unwrap();
        assert_eq!(gcd_trace.output, 21);

        let (fact_prog, fact_id) = CvProgram::with_fact();
        let mut ev2 = CvEvaluator::new(&fact_prog, 3, 10000);
        let (_, fact_trace) = ev2.eval_call(fact_id, &[10]).unwrap();
        assert_eq!(fact_trace.output, 3_628_800);
    }
}
