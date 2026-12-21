pub mod cv;
pub mod eval;

pub use cv::{CvArena, CvExpr, CvFn, CvId, CvOp, CvProgram, CvVal};
pub use eval::{ComputeError, ComputeStepRow, ComputeTrace, CvEvaluator, encode_num_term, eval_and_bridge_to_hol};

#[cfg(test)]
mod tests {
    use super::*;
    use zkhol_hol::HolKernel;

    #[test]
    fn test_fib_gcd_fact_and_hol_bridge() {
        let (fib_prog, fib_id) = CvProgram::with_fib();
        let mut kernel = HolKernel::new();
        let (thm, trace) = eval_and_bridge_to_hol(&mut kernel, &fib_prog, fib_id, &[20], 1).unwrap();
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
