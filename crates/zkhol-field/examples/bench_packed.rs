//! Run with RAYON_NUM_THREADS=1 cargo run -p zkhol-field --release --example bench_packed
use rayon::prelude::*;
use std::hint::black_box;
use std::time::Instant;
use zkhol_field::{
    BabyBear, Digest, ZERO_DIGEST, poseidon2, poseidon2_compress, poseidon2_hash, simd,
};

fn compare(name: &str, scalar: impl Fn() -> Vec<Digest>, packed: impl Fn() -> Vec<Digest>) {
    assert_eq!(scalar(), packed());
    let measure = |run: &dyn Fn() -> Vec<Digest>| {
        let mut times = [0.0; 7];
        for ms in &mut times {
            let start = Instant::now();
            black_box(run());
            *ms = start.elapsed().as_secs_f64() * 1000.;
        }
        times.sort_by(f64::total_cmp);
        times[3]
    };
    let a = measure(&scalar);
    let b = measure(&packed);
    println!(
        "{name}: scalar {a:.2} ms, dispatched {b:.2} ms, {:.2}x",
        a / b
    );
}

fn main() {
    const N: usize = 8192;
    const COLS: usize = 32;
    println!(
        "threads={} avx2={} avx512f={}",
        rayon::current_num_threads(),
        simd::has_avx2(),
        simd::has_avx512()
    );
    let columns: Vec<Vec<_>> = (0..COLS)
        .map(|k| {
            (0..N)
                .map(|i| BabyBear::from_u64(((k * N + i) as u64) * 2654435761))
                .collect()
        })
        .collect();
    compare(
        "8192 x 32 leaves",
        || {
            (0..N)
                .into_par_iter()
                .map(|i| {
                    let row: [_; COLS] = std::array::from_fn(|k| columns[k][i]);
                    poseidon2_hash(&row)
                })
                .collect()
        },
        || poseidon2::hash_matrix_rows(&columns),
    );
    let children = poseidon2::hash_matrix_rows(&columns);
    compare(
        "4096 parents",
        || {
            children
                .par_chunks_exact(2)
                .map(|p| poseidon2_compress(&p[0], &p[1]))
                .collect()
        },
        || {
            let mut parents = vec![ZERO_DIGEST; N / 2];
            poseidon2::compress_pairs(&children, &mut parents);
            parents
        },
    );
}
