#[cfg(feature = "storage")]
pub mod budget;
#[cfg(feature = "storage")]
mod memory;
#[cfg(feature = "storage")]
pub use memory::MemorySnapshot;
pub mod dag;
#[cfg(feature = "storage")]
pub mod soa;
#[cfg(feature = "storage")]
pub mod ssd;

#[cfg(feature = "storage")]
pub use budget::{BudgetError, MemoryBudget, MemoryPressure, MemoryStats, Reservation};
pub use dag::{DagStats, HashConsDag, NodeId};
#[cfg(feature = "storage")]
pub use soa::{AlignedColumn, ColumnResidency, SoaTable};
#[cfg(feature = "storage")]
pub use ssd::{DiskHandle, MatrixWriter, SpilledMatrix, SsdError, SsdStreamStore};

#[cfg(all(test, feature = "storage"))]
mod tests {
    use super::*;
    use zkhol_field::BabyBear;

    #[test]
    fn test_hash_cons_dag_sharing() {
        let mut dag: HashConsDag<(u32, u32)> = HashConsDag::new();
        let a = dag.intern((1, 2));
        let b = dag.intern((3, 4));
        let a2 = dag.intern((1, 2));
        assert_eq!(a, a2);
        assert_ne!(a, b);
        assert_eq!(dag.len(), 2);
        assert_eq!(dag.stats().cache_hits, 1);
        assert_eq!(*dag.get(b), (3, 4));
    }

    #[test]
    fn test_aligned_column_and_ssd_streaming() {
        let budget = MemoryBudget::new(8 * 1024 * 1024, 0);
        let ssd = SsdStreamStore::new_temp(budget.clone()).unwrap();

        let mut table = SoaTable::new(
            "test_chip",
            vec!["c0".into(), "c1".into(), "c2".into()],
            256,
            budget.clone(),
        );
        for i in 0..200u32 {
            table.push_row(&[
                BabyBear::new(i),
                BabyBear::new(i * 3 + 1),
                BabyBear::new(i * i),
            ]);
        }
        table.pad_to_power_of_two(64);
        assert_eq!(table.num_rows(), 256);

        // Verify 64-byte alignment
        let col0 = table.col_slice(0).unwrap();
        assert_eq!((col0.as_ptr() as usize) % 64, 0);

        let ram_before_spill = budget.live_ram_bytes();
        assert!(ram_before_spill > 0);
        let check_ranges = |table: &SoaTable| {
            let mut buf = [BabyBear::ZERO; 3];
            table.read_col_into(&ssd, 0, 198, &mut buf).unwrap();
            assert_eq!(
                buf,
                [BabyBear::new(198), BabyBear::new(199), BabyBear::ZERO]
            );
            table.read_col_into(&ssd, 2, 256, &mut []).unwrap();
            for (col, start) in [(3, 0), (2, 254), (0, usize::MAX)] {
                assert!(matches!(
                    table.read_col_into(&ssd, col, start, &mut buf),
                    Err(SsdError::InvalidColumn)
                ));
            }
        };
        check_ranges(&table);

        // Spill to SSD Tier-2
        let freed = table.spill_to_ssd(&ssd).unwrap();
        assert!(freed > 0);
        check_ranges(&table);
        assert!(table.is_spilled());
        assert_eq!(budget.live_ram_bytes(), 0);

        // Stream in tiles directly from SSD without reloading into full RAM
        let mut seen = 0usize;
        table
            .stream_row_tiles(Some(&ssd), 37, |offset, cols| {
                assert_eq!(cols.len(), 3);
                for (j, &value) in cols[0].iter().enumerate() {
                    let row_i = offset + j;
                    if row_i < 200 {
                        assert_eq!(value, BabyBear::new(row_i as u32));
                        assert_eq!(cols[1][j], BabyBear::new(row_i as u32 * 3 + 1));
                    } else {
                        assert_eq!(value, BabyBear::ZERO);
                    }
                    seen += 1;
                }
            })
            .unwrap();
        assert_eq!(seen, 256);

        // Reload from SSD and verify exact match
        table.reload_from_ssd(&ssd).unwrap();
        assert!(!table.is_spilled());
        assert_eq!(table.get_row(42)[2], BabyBear::new(42 * 42));
    }
}
