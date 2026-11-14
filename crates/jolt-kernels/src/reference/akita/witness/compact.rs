use jolt_akita::{AkitaError, CompactTraceRows};

use super::{Arc, ConstantSuffix, InstructionCycleRow};

pub(super) struct PreparedCompactRows {
    pub(super) rows: Arc<ConstantSuffix<InstructionCycleRow>>,
    pub(super) prefix: usize,
    pub(super) groups: [usize; 3],
}

impl CompactTraceRows for PreparedCompactRows {
    fn column_groups(&self) -> [usize; 3] {
        self.groups
    }

    fn fill_rows(&self, first: usize, rows: &mut [[u64; 4]]) -> Result<(), AkitaError> {
        let end = first.checked_add(rows.len()).ok_or_else(|| {
            AkitaError::InvalidInput("compact trace source range overflows".into())
        })?;
        if end > self.prefix || end > self.rows.len() {
            return Err(AkitaError::InvalidInput(
                "compact trace source range exceeds its prepared physical domain".into(),
            ));
        }
        for (index, output) in (first..end).zip(rows) {
            *output = self.rows[index].compact_selectors();
        }
        Ok(())
    }
}

/// The rows [`PreparedCompactRows`] would hold, packed from the witness on
/// demand while their collection is still running.
#[cfg(feature = "metal")]
pub(super) struct WitnessCompactRows {
    pub(super) access: jolt_witness::RandomAccessRows,
    pub(super) prefix: usize,
    pub(super) groups: [usize; 3],
}

#[cfg(feature = "metal")]
impl CompactTraceRows for WitnessCompactRows {
    fn column_groups(&self) -> [usize; 3] {
        self.groups
    }

    fn fill_rows(&self, first: usize, rows: &mut [[u64; 4]]) -> Result<(), AkitaError> {
        let end = first.checked_add(rows.len()).ok_or_else(|| {
            AkitaError::InvalidInput("compact trace source range overflows".into())
        })?;
        if end > self.prefix {
            return Err(AkitaError::InvalidInput(
                "compact trace source range exceeds the witness's physical domain".into(),
            ));
        }
        for (index, output) in (first..end).zip(rows) {
            *output = InstructionCycleRow::from_window(&self.access, index)
                .map_err(|error| AkitaError::InvalidInput(error.to_string()))?
                .compact_selectors();
        }
        Ok(())
    }
}
