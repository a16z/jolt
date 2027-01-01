use jolt_field::JoltField;

use crate::formula_error::PointGeometryError;
use crate::twist::memory_checking::ReadWriteDimensions;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FieldRegistersTraceDimensions {
    log_t: usize,
}

impl FieldRegistersTraceDimensions {
    pub const fn new(log_t: usize) -> Self {
        Self { log_t }
    }

    pub const fn log_t(self) -> usize {
        self.log_t
    }

    /// The reversed cycle opening point of a trace-domain field-inline sumcheck, mirroring
    /// `protocols::jolt`'s `TraceDimensions::cycle_opening_point`.
    pub fn cycle_opening_point<F: JoltField>(
        self,
        challenges: &[F],
    ) -> Result<Vec<F>, PointGeometryError> {
        if challenges.len() != self.log_t {
            return Err(PointGeometryError::ChallengeLengthMismatch {
                expected: self.log_t,
                got: challenges.len(),
            });
        }

        Ok(challenges.iter().rev().copied().collect())
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FieldRegistersReadWriteDimensions(ReadWriteDimensions);

impl FieldRegistersReadWriteDimensions {
    pub const fn new(
        log_t: usize,
        log_k: usize,
        phase1_num_rounds: usize,
        phase2_num_rounds: usize,
    ) -> Self {
        Self(ReadWriteDimensions::new(
            log_t,
            log_k,
            phase1_num_rounds,
            phase2_num_rounds,
        ))
    }

    pub const fn log_t(self) -> usize {
        self.0.log_t()
    }

    pub const fn log_k(self) -> usize {
        self.0.log_k()
    }

    pub const fn phase1_num_rounds(self) -> usize {
        self.0.phase1_num_rounds()
    }

    pub const fn phase2_num_rounds(self) -> usize {
        self.0.phase2_num_rounds()
    }

    pub const fn read_write_rounds(self) -> usize {
        self.0.read_write_rounds()
    }

    pub(crate) fn read_write_round_degree(self, round: usize) -> usize {
        self.0.read_write_round_degree(round)
    }

    pub fn read_write_opening_point<F: JoltField>(
        self,
        challenges: &[F],
    ) -> Result<FieldRegistersReadWriteOpeningPoint<F>, PointGeometryError> {
        let point = self.0.read_write_opening_point(challenges)?;
        Ok(FieldRegistersReadWriteOpeningPoint {
            r_address: point.r_address,
            r_cycle: point.r_cycle,
            opening_point: point.opening_point,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldRegistersReadWriteOpeningPoint<F: JoltField> {
    pub r_address: Vec<F>,
    pub r_cycle: Vec<F>,
    pub opening_point: Vec<F>,
}
