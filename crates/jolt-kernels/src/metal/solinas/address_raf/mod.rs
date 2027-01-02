use super::Fp128;

pub const ADDRESS_RAF_LANES: usize = 6;
pub const ADDRESS_RAF_BINS: usize = 256;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AddressRafSums {
    values: Vec<Fp128>,
}

impl AddressRafSums {
    pub(super) fn from_values(values: Vec<Fp128>) -> Self {
        Self { values }
    }

    pub fn shift_half(&self) -> &[Fp128] {
        self.lane(0)
    }

    pub fn left(&self) -> &[Fp128] {
        self.lane(1)
    }

    pub fn right(&self) -> &[Fp128] {
        self.lane(2)
    }

    pub fn shift_full(&self) -> &[Fp128] {
        self.lane(3)
    }

    pub fn identity(&self) -> &[Fp128] {
        self.lane(4)
    }

    pub fn upper_all_ones(&self) -> &[Fp128] {
        self.lane(5)
    }

    fn lane(&self, lane: usize) -> &[Fp128] {
        &self.values[lane * ADDRESS_RAF_BINS..(lane + 1) * ADDRESS_RAF_BINS]
    }
}
