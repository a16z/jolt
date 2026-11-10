//! Canonical ordinary guard evaluation shared by CPU rows and device tables.
use super::{CircuitFlags, SpartanOuterRow, RV64_FIRST_GROUP_LEN, RV64_SECOND_GROUP_LEN};

pub(super) struct GuardInputs([bool; 15]);
impl GuardInputs {
    #[inline(always)]
    pub(super) fn from_row(row: &SpartanOuterRow) -> Self {
        let flags = row.circuit_flags;
        Self([
            flags[CircuitFlags::Load],
            flags[CircuitFlags::Store],
            flags[CircuitFlags::AddOperands],
            flags[CircuitFlags::SubtractOperands],
            flags[CircuitFlags::MultiplyOperands],
            flags[CircuitFlags::Assert],
            row.should_jump.0,
            flags[CircuitFlags::VirtualInstruction],
            flags[CircuitFlags::IsLastInSequence],
            row.next_is_virtual.0,
            row.next_is_first_in_sequence.0,
            flags[CircuitFlags::Advice],
            flags[CircuitFlags::WriteLookupOutputToRD],
            flags[CircuitFlags::Jump],
            row.should_branch.0,
        ])
    }
    #[cfg(feature = "metal")]
    pub(super) fn category(&self) -> u16 {
        self.0.iter().enumerate().fold(0, |bits, (index, &value)| {
            bits | (u16::from(value) << index)
        })
    }
    #[cfg(all(feature = "metal", not(feature = "field-inline")))]
    pub(super) fn from_category(category: u16) -> Self {
        Self(std::array::from_fn(|index| category & (1 << index) != 0))
    }
    #[inline(always)]
    pub(super) fn values(&self) -> ([i64; RV64_FIRST_GROUP_LEN], [i64; RV64_SECOND_GROUP_LEN]) {
        let [load, store, add, sub, mul, assert, should_jump, virtual_flag, last, next_virtual, next_first, advice, write, jump, should_branch] =
            self.0.map(i64::from);
        (
            [
                1 - load - store,
                load,
                load,
                store,
                add + sub + mul,
                1 - add - sub - mul,
                assert,
                should_jump,
                virtual_flag - last,
                next_virtual - next_first,
            ],
            [
                load + store,
                add,
                sub,
                mul,
                1 - add - sub - mul - advice,
                write,
                jump,
                should_branch,
                1 - should_branch - jump,
            ],
        )
    }
}
