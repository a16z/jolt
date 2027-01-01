use jolt_field::{Accumulator, JoltField, WithAccumulator};
use jolt_r1cs::constraint::SparseRow;

use super::b_folds::InputSums;
use super::guard_groups::guard_key;
use super::{extend, SpartanOuterRow, DOMAIN, EXTENDED_NODE_COUNT, SECOND_GROUP_LEN};

const MAX_GROUPS: usize = 64;
const MAP_BITS: usize = 8;

pub(super) struct InputForm<F> {
    constant: F,
    terms: Vec<(usize, F)>,
}

impl<F: JoltField> InputForm<F> {
    fn evaluate(&self, weight: F, sums: &[(usize, F)]) -> F {
        let mut value = self.constant * weight;
        for &(column, coefficient) in &self.terms {
            if let Some(&(_, sum)) = sums.iter().find(|(listed, _)| *listed == column) {
                value += coefficient * sum;
            }
        }
        value
    }
}

/// Returns B rows as linear forms over [`InputSums`] columns (col 0 = constant),
/// or `None` if any nonzero entry reads an unsupported column.
pub(super) fn input_forms<F: JoltField, const M: usize>(
    b: &[SparseRow<F>],
    rows: &[usize],
) -> Option<[InputForm<F>; M]> {
    let mut forms = Vec::with_capacity(M);
    for index in 0..M {
        let mut form = InputForm {
            constant: F::zero(),
            terms: Vec::new(),
        };
        if let Some(&row) = rows.get(index) {
            for &(column, coefficient) in b.get(row)? {
                if column == 0 {
                    form.constant += coefficient;
                } else if InputSums::<F>::reads(column) {
                    form.terms.push((column, coefficient));
                } else if coefficient != F::zero() {
                    return None;
                }
            }
        }
        forms.push(form);
    }
    forms.try_into().ok()
}

struct InputGroup<F: JoltField> {
    key: [u64; 2],
    first: [i64; DOMAIN],
    second: [i64; SECOND_GROUP_LEN],
    sums: InputSums<F>,
}

/// Group rows by A interpolant so each group evaluates its B sums once. At `MAX_GROUPS`,
/// rows with existing keys still accumulate; rows needing a new key fall back to per-row evaluation.
pub(super) struct InputGroups<'a, F: JoltField> {
    first_forms: &'a [InputForm<F>; DOMAIN],
    second_forms: &'a [InputForm<F>; SECOND_GROUP_LEN],
    slots: [Option<usize>; 1 << MAP_BITS],
    recent: [Option<(u64, usize)>; 1 << MAP_BITS],
    groups: Vec<InputGroup<F>>,
}

impl<'a, F: JoltField> InputGroups<'a, F> {
    pub(super) fn new(
        first_forms: &'a [InputForm<F>; DOMAIN],
        second_forms: &'a [InputForm<F>; SECOND_GROUP_LEN],
    ) -> Self {
        Self {
            first_forms,
            second_forms,
            slots: [None; 1 << MAP_BITS],
            recent: [None; 1 << MAP_BITS],
            groups: Vec::with_capacity(MAX_GROUPS),
        }
    }

    /// Adds `row` under its cycle weight `weight`, which omits the stream
    /// factor ([`Self::finish`] applies it).
    #[inline]
    pub(super) fn try_add(&mut self, row: &SpartanOuterRow, weight: F) -> bool {
        let source = row.guard_source();
        let recent = (source.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - MAP_BITS)) as usize;
        let group_index = match self.recent[recent] {
            Some((seen, index)) if seen == source => index,
            _ => {
                let Some(index) = self.group(row) else {
                    return false;
                };
                self.recent[recent] = Some((source, index));
                index
            }
        };
        self.groups[group_index].sums.add(row, weight);
        true
    }

    #[cold]
    #[inline(never)]
    fn group(&mut self, row: &SpartanOuterRow) -> Option<usize> {
        let (first, second) = row.guard_values();
        let key = [guard_key(&first)?, guard_key(&second)?];
        let mixed = key[0] ^ key[1].rotate_left(29);
        let mut slot = (mixed.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - MAP_BITS)) as usize;
        loop {
            let Some(index) = self.slots[slot] else {
                if self.groups.len() == MAX_GROUPS {
                    return None;
                }
                let index = self.groups.len();
                self.groups.push(InputGroup {
                    key,
                    first,
                    second,
                    sums: InputSums::default(),
                });
                self.slots[slot] = Some(index);
                return Some(index);
            };
            if self.groups[index].key == key {
                return Some(index);
            }
            slot = (slot + 1) & ((1 << MAP_BITS) - 1);
        }
    }

    /// The groups' extended products with the stream factors applied: the
    /// first stream weighs `1 - stream`, the second `stream`.
    pub(super) fn finish(self, stream: F) -> [F; EXTENDED_NODE_COUNT] {
        let mut result = [(
            <F as WithAccumulator>::SignedProductAccumulator::default(),
            <F as WithAccumulator>::SignedProductAccumulator::default(),
        ); EXTENDED_NODE_COUNT];
        for group in self.groups {
            let (weight, sums) = group.sums.finish();
            let first = extend(
                &self
                    .first_forms
                    .each_ref()
                    .map(|form| form.evaluate(weight, &sums)),
            );
            let second = extend(
                &self
                    .second_forms
                    .each_ref()
                    .map(|form| form.evaluate(weight, &sums)),
            );
            let first_guards = extend(&group.first);
            let second_guards = extend(&group.second);
            for (index, (first_sum, second_sum)) in result.iter_mut().enumerate() {
                first_sum.fmadd_i64(first[index], first_guards[index]);
                second_sum.fmadd_i64(second[index], second_guards[index]);
            }
        }
        result.map(|(first, second)| {
            let first = first.reduce();
            first + stream * (second.reduce() - first)
        })
    }
}
