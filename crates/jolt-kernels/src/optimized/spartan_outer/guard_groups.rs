use jolt_field::{Accumulator, JoltField};

#[cfg(any(test, feature = "field-inline"))]
use super::{extend, EXTENDED_NODE_COUNT};
use super::{fold_guards, DOMAIN, SECOND_GROUP_LEN};
use crate::optimized::support::RepeatCache;

#[cfg(any(test, feature = "field-inline"))]
const MAX_GROUPS: usize = 32;
#[cfg(any(test, feature = "field-inline"))]
const MAP_BITS: usize = 7;

#[cfg(any(test, feature = "field-inline"))]
struct GuardGroup<F: JoltField, const M: usize, const LIMBS: usize> {
    key: u64,
    guards: [i64; M],
    sums: [[F::SignedProductAccumulator; M]; LIMBS],
}

#[cfg(any(test, feature = "field-inline"))]
/// Rows with the same A interpolant share a linear B accumulation. The cap
/// bounds scratch space and lets unusual guard distributions use the ordinary
/// per-row calculation instead of growing a table with the trace.
pub(super) struct GuardGroups<F: JoltField, const M: usize, const LIMBS: usize> {
    slots: [Option<usize>; 1 << MAP_BITS],
    groups: Vec<GuardGroup<F, M, LIMBS>>,
}

#[cfg(any(test, feature = "field-inline"))]
impl<F: JoltField, const M: usize, const LIMBS: usize> GuardGroups<F, M, LIMBS> {
    pub(super) fn new() -> Self {
        Self {
            slots: [None; 1 << MAP_BITS],
            groups: Vec::with_capacity(MAX_GROUPS),
        }
    }

    #[inline]
    pub(super) fn try_add(
        &mut self,
        guards: &[i64; M],
        values: [&[i128; M]; LIMBS],
        weight: F,
    ) -> bool {
        let Some(key) = guard_key(guards) else {
            return false;
        };
        let mut slot = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - MAP_BITS)) as usize;
        let group_index = loop {
            if let Some(index) = self.slots[slot] {
                if self.groups[index].key == key {
                    break index;
                }
                slot = (slot + 1) & ((1 << MAP_BITS) - 1);
            } else {
                if self.groups.len() == MAX_GROUPS {
                    return false;
                }
                let index = self.groups.len();
                self.groups.push(GuardGroup {
                    key,
                    guards: *guards,
                    sums: [[F::SignedProductAccumulator::default(); M]; LIMBS],
                });
                self.slots[slot] = Some(index);
                break index;
            }
        };
        for (sums, values) in self.groups[group_index].sums.iter_mut().zip(values) {
            for (sum, &value) in sums.iter_mut().zip(values) {
                if value != 0 {
                    sum.fmadd_i128(weight, value);
                }
            }
        }
        true
    }

    pub(super) fn finish(self, radix: F) -> [F; EXTENDED_NODE_COUNT] {
        let mut result = [F::SignedProductAccumulator::default(); EXTENDED_NODE_COUNT];
        for group in self.groups {
            let mut values = [F::zero(); M];
            for (limb, sums) in group.sums.into_iter().rev().enumerate() {
                for (value, sum) in values.iter_mut().zip(sums) {
                    if limb == 0 {
                        *value = sum.reduce();
                    } else {
                        *value = radix * *value + sum.reduce();
                    }
                }
            }
            let a = extend(&group.guards);
            let b = extend(&values);
            for ((sum, guard), value) in result.iter_mut().zip(a).zip(b) {
                sum.fmadd_i64(value, guard);
            }
        }
        result.map(Accumulator::reduce)
    }
}

#[inline]
pub(super) fn guard_key<const M: usize>(guards: &[i64; M]) -> Option<u64> {
    if M > 21 {
        return None;
    }
    let mut key = 0u64;
    let mut valid = true;
    for (index, &guard) in guards.iter().enumerate() {
        let digit = guard.wrapping_add(3) as u64;
        valid &= digit <= 6;
        key |= (digit & 7) << (3 * index);
    }
    valid.then_some(key)
}

pub(super) struct GuardEndpointGroup<F: JoltField> {
    key: [u64; 2],
    values: [F; 2],
    sums: [F::Accumulator; 2],
}

impl<F: JoltField> GuardEndpointGroup<F> {
    fn flush(self, endpoints: &mut [F::Accumulator; 2]) {
        endpoints[0].fmadd(self.values[0], self.sums[0].reduce());
        endpoints[1].fmadd(self.values[1] - self.values[0], self.sums[1].reduce());
    }
}

/// Distinct guard-pair keys per [`GuardEndpoints`] cache; `RepeatCache` keeps
/// four slots per entry, so 128 slots.
pub(super) const GUARD_ENDPOINT_ENTRIES: usize = 32;

/// Equal A interpolants factor out of the weighted B sums. Collisions flush
/// their group before replacement, keeping the per-equality-block scratch bounded.
/// `groups` must be empty on entry; [`Self::finish`] drains it for the next block.
pub(super) struct GuardEndpoints<'a, F: JoltField> {
    weights: &'a [F],
    groups: &'a mut RepeatCache<GuardEndpointGroup<F>>,
    endpoints: [F::Accumulator; 2],
}

impl<'a, F: JoltField> GuardEndpoints<'a, F> {
    pub(super) fn new(
        weights: &'a [F],
        groups: &'a mut RepeatCache<GuardEndpointGroup<F>>,
    ) -> Self {
        Self {
            weights,
            groups,
            endpoints: [F::Accumulator::default(); 2],
        }
    }

    #[cfg(any(test, feature = "field-inline"))]
    #[inline]
    pub(super) fn add(
        &mut self,
        first: &[i64; DOMAIN],
        second: &[i64; SECOND_GROUP_LEN],
        b: [F; 2],
        weight: F,
    ) -> [F; 2] {
        let weights = self.weights;
        let key = guard_key(first)
            .zip(guard_key(second))
            .map(|(first, second)| [first, second]);
        let evaluate = || [fold_guards(weights, first), fold_guards(weights, second)];
        self.add_keyed(key, evaluate, b, weight)
    }

    /// Equal `source` values must produce equal guards: a cache hit skips evaluating `guards`.
    #[cfg(not(feature = "field-inline"))]
    #[inline]
    pub(super) fn add_from(
        &mut self,
        source: u64,
        guards: impl FnOnce() -> ([i64; DOMAIN], [i64; SECOND_GROUP_LEN]),
        b: [F; 2],
        weight: F,
    ) -> [F; 2] {
        let weights = self.weights;
        let evaluate = || {
            let (first, second) = guards();
            [fold_guards(weights, &first), fold_guards(weights, &second)]
        };
        self.add_keyed(Some([source, 0]), evaluate, b, weight)
    }

    #[inline]
    fn add_keyed(
        &mut self,
        key: Option<[u64; 2]>,
        evaluate: impl FnOnce() -> [F; 2],
        b: [F; 2],
        weight: F,
    ) -> [F; 2] {
        let Some(key) = key else {
            let values = evaluate();
            self.add_direct(values, b, weight);
            return values;
        };
        // One multiply instead of `repeat_hash`'s three: `RepeatCache` masks
        // the low bits, and the byte swap moves the product's mixed high bits there.
        let hash = (key[0] ^ key[1].rotate_left(27))
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .swap_bytes();
        let cached = self.groups.entry(hash);
        if let Some(group) = cached.take_if(|group| group.key != key) {
            group.flush(&mut self.endpoints);
        }
        let group = cached.get_or_insert_with(|| GuardEndpointGroup {
            key,
            values: evaluate(),
            sums: [F::Accumulator::default(); 2],
        });
        group.sums[0].fmadd(weight, b[0]);
        group.sums[1].fmadd(weight, b[1] - b[0]);
        group.values
    }

    #[inline]
    fn add_direct(&mut self, a: [F; 2], b: [F; 2], weight: F) {
        self.endpoints[0].fmadd(weight * a[0], b[0]);
        self.endpoints[1].fmadd(weight * (a[1] - a[0]), b[1] - b[0]);
    }

    pub(super) fn finish(self) -> [F; 2] {
        let Self {
            groups,
            mut endpoints,
            ..
        } = self;
        for group in groups.drain() {
            group.flush(&mut endpoints);
        }
        endpoints.map(Accumulator::reduce)
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use super::*;
    use crate::optimized::spartan_outer::{
        DOMAIN, DOMAIN_START, EXTENDED_POSITIONS, EXTENDED_START,
    };
    use jolt_field::Fr;
    #[cfg(feature = "akita")]
    use jolt_field::{Fp128, Prime128Offset6A23801F};
    use jolt_poly::lagrange::centered_lagrange_evals;

    fn check<F: JoltField, const M: usize, const LIMBS: usize>() {
        let mut groups = GuardGroups::<F, M, LIMBS>::new();
        let scales: [F; LIMBS] = std::array::from_fn(|limb| F::from_u128(1u128 << (64 * limb)));
        let mut expected = [F::zero(); EXTENDED_NODE_COUNT];
        let bases: Vec<_> = EXTENDED_POSITIONS
            .into_iter()
            .map(|position| {
                let point = F::from_i128(i128::from(EXTENDED_START) + position as i128);
                centered_lagrange_evals::<F>(DOMAIN, point).unwrap()
            })
            .collect();
        let mut accepted = 0;
        let mut rejected = 0;
        for row in 0..MAX_GROUPS * 12 {
            let mut code = row % (MAX_GROUPS * 2);
            let guards = std::array::from_fn(|_| {
                let digit = (code % 7) as i64 - 3;
                code /= 7;
                digit
            });
            let values: [[i128; M]; LIMBS] = std::array::from_fn(|limb| {
                std::array::from_fn(|coordinate| match (row + coordinate + limb) % 5 {
                    0 => 0,
                    1 => -1,
                    2 => (1i128 << 65) - row as i128,
                    3 => -(1i128 << 65) + coordinate as i128,
                    _ => row as i128 * 1_000_003 - coordinate as i128 * 901,
                })
            });
            let weight = F::from_u128((1u128 << 120) + row as u128 * 101);
            if !groups.try_add(&guards, std::array::from_fn(|limb| &values[limb]), weight) {
                rejected += 1;
                continue;
            }
            accepted += 1;
            for (expected, basis) in expected.iter_mut().zip(&bases) {
                let a: F = guards
                    .iter()
                    .zip(basis)
                    .map(|(&value, &basis)| F::from_i128(i128::from(value)) * basis)
                    .sum();
                let b: F = values
                    .iter()
                    .zip(scales)
                    .map(|(values, scale)| {
                        scale
                            * values
                                .iter()
                                .zip(basis)
                                .map(|(&value, &basis)| F::from_i128(value) * basis)
                                .sum::<F>()
                    })
                    .sum();
                *expected += weight * a * b;
            }
        }
        assert!(accepted > 0 && rejected > 0);
        assert_eq!(groups.groups.len(), MAX_GROUPS);
        let mut invalid = [0; M];
        invalid[0] = 4;
        assert!(!groups.try_add(&invalid, [&[0; M]; LIMBS], F::one()));
        assert_eq!(
            groups.finish(F::from_u128(1u128 << 64)),
            expected,
            "base starts at {DOMAIN_START}"
        );
    }

    #[test]
    fn grouped_rows_match_lagrange_products_with_bounded_fallback() {
        check::<Fr, DOMAIN, 1>();
        check::<Fr, { DOMAIN - 1 }, 2>();
        #[cfg(feature = "akita")]
        {
            check::<Fp128<{ u128::MAX - 274 }>, DOMAIN, 1>();
            check::<Fp128<{ u128::MAX - 274 }>, { DOMAIN - 1 }, 2>();
        }
    }

    fn check_folds<F: JoltField>() {
        let weights: Vec<F> = (0..DOMAIN)
            .map(|i| F::from_u64(17 + 13 * i as u64))
            .collect();
        let mut groups = RepeatCache::new(GUARD_ENDPOINT_ENTRIES);
        assert_eq!(
            GuardEndpoints::new(&weights, &mut groups).finish(),
            [F::zero(); 2]
        );
        let mut cache = GuardEndpoints::new(&weights, &mut groups);
        let mut endpoints = [F::zero(); 2];
        // More distinct guard vectors than slots exercise replacement; repeated
        // vectors and out-of-range guards must obey the same linear formula.
        for row in 0..512 {
            let mut code = row;
            let mut first = std::array::from_fn(|_| {
                let value = (code % 7) as i64 - 3;
                code /= 7;
                value
            });
            let second = std::array::from_fn(|i| ((row + 3 * i) % 7) as i64 - 3);
            if row % 17 == 0 {
                first[0] = 4;
            }
            let evaluate = |guards: &[i64]| {
                weights
                    .iter()
                    .zip(guards)
                    .map(|(&weight, &guard)| weight * F::from_i64(guard))
                    .sum::<F>()
            };
            let expected = [evaluate(&first), evaluate(&second)];
            for repeat in 0..2 {
                let weight = F::from_u128((1u128 << 120) + row as u128 * 101 + repeat);
                let b = [
                    F::from_u128((1u128 << 110) + row as u128 * 17),
                    -F::from_u128((1u128 << 115) + row as u128 * 31 + repeat),
                ];
                assert_eq!(cache.add(&first, &second, b, weight), expected);
                endpoints[0] += weight * expected[0] * b[0];
                endpoints[1] += weight * (expected[1] - expected[0]) * (b[1] - b[0]);
            }
        }
        let a = [F::from_u64(29), -F::from_u64(37)];
        let b = [F::from_u128(1u128 << 125), F::from_u128(1u128 << 123)];
        let weight = -F::from_u64(41);
        cache.add_direct(a, b, weight);
        endpoints[0] += weight * a[0] * b[0];
        endpoints[1] += weight * (a[1] - a[0]) * (b[1] - b[0]);
        assert_eq!(cache.finish(), endpoints);
    }

    #[test]
    fn grouped_endpoints_match_weighted_linear_products() {
        check_folds::<Fr>();
        #[cfg(feature = "akita")]
        {
            check_folds::<Fp128<{ u128::MAX - 274 }>>();
            check_folds::<Prime128Offset6A23801F>();
        }
    }
}
