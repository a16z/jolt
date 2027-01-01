use super::alloc::{check_layout, domain_len, EqAlloc, EqTableError, Global, TableInit};
use super::EqPolynomial;
use crate::{MleError, PointLike, PointRef};
use jolt_field::Field;
use std::ops::Mul;
use std::panic::Location;
pub fn try_eq_mle<F: Field>(left: &[F], right: &[F]) -> Result<F, MleError> {
    if left.len() != right.len() {
        return Err(MleError::EqualityArityMismatch {
            left: left.len(),
            right: right.len(),
        });
    }
    Ok(EqPolynomial::<F>::mle(left, right))
}

/// Equality weight at `index`, or zero when `index` is outside the domain.
#[inline]
pub fn eq_index<F: Field, P: PointLike<Coord = F> + ?Sized>(point: &P, index: u128) -> F {
    if point.num_vars() < u128::BITS as usize && index >> point.num_vars() != 0 {
        return F::zero();
    }
    eq_index_low_bits(point, index)
}

/// Equality weight using the low `point.len()` bits of `index` (higher bits alias).
#[inline]
pub fn eq_index_msb<F: Field>(point: &[F], index: u128) -> F {
    eq_index_low_bits(&PointRef::high_to_low(point), index)
}

#[inline]
fn eq_index_low_bits<F: Field, P: PointLike<Coord = F> + ?Sized>(point: &P, index: u128) -> F {
    let mut eq = F::one();
    for position in 0..point.num_vars() {
        let challenge = point.msb(position);
        let shift = point.num_vars() - 1 - position;
        let bit = if shift < u128::BITS as usize {
            (index >> shift) & 1
        } else {
            0
        };
        if bit == 1 {
            eq *= challenge;
        } else {
            eq *= F::one() - challenge;
        }
    }
    eq
}

pub fn boolean_bits_msb(num_vars: usize, index: usize) -> Vec<bool> {
    (0..num_vars)
        .map(|position| {
            let shift = num_vars - 1 - position;
            let bit = if shift < usize::BITS as usize {
                (index >> shift) & 1
            } else {
                0
            };
            bit == 1
        })
        .collect()
}

pub fn boolean_point_msb<F: Field>(num_vars: usize, index: usize) -> Vec<F> {
    boolean_bits_msb(num_vars, index)
        .into_iter()
        .map(|bit| F::from_u64(bit as u64))
        .collect()
}

pub fn boolean_index_msb<F: Field>(point: &[F]) -> Option<usize> {
    let mut index = 0usize;
    for value in point {
        index = index.checked_shl(1)?;
        if value.is_one() {
            index |= 1;
        } else if !value.is_zero() {
            return None;
        }
    }
    Some(index)
}

impl<F: Field> EqPolynomial<F> {
    /// Sum equality weights on `start..2^point.len()` in O(point.len()) time.
    /// Subcubes strictly above the index have remaining-coordinate mass one.
    pub fn suffix_sum<P: PointLike<Coord = F> + ?Sized>(point: &P, start: usize) -> F {
        let len = 1usize << point.num_vars();
        assert!(start <= len);
        if start == len {
            return F::zero();
        }
        let mut prefix = F::one();
        let mut greater = F::zero();
        for i in 0..point.num_vars() {
            let right = prefix * point.msb(i);
            if start & (1 << (point.num_vars() - i - 1)) == 0 {
                greater += right;
                prefix -= right;
            } else {
                prefix = right;
            }
        }
        greater + prefix
    }

    /// Sum equality weights at indices `0..len` in O(number of variables).
    #[track_caller]
    pub fn prefix_sum<P: PointLike<Coord = F> + ?Sized>(point: &P, len: usize) -> F {
        match Self::prefix_sum_in(point, len, Global) {
            Ok(v) => v,
            Err(never) => match never {},
        }
    }

    #[track_caller]
    pub fn prefix_sum_in<P: PointLike<Coord = F> + ?Sized, A: EqAlloc>(
        point: &P,
        len: usize,
        policy: A,
    ) -> Result<F, A::Error> {
        let expected = domain_len(point.num_vars(), policy)?;
        if len > expected {
            return Err(policy.reject(EqTableError::LengthMismatch { expected, got: len }));
        }
        Ok(F::one() - Self::suffix_sum(point, len))
    }
}

impl<F: Field> EqPolynomial<F> {
    /// Materializes only `evals(r, scale)[..len]` in significance order.
    /// Uses one buffer and O(number of variables + len) field operations.
    ///
    /// # Panics
    /// Panics if the domain overflows `usize` or `len` exceeds the domain.
    #[track_caller]
    pub fn evals_prefix<P>(r: &P, scale: Option<F>, len: usize) -> Vec<F>
    where
        P: PointLike + ?Sized,
        P::Coord: Send + Sync + Into<F>,
        F: Mul<P::Coord, Output = F>,
    {
        match Self::evals_prefix_in(r, scale, len, Global) {
            Ok(v) => v,
            Err(never) => match never {},
        }
    }

    #[track_caller]
    pub fn evals_prefix_in<P, A: EqAlloc>(
        r: &P,
        scale: Option<F>,
        len: usize,
        policy: A,
    ) -> Result<Vec<F>, A::Error>
    where
        P: PointLike + ?Sized,
        P::Coord: Send + Sync + Into<F>,
        F: Mul<P::Coord, Output = F>,
    {
        let at = Location::caller();
        let expected = domain_len(r.num_vars(), policy)?;
        if len > expected {
            return Err(policy.reject(EqTableError::LengthMismatch { expected, got: len }));
        }
        check_layout::<F, _>(len, policy)?;
        policy.admit::<F>(len, at)?;
        let mut values = policy.table(len, TableInit::Zero)?;
        Self::fill_prefix(r, scale, &mut values);
        Ok(values)
    }

    fn fill_prefix<P>(r: &P, scale: Option<F>, values: &mut [F])
    where
        P: PointLike + ?Sized,
        P::Coord: Send + Sync + Into<F>,
        F: Mul<P::Coord, Output = F>,
    {
        if values.is_empty() {
            return;
        }
        let suffix_vars = values.len().next_power_of_two().ilog2() as usize;
        let prefix_vars = r.num_vars() - suffix_vars;
        let mut scale = scale.unwrap_or(F::one());
        for j in 0..prefix_vars {
            let at_one = scale * r.msb(j);
            scale -= at_one;
        }
        values[0] = scale;
        let mut size = 1;
        for j in (prefix_vars..r.num_vars()).rev() {
            let coord = r.msb(j);
            for i in 0..size.min(values.len()) {
                let at_one = values[i] * coord;
                if i + size < values.len() {
                    values[i + size] = at_one;
                }
                values[i] -= at_one;
            }
            size *= 2;
        }
    }
}
