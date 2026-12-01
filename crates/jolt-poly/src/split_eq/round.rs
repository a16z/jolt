use super::{GruenRound, GruenRoundMut};
use crate::split_eq::recovery::{
    gruen_mul_linear, gruen_recover_endpoint, mul_linear, PreparedLinearRecovery,
};
use crate::{BindingOrder, UnivariatePoly};
use jolt_field::Field;

impl<'state, F: Field> GruenRound<'state, F> {
    pub fn coordinate(&self) -> F {
        self.coordinate
    }

    /// Evaluations `(l(0), l(1))` of the scaled current equality factor.
    pub fn linear_evals(&self) -> (F, F) {
        let at_one = self.state.current_scalar * self.coordinate;
        (self.state.current_scalar - at_one, at_one)
    }

    /// Prepares one inversion for this round; `None` exactly when `l(1) = 0`.
    /// The recovery borrows the state, including when the handle is temporary.
    ///
    /// ```compile_fail,E0502
    /// use jolt_field::Field;
    /// use jolt_poly::GruenSplitEqPolynomial;
    /// fn stale<F: Field>(state: &mut GruenSplitEqPolynomial<F>, challenge: F) {
    ///     let recovery = state.round().and_then(|r| r.prepare_linear_q_recovery());
    ///     if let Some(recovery) = recovery {
    ///         if let Some(handle) = state.round_mut() { handle.bind(challenge); }
    ///         recovery.gruen_poly_deg_3(challenge, challenge, challenge);
    ///     }
    /// }
    /// ```
    pub fn prepare_linear_q_recovery(&self) -> Option<PreparedLinearRecovery<'state, F>> {
        let (at_zero, at_one) = self.linear_evals();
        PreparedLinearRecovery::new(at_zero, at_one)
    }

    /// Computes the cubic `s = l*q` from `q(0)`, `q`'s quadratic coefficient,
    /// and the hint `s(0) + s(1)`. A nonzero `l(1)` recovers `q(1)` through
    /// [`PreparedLinearRecovery::gruen_poly_deg_3`], which this method returns
    /// unchanged. Only when `l(1)` vanishes is `q_at_one` evaluated, and then
    /// the hint is checked. An error carries the actual endpoint sum.
    pub fn gruen_poly_deg_3(
        &self,
        q_constant: F,
        q_quadratic_coeff: F,
        s_0_plus_s_1: F,
        q_at_one: impl FnOnce() -> F,
    ) -> Result<UnivariatePoly<F>, F> {
        if self.state.current_scalar.is_zero() {
            return Self::zero_round(4, s_0_plus_s_1);
        }
        if let Some(recovery) = self.prepare_linear_q_recovery() {
            return Ok(recovery.gruen_poly_deg_3(q_constant, q_quadratic_coeff, s_0_plus_s_1));
        }
        let (at_zero, at_one) = self.linear_evals();
        let actual = at_zero * q_constant;
        if actual != s_0_plus_s_1 {
            return Err(actual);
        }
        let q_linear = q_at_one() - q_constant - q_quadratic_coeff;
        Ok(mul_linear(
            &[q_constant, q_linear, q_quadratic_coeff],
            at_zero,
            at_one - at_zero,
        ))
    }

    /// Toom samples are `q(1)..q(d-1), q`'s leading coefficient, with `d>=2`.
    /// The caller must supply at least two entries in `q_evals`.
    /// The missing `q(0)` is evaluated only when `l(0)` vanishes.
    ///
    /// The finite integer nodes `0, 1, ..., d-1` must be distinct in `F`.
    /// With three or more finite samples, the factorials through `(d-1)!`
    /// must be invertible, requiring field characteristic greater than `d-1`.
    /// Two finite samples use only `0, 1` and work in characteristic two;
    /// for more samples there, use [`Self::recover_q_one`] and
    /// [`Self::gruen_mul`].
    ///
    /// # Panics
    ///
    /// Panics if `q_evals` is empty and the current scalar is nonzero.
    /// [`UnivariatePoly::from_evals_toom`] panics if interpolation requires a
    /// factorial with no inverse.
    pub fn gruen_poly_from_evals(
        &self,
        q_evals: &[F],
        s_0_plus_s_1: F,
        q_at_zero: impl FnOnce() -> F,
    ) -> Result<UnivariatePoly<F>, F> {
        if self.state.current_scalar.is_zero() {
            return Self::zero_round(q_evals.len() + 2, s_0_plus_s_1);
        }
        let q_zero = self.recover_q_zero(q_evals[0], s_0_plus_s_1, q_at_zero)?;
        let mut full_q_evals = Vec::with_capacity(q_evals.len() + 1);
        full_q_evals.push(q_zero);
        full_q_evals.extend_from_slice(q_evals);
        let q_coeffs = UnivariatePoly::from_evals_toom(&full_q_evals).into_coefficients();
        Ok(self.gruen_mul(&q_coeffs))
    }

    /// Degree-two message for a linear inner factor, with lazy `q(0)` recovery.
    pub fn gruen_poly_deg_2(
        &self,
        q_one: F,
        s_0_plus_s_1: F,
        q_at_zero: impl FnOnce() -> F,
    ) -> Result<UnivariatePoly<F>, F> {
        if self.state.current_scalar.is_zero() {
            return Self::zero_round(3, s_0_plus_s_1);
        }
        let q_zero = self.recover_q_zero(q_one, s_0_plus_s_1, q_at_zero)?;
        Ok(self.gruen_mul(&[q_zero, q_one - q_zero]))
    }

    fn recover_q_zero(&self, q_one: F, hint: F, q_at_zero: impl FnOnce() -> F) -> Result<F, F> {
        let (l_zero, l_one) = self.linear_evals();
        gruen_recover_endpoint(l_one * q_one, l_zero, hint, q_at_zero)
    }

    /// Recovers `q(1)` for this round's `s = l*q` from `q(0)` and its claim.
    ///
    /// Uses [`gruen_recover_endpoint`] with this round's linear factor. Calls
    /// `q_at_one` once only when `l(1)` is zero, including a zero current scalar.
    /// An error contains the actual endpoint sum; a zero scalar therefore
    /// accepts a zero claim and returns `Err(0)` for a nonzero claim.
    /// The claimed degree of `q` is not checked.
    pub fn recover_q_one(
        &self,
        q_zero: F,
        s_0_plus_s_1: F,
        q_at_one: impl FnOnce() -> F,
    ) -> Result<F, F> {
        let (l_zero, l_one) = self.linear_evals();
        gruen_recover_endpoint(l_zero * q_zero, l_one, s_0_plus_s_1, q_at_one)
    }

    /// Multiplies the coefficient-form inner polynomial by the current linear factor.
    ///
    /// Uses [`gruen_mul_linear`], retaining `q_coeffs.len() + 1` coefficients,
    /// including trailing zeros. A zero current scalar yields that many zero
    /// coefficients, and an empty slice yields one zero coefficient. Any degree
    /// bound on `q` is not checked.
    pub fn gruen_mul(&self, q_coeffs: &[F]) -> UnivariatePoly<F> {
        gruen_mul_linear(self.linear_evals(), q_coeffs)
    }

    fn zero_round(coefficients: usize, hint: F) -> Result<UnivariatePoly<F>, F> {
        if hint.is_zero() {
            Ok(UnivariatePoly::new(vec![F::zero(); coefficients]))
        } else {
            Err(F::zero())
        }
    }
}

impl<F: Field> GruenRoundMut<'_, F> {
    pub fn round(&self) -> GruenRound<'_, F> {
        GruenRound {
            state: self.state,
            coordinate: self.coordinate,
        }
    }

    pub fn bind(self, challenge: F) {
        match self.state.binding_order {
            BindingOrder::LowToHigh => {
                let point = self.coordinate;
                let product = point * challenge;
                self.state.current_scalar *= F::one() - point - challenge + product + product;
                self.state.current_index -= 1;
                if self.state.point.len() / 2 < self.state.current_index
                    && self.state.e_in_vec.len() > 1
                {
                    let _ = self.state.e_in_vec.pop();
                } else if 0 < self.state.current_index && self.state.e_out_vec.len() > 1 {
                    let _ = self.state.e_out_vec.pop();
                }
            }
            BindingOrder::HighToLow => {
                let point = self.coordinate;
                let product = point * challenge;
                self.state.current_scalar *= F::one() - point - challenge + product + product;
                self.state.current_index += 1;
                if self.state.current_index <= self.state.point.len() / 2
                    && self.state.e_in_vec.len() > 1
                {
                    let _ = self.state.e_in_vec.pop();
                } else if self.state.current_index <= self.state.point.len()
                    && self.state.e_out_vec.len() > 1
                {
                    let _ = self.state.e_out_vec.pop();
                }
            }
        }
    }
}
