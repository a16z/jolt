use super::*;
use crate::{gruen_mul_linear, gruen_recover_endpoint};
#[cfg(feature = "binary")]
use jolt_field::F128;

fn gruen_functions_match_products<F: Field>() {
    let mut rng = ChaCha20Rng::seed_from_u64(5101);
    for degree in 0..=5 {
        let linear = (F::random(&mut rng), F::random(&mut rng));
        assert!(!linear.0.is_zero() && !linear.1.is_zero());
        let mut q_coeffs: Vec<F> = (0..=degree).map(|_| F::random(&mut rng)).collect();
        for zero_top in [false, true] {
            if zero_top {
                q_coeffs[degree] = F::zero();
            }
            let q = UnivariatePoly::new(q_coeffs.clone());
            let product = gruen_mul_linear(linear, &q_coeffs);
            assert_eq!(product.coefficients().len(), q_coeffs.len() + 1);
            let mut points = vec![F::zero(), F::one()];
            while points.len() < product.coefficients().len() {
                let point = F::random(&mut rng);
                if !points.contains(&point) {
                    points.push(point);
                }
            }
            for x in points {
                assert_eq!(
                    product.evaluate(x),
                    ((F::one() - x) * linear.0 + x * linear.1) * q.evaluate(x)
                );
            }
            let endpoint_q = (q.evaluate(F::zero()), q.evaluate(F::one()));
            let endpoint_s = (linear.0 * endpoint_q.0, linear.1 * endpoint_q.1);
            let claim = endpoint_s.0 + endpoint_s.1;
            assert_eq!(
                gruen_recover_endpoint(endpoint_s.0, linear.1, claim, || panic!(
                    "nonzero missing factor must not evaluate the endpoint"
                )),
                Ok(endpoint_q.1)
            );
            assert_eq!(
                gruen_recover_endpoint(endpoint_s.1, linear.0, claim, || panic!(
                    "nonzero missing factor must not evaluate the endpoint"
                )),
                Ok(endpoint_q.0)
            );
        }
    }
    assert_eq!(
        gruen_mul_linear((F::one(), F::one()), &[]).coefficients(),
        &[F::zero()]
    );
    for known in [F::zero(), F::random(&mut rng)] {
        let endpoint = F::random(&mut rng);
        for claim in [known, known + F::one()] {
            let calls = Cell::new(0);
            let recovered = gruen_recover_endpoint(known, F::zero(), claim, || {
                calls.set(calls.get() + 1);
                endpoint
            });
            assert_eq!(calls.get(), 1);
            assert_eq!(
                recovered,
                if claim == known {
                    Ok(endpoint)
                } else {
                    Err(known)
                }
            );
        }
    }
}

#[test]
fn characteristic_free_gruen_functions_bn254() {
    gruen_functions_match_products::<Fr>();
}

#[test]
fn characteristic_free_gruen_functions_prime128() {
    gruen_functions_match_products::<Prime128Offset6A23801F>();
}

#[cfg(feature = "binary")]
#[test]
fn characteristic_free_gruen_functions_binary() {
    gruen_functions_match_products::<F128>();
}

fn direct_boolean_weight<F: Field>(point: &[F], index: usize) -> F {
    point
        .iter()
        .enumerate()
        .map(|(coordinate, &value)| {
            if index & (1 << (point.len() - coordinate - 1)) == 0 {
                F::one() - value
            } else {
                value
            }
        })
        .product()
}

fn direct_table_value<F: Field>(table: &[F], point: &[F]) -> F {
    table
        .iter()
        .enumerate()
        .map(|(index, &value)| direct_boolean_weight(point, index) * value)
        .sum()
}

struct GruenRoundTables<F> {
    a: Vec<F>,
    b: Vec<F>,
    w: Vec<F>,
    order: BindingOrder,
}

impl<F: Field> GruenRoundTables<F> {
    fn assignment(&self, bound: &[F], x: F, index: usize) -> Vec<F> {
        let remaining = self.w.len() - bound.len() - 1;
        let mut point = vec![F::zero(); self.w.len()];
        match self.order {
            BindingOrder::LowToHigh => {
                for (round, &challenge) in bound.iter().enumerate() {
                    point[self.w.len() - round - 1] = challenge;
                }
                point[remaining] = x;
                for (coordinate, value) in point.iter_mut().take(remaining).enumerate() {
                    *value = if index & (1 << (remaining - coordinate - 1)) == 0 {
                        F::zero()
                    } else {
                        F::one()
                    };
                }
            }
            BindingOrder::HighToLow => {
                point[..bound.len()].copy_from_slice(bound);
                point[bound.len()] = x;
                for (coordinate, value) in point.iter_mut().skip(bound.len() + 1).enumerate() {
                    *value = if index & (1 << (remaining - coordinate - 1)) == 0 {
                        F::zero()
                    } else {
                        F::one()
                    };
                }
            }
        }
        point
    }

    fn q_endpoints_and_leading(&self, bound: &[F]) -> (F, F, F) {
        let remaining_w = match self.order {
            BindingOrder::LowToHigh => &self.w[..self.w.len() - bound.len() - 1],
            BindingOrder::HighToLow => &self.w[bound.len() + 1..],
        };
        let mut q_zero = F::zero();
        let mut q_one = F::zero();
        let mut q_quadratic = F::zero();
        for index in 0..1 << remaining_w.len() {
            let weight = direct_boolean_weight(remaining_w, index);
            let zero = self.assignment(bound, F::zero(), index);
            let one = self.assignment(bound, F::one(), index);
            let a_zero = direct_table_value(&self.a, &zero);
            let a_one = direct_table_value(&self.a, &one);
            let b_zero = direct_table_value(&self.b, &zero);
            let b_one = direct_table_value(&self.b, &one);
            q_zero += weight * a_zero * b_zero;
            q_one += weight * a_one * b_one;
            q_quadratic += weight * (a_one - a_zero) * (b_one - b_zero);
        }
        (q_zero, q_one, q_quadratic)
    }

    fn round_value(&self, bound: &[F], x: F) -> F {
        (0..1 << (self.w.len() - bound.len() - 1))
            .map(|index| {
                let point = self.assignment(bound, x, index);
                let eq: F = self
                    .w
                    .iter()
                    .zip(&point)
                    .map(|(&w, &coordinate)| {
                        (F::one() - w) * (F::one() - coordinate) + w * coordinate
                    })
                    .product();
                eq * direct_table_value(&self.a, &point) * direct_table_value(&self.b, &point)
            })
            .sum()
    }
}

fn gruen_methods_match_direct_sums<F: Field>() {
    let mut rng = ChaCha20Rng::seed_from_u64(5209);
    for order in [BindingOrder::LowToHigh, BindingOrder::HighToLow] {
        let a: Vec<F> = (0..16).map(|_| F::random(&mut rng)).collect();
        let b: Vec<F> = (0..16).map(|_| F::random(&mut rng)).collect();
        let original_w: Vec<F> = (0..4).map(|_| F::random(&mut rng)).collect();
        let challenges: Vec<F> = (0..4).map(|_| F::random(&mut rng)).collect();
        let extra_points = [F::random(&mut rng), F::random(&mut rng)];
        for exceptional in [None, Some(F::zero()), Some(F::one())] {
            let mut w = original_w.clone();
            if let Some(coordinate) = exceptional {
                w[1] = coordinate;
            }
            let fixture = GruenRoundTables {
                a: a.clone(),
                b: b.clone(),
                w,
                order,
            };
            let mut claim: F = fixture
                .a
                .iter()
                .zip(&fixture.b)
                .enumerate()
                .map(|(index, (&a, &b))| direct_boolean_weight(&fixture.w, index) * a * b)
                .sum();
            let mut split = GruenSplitEqPolynomial::new(&fixture.w, order);
            for (round, &challenge) in challenges.iter().enumerate() {
                let bound = &challenges[..round];
                let (q_zero, direct_q_one, q_quadratic) = fixture.q_endpoints_and_leading(bound);
                let handle = split.round().unwrap();
                let calls = Cell::new(0);
                let q_one = handle
                    .recover_q_one(q_zero, claim, || {
                        calls.set(calls.get() + 1);
                        direct_q_one
                    })
                    .unwrap();
                assert_eq!(q_one, direct_q_one);
                assert_eq!(calls.get(), usize::from(handle.linear_evals().1.is_zero()));
                let coefficients = [q_zero, q_one - q_zero - q_quadratic, q_quadratic];
                let polynomial = handle.gruen_mul(&coefficients);
                assert_eq!(polynomial.coefficients().len(), 4);
                let cubic = handle
                    .gruen_poly_deg_3(q_zero, q_quadratic, claim, || direct_q_one)
                    .unwrap();
                for x in [F::zero(), F::one(), extra_points[0], extra_points[1]] {
                    let expected = fixture.round_value(bound, x);
                    assert_eq!(polynomial.evaluate(x), expected);
                    assert_eq!(cubic.evaluate(x), expected);
                }
                claim = polynomial.evaluate(challenge);
                split.round_mut().unwrap().bind(challenge);
            }

            let zero = GruenSplitEqPolynomial::new_with_scaling(&fixture.w, order, Some(F::zero()));
            let zero = zero.round().unwrap();
            let endpoint = F::random(&mut rng);
            for claim in [F::zero(), F::one()] {
                let calls = Cell::new(0);
                let result = zero.recover_q_one(F::one(), claim, || {
                    calls.set(calls.get() + 1);
                    endpoint
                });
                assert_eq!(calls.get(), 1);
                assert_eq!(
                    result,
                    if claim.is_zero() {
                        Ok(endpoint)
                    } else {
                        Err(F::zero())
                    }
                );
            }
            for coefficients in [&[][..], &[F::one(), endpoint, F::zero()][..]] {
                assert_eq!(
                    zero.gruen_mul(coefficients).coefficients(),
                    vec![F::zero(); coefficients.len() + 1]
                );
            }
        }
    }
}

#[test]
fn characteristic_free_gruen_methods_bn254() {
    gruen_methods_match_direct_sums::<Fr>();
}

#[test]
fn characteristic_free_gruen_methods_prime128() {
    gruen_methods_match_direct_sums::<Prime128Offset6A23801F>();
}

#[cfg(feature = "binary")]
#[test]
fn characteristic_free_gruen_methods_binary() {
    gruen_methods_match_direct_sums::<F128>();
}
