use super::*;
use crate::optimized::ram_read_write::metal::tests::check_stage2;
use crate::optimized::ram_trace::RamCycleRecords;
use crate::optimized::registers_read_write::test_support::assert_kernel_parity_with_session;
use crate::optimized::testing::{with_ram_fixture_field, FixtureShape, RamOp};
use crate::reference::views::address_fold;
use jolt_claims::protocols::jolt::geometry::dimensions::TraceDimensions;
use jolt_claims::protocols::jolt::geometry::ram::{
    ram_inc_val_check, ram_ra_val_check, RamValCheckInit,
};
use jolt_claims::protocols::jolt::relations::ram::{RamValCheckChallenges, RamValCheckInputClaims};
use jolt_field::{One, Ring};
use jolt_poly::LtPolynomial;

/// Runs the value check `slot` prepares from `session` against the reference
/// kernel, with the claim summed from the witness's own tables.
fn assert_value_parity(
    session: &mut ProofSession,
    slot: &MetalRamVal,
    witness: &dyn JoltWitnessPlane<F>,
    shape: FixtureShape,
) {
    let sequence = |len: usize, seed: u64| {
        (0..len)
            .map(|i| F::from_u64(seed + i as u64 * 2))
            .collect::<Vec<_>>()
    };
    let expected: Vec<F> = witness
        .oracle_table(ram_inc_val_check().polynomial_id())
        .unwrap();
    let r_address = sequence(shape.log_k(), 7);
    let r_cycle = sequence(shape.log_t, 23);
    let gamma = F::from_u64(47);
    let relation = RamValCheck::<F>::new(
        TraceDimensions::new(shape.log_t),
        shape.log_k(),
        RamValCheckInit::full(F::zero()),
    );
    let claims = RamValCheckInputClaims {
        ram_val: F::zero(),
        ram_val_final: F::zero(),
        untrusted_advice: None,
        trusted_advice: None,
        program_image: None,
    };
    let points = RamValCheckInputClaims {
        ram_val: [r_address.clone(), r_cycle.clone()].concat(),
        ram_val_final: r_address.clone(),
        untrusted_advice: None,
        trusted_advice: None,
        program_image: None,
    };
    let challenges = RamValCheckChallenges { gamma };
    let ra = address_fold::<F>(witness, ram_ra_val_check(), shape.log_t, &r_address).unwrap();
    let lt = LtPolynomial::evaluations(&r_cycle);
    let claim = expected
        .iter()
        .zip(&ra)
        .zip(&lt)
        .map(|((&inc, &ra), &lt)| inc * ra * (lt + gamma))
        .sum();
    assert_kernel_parity_with_session(
        session,
        slot,
        witness,
        &relation,
        &claims,
        &points,
        &challenges,
        claim,
        &sequence(shape.log_t, 101),
    );
}

#[test]
fn listed_accesses_match_reference() {
    let mut slot = MetalRamVal::new().unwrap();
    slot.min_prefix = 1;
    let shape = FixtureShape {
        log_t: 16,
        ram_k: 8,
    };
    let mut ops = vec![RamOp::None; (1 << 15) + 256];
    // Both sides of a pair, one side each, an access beside an increment
    // that no address maps, and the last cycle.
    for (cycle, op) in [
        (0, RamOp::Write { word: 2, post: 9 }),
        (1, RamOp::Read { word: 2 }),
        (6, RamOp::Write { word: 3, post: 17 }),
        (9, RamOp::Read { word: 3 }),
        (
            64,
            RamOp::UnmappedWrite {
                pre: u64::MAX,
                post: 3,
            },
        ),
        (65, RamOp::Read { word: 5 }),
        (
            1000,
            RamOp::Write {
                word: 2,
                post: u64::MAX,
            },
        ),
        (1003, RamOp::Write { word: 5, post: 1 }),
        (20_001, RamOp::Write { word: 6, post: 4 }),
        (20_002, RamOp::Write { word: 6, post: 5 }),
        ((1 << 15) + 255, RamOp::Write { word: 3, post: 2 }),
    ] {
        ops[cycle] = op;
    }
    with_ram_fixture_field::<F, _>(shape, vec![9, 12, 21, 0, 37, 53], ops, |witness| {
        let mut session = ProofSession::default();
        RamCycleRecords::prepare(&mut session, witness, 1 << shape.log_t).unwrap();
        let records = session.state::<Arc<RamCycleRecords>>().unwrap();
        let carry = SparseSource::from_records(records, 512 << 20).unwrap();
        // Few enough accesses and records for the listed kernel.
        assert!(carry.addresses.accessed().is_some());
        assert_eq!(carry.records, 8);
        session.park(carry);
        assert_value_parity(&mut session, &slot, witness, shape);
        assert!(session.state::<SparseSource>().is_none());
    });
}

#[test]
fn captured_ram_sparse_rounds_match_reference_through_handoff() {
    let mut slot = MetalRamVal::new().unwrap();
    slot.min_prefix = 1;
    let shape = FixtureShape {
        log_t: 16,
        ram_k: 8,
    };
    let mut ops = vec![RamOp::None; (1 << 15) + 256];
    for (index, op) in ops.iter_mut().enumerate() {
        *op = match index % 8 {
            0 => RamOp::Write {
                word: 2,
                post: u64::MAX,
            },
            1 => RamOp::Read { word: 3 },
            2 => RamOp::Write { word: 2, post: 1 },
            3 | 4 => RamOp::Read { word: 2 },
            5 => RamOp::Write { word: 3, post: 17 },
            _ => RamOp::None,
        };
    }
    ops[7] = RamOp::UnmappedWrite {
        pre: u64::MAX,
        post: 3,
    };
    ops[8] = RamOp::UnmappedWrite {
        pre: 1,
        post: u64::MAX,
    };
    for op in &mut ops[100..200] {
        *op = RamOp::Read { word: 5 };
    }
    ops[301] = RamOp::Read { word: 6 };
    with_ram_fixture_field::<F, _>(shape, vec![9, 12, 21, 0, 37, 53], ops, |witness| {
        let mut session = ProofSession::default();
        RamCycleRecords::prepare(&mut session, witness, 1 << shape.log_t).unwrap();
        check_stage2(&mut session, witness, shape);
        let resident_carry = session.take::<SparseSource>().unwrap();
        // The stage2 consumers retire their raw-record owner. Keep the original
        // capture comparison in a fresh session while testing the actual carry below.
        let mut session = ProofSession::default();
        RamCycleRecords::prepare(&mut session, witness, 1 << shape.log_t).unwrap();
        let columns = RamAccessColumns::collect_full(&mut session, witness, shape.log_t).unwrap();
        let rows = witness.random_access().unwrap();
        let (inc, carry) =
            SparseSource::capture(&columns, rows.clone(), 1 << shape.log_t, 512 << 20);
        let original = carry.unwrap();
        let records = session.state::<Arc<RamCycleRecords>>().unwrap();
        let carry = SparseSource::from_records(records, 512 << 20).unwrap();
        assert_eq!(carry.prefix, original.prefix);
        assert_eq!(carry.records, original.records);
        assert!(Arc::ptr_eq(&carry.addresses, &original.addresses));
        assert_eq!(
            carry.materialize(&[F::one()]),
            original.materialize(&[F::one()])
        );
        assert_eq!(carry.prefix % 2, 1);
        let (fallback, declined) =
            SparseSource::capture(&columns, rows, 1 << shape.log_t, 128 << 10);
        assert!(declined.is_none());
        let expected = witness
            .oracle_table(ram_inc_val_check().polynomial_id())
            .unwrap();
        assert_eq!(inc, expected[..inc.len()]);
        assert_eq!(fallback, expected[..fallback.len()]);
        assert_eq!(resident_carry.records, carry.records);
        assert_eq!(
            resident_carry.materialize(&[F::one()]),
            carry.materialize(&[F::one()])
        );
        session.park(resident_carry);
        drop(columns);
        assert_value_parity(&mut session, &slot, witness, shape);
        assert!(session.state::<SparseSource>().is_none());
    });
}
