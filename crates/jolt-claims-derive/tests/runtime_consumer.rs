#![expect(clippy::unwrap_used, reason = "tests fail loudly")]

use core::iter;

use ids::{OpeningId, PolynomialId, RelationId, VirtualPolynomial, GAMMA};
use jolt_claims_derive::{InputClaims, OutputClaims, SumcheckChallenges};
use runtime::{ChallengeDrawError, InputClaims as _, OutputClaims as _, SumcheckChallenges as _};

mod runtime {
    pub trait JoltField: Copy {}
    impl JoltField for u64 {}

    #[derive(Debug)]
    pub struct MissingOpeningValue<O> {
        pub id: O,
    }

    #[derive(Debug, PartialEq)]
    pub enum ChallengeDrawError {
        StreamExhausted { required: usize, populated: usize },
    }

    pub trait OutputClaims<F, O>: Sized {
        fn canonical_order(&self) -> Vec<O>;
        fn opening_values(&self) -> Vec<F>;
        fn resolve_output(&self, id: &O) -> Option<F>;
        fn from_opening_values(
            resolve: impl FnMut(&O) -> Option<F>,
        ) -> Result<Self, MissingOpeningValue<O>>;
    }

    pub trait InputClaims<F, O> {
        fn canonical_order(&self) -> Vec<O>;
        fn resolve_input(&self, id: &O) -> Option<F>;
    }

    pub trait SumcheckChallenges<F, C>: Sized {
        fn from_transcript_values<I: Iterator<Item = F>>(
            values: I,
        ) -> Result<Self, ChallengeDrawError>;
        fn resolve_challenge(&self, id: &C) -> Option<F>;
    }
}

mod ids {
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum RelationId {
        Producer,
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum VirtualPolynomial {
        Limb(usize),
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum PolynomialId {
        Virtual(VirtualPolynomial),
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct OpeningId {
        pub polynomial: PolynomialId,
        pub relation: RelationId,
    }

    pub type ChallengeId = u16;
    pub const GAMMA: u8 = 3;
}

#[derive(OutputClaims)]
#[claims(crate = "crate::runtime")]
#[protocol(ids = crate::ids)]
#[relation(Producer)]
struct Produced<C> {
    #[opening(Limb(0))]
    low: C,
}

#[derive(InputClaims)]
#[claims(crate = "crate::runtime")]
#[protocol(ids = crate::ids)]
struct Consumed<C> {
    #[opening(Limb, from = Producer)]
    limbs: Vec<C>,
}

#[derive(SumcheckChallenges)]
#[claims(crate = "crate::runtime")]
#[protocol(ids = crate::ids)]
struct Drawn<F> {
    #[challenge(GAMMA)]
    gamma: F,
}

#[test]
fn derives_use_the_selected_claim_contracts() {
    let limb = |index| OpeningId {
        polynomial: PolynomialId::Virtual(VirtualPolynomial::Limb(index)),
        relation: RelationId::Producer,
    };
    let produced =
        Produced::<u64>::from_opening_values(|id| (*id == limb(0)).then_some(5)).unwrap();
    assert_eq!(produced.opening_values(), [5]);
    assert_eq!(produced.canonical_order(), [limb(0)]);
    assert_eq!(produced.resolve_output(&limb(0)), Some(5));
    let missing = Produced::<u64>::from_opening_values(|_| None).err();
    assert_eq!(missing.map(|missing| missing.id), Some(limb(0)));

    let consumed = Consumed { limbs: vec![7_u64] };
    assert_eq!(consumed.canonical_order(), [limb(0)]);
    assert_eq!(consumed.resolve_input(&limb(0)), Some(7));
    assert_eq!(consumed.resolve_input(&limb(1)), None);

    let drawn = Drawn::<u64>::from_transcript_values([9].into_iter()).unwrap();
    assert_eq!(drawn.resolve_challenge(&3), Some(9));
    assert_eq!(
        Drawn::<u64>::from_transcript_values(iter::empty()).err(),
        Some(ChallengeDrawError::StreamExhausted {
            required: 1,
            populated: 0
        })
    );
}
