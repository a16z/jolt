#![expect(
    clippy::expect_used,
    reason = "test fixtures must construct successfully"
)]

use jolt_claims::{InputClaims, MissingOpeningValue, OutputClaims, SumcheckChallenges};
use jolt_field::{Fr, Ring};

mod ids {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum RelationId {
        Producer,
        Other,
    }

    #[derive(Debug, PartialEq, Eq)]
    pub enum VirtualPolynomial {
        Value,
        Indexed(usize),
        Tagged(bool),
    }

    #[derive(Debug, PartialEq, Eq)]
    pub enum CommittedPolynomial {
        Column,
        Indexed(usize),
    }

    #[derive(Debug, PartialEq, Eq)]
    pub enum PolynomialId {
        Virtual(VirtualPolynomial),
        Committed(CommittedPolynomial),
    }

    #[derive(Debug, PartialEq, Eq)]
    pub struct OpeningId {
        pub polynomial: PolynomialId,
        pub relation: RelationId,
    }

    #[derive(PartialEq, Eq)]
    pub enum Draw {
        First,
        Second,
    }

    #[derive(PartialEq, Eq)]
    pub enum ChallengeId {
        Drawn(Draw),
        Unused,
    }

    impl From<Draw> for ChallengeId {
        fn from(draw: Draw) -> Self {
            Self::Drawn(draw)
        }
    }
}

use ids::{
    ChallengeId, CommittedPolynomial, Draw, OpeningId, PolynomialId, RelationId, VirtualPolynomial,
};

#[derive(Debug, PartialEq, OutputClaims)]
#[protocol(ids = crate::ids)]
#[relation(Producer)]
struct Produced<C> {
    #[opening(Value)]
    value: C,
    #[opening(Indexed)]
    indexed: Vec<C>,
    #[opening(committed = Column)]
    optional: Option<C>,
    #[opening(Tagged(true))]
    tagged: C,
    #[opening(committed = Indexed)]
    committed: Vec<C>,
}

#[derive(InputClaims)]
#[protocol(ids = ids)]
struct Consumed<C> {
    #[opening(Value, from = Producer)]
    value: C,
    #[opening(Indexed, from = Other)]
    indexed: Vec<C>,
    #[opening(committed = Column, from = Producer)]
    optional: Option<C>,
    #[opening(Tagged(true), from = Other)]
    tagged: C,
    #[opening(committed = Indexed, from = Other)]
    committed: Vec<C>,
}

#[derive(SumcheckChallenges)]
#[protocol(ids = crate::ids)]
struct Drawn<F> {
    #[challenge(Draw::First)]
    first: F,
    #[challenge(Draw::Second)]
    second: F,
}

fn virtual_opening(relation: RelationId, polynomial: VirtualPolynomial) -> OpeningId {
    OpeningId {
        polynomial: PolynomialId::Virtual(polynomial),
        relation,
    }
}

fn committed_opening(relation: RelationId, polynomial: CommittedPolynomial) -> OpeningId {
    OpeningId {
        polynomial: PolynomialId::Committed(polynomial),
        relation,
    }
}

#[test]
fn custom_output_ids_order_resolve_and_construct() {
    let producer = RelationId::Producer;
    let expected = [
        virtual_opening(producer, VirtualPolynomial::Value),
        virtual_opening(producer, VirtualPolynomial::Indexed(0)),
        virtual_opening(producer, VirtualPolynomial::Indexed(1)),
        committed_opening(producer, CommittedPolynomial::Column),
        virtual_opening(producer, VirtualPolynomial::Tagged(true)),
        committed_opening(producer, CommittedPolynomial::Indexed(0)),
    ];
    let [value, first, second, optional, tagged, committed] =
        [11, 13, 17, 19, 23, 29].map(Fr::from_u64);
    let fixture = expected
        .iter()
        .zip([value, first, second, optional, tagged, committed]);
    let claims = Produced::<Fr>::from_opening_values(|id| {
        fixture
            .clone()
            .find_map(|(key, value)| (key == id).then_some(value))
    })
    .expect("fixture supplies every required opening");

    assert_eq!(
        claims,
        Produced {
            value,
            indexed: vec![first, second],
            optional: Some(optional),
            tagged,
            committed: vec![committed],
        }
    );
    assert_eq!(claims.canonical_order(), expected);
    for (id, value) in fixture {
        assert_eq!(claims.resolve_output(id), Some(value));
    }
    assert_eq!(
        claims.resolve_output(&virtual_opening(producer, VirtualPolynomial::Indexed(2))),
        None
    );

    let [value_id, indexed_id, _, optional_id, tagged_id, committed_id] = &expected;
    let absent = Produced::<Fr>::from_opening_values(|id| {
        [(value_id, value), (tagged_id, tagged)]
            .into_iter()
            .find_map(|(key, value)| (key == id).then_some(value))
    })
    .expect("fixture supplies both required openings");
    assert_eq!(
        absent,
        Produced {
            value,
            indexed: Vec::new(),
            optional: None,
            tagged,
            committed: Vec::new(),
        }
    );
    for id in [indexed_id, optional_id, committed_id] {
        assert_eq!(absent.resolve_output(id), None);
    }
    assert_eq!(
        Produced::<Fr>::from_opening_values(|_| None),
        Err(MissingOpeningValue {
            id: virtual_opening(producer, VirtualPolynomial::Value),
        })
    );
}

#[test]
fn custom_input_ids_preserve_sources_and_optional_presence() {
    let producer = RelationId::Producer;
    let other = RelationId::Other;
    let column = committed_opening(producer, CommittedPolynomial::Column);
    let claims = Consumed {
        value: Fr::from_u64(41),
        indexed: vec![Fr::from_u64(43)],
        optional: Some(Fr::from_u64(47)),
        tagged: Fr::from_u64(53),
        committed: vec![Fr::from_u64(59)],
    };
    let expected = [
        virtual_opening(producer, VirtualPolynomial::Value),
        virtual_opening(other, VirtualPolynomial::Indexed(0)),
        committed_opening(producer, CommittedPolynomial::Column),
        virtual_opening(other, VirtualPolynomial::Tagged(true)),
        committed_opening(other, CommittedPolynomial::Indexed(0)),
    ];
    assert_eq!(claims.canonical_order(), expected);
    for (id, value) in expected.iter().zip([41, 43, 47, 53, 59].map(Fr::from_u64)) {
        assert_eq!(claims.resolve_input(id), Some(value));
    }
    assert_eq!(
        claims.resolve_input(&virtual_opening(producer, VirtualPolynomial::Indexed(0))),
        None
    );
    let absent = Consumed {
        optional: None,
        ..claims
    };
    assert_eq!(absent.resolve_input(&column), None);
    assert!(!absent.canonical_order().contains(&column));
}

#[test]
fn custom_challenge_ids_resolve_values_in_draw_order() {
    let [first, second] = [61, 67].map(Fr::from_u64);
    let claims = Drawn::from_transcript_values([first, second].into_iter())
        .expect("fixture supplies both challenges");
    let first_id = ChallengeId::Drawn(Draw::First);
    let second_id = ChallengeId::Drawn(Draw::Second);
    assert_eq!(claims.resolve_challenge(&first_id), Some(first));
    assert_eq!(claims.resolve_challenge(&second_id), Some(second));
    assert_eq!(claims.resolve_challenge(&ChallengeId::Unused), None);
}
