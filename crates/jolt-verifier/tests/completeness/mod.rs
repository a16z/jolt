// The legacy-generated fixture suites cannot run with field-inline enabled: legacy proofs pin
// the field-inline axis disabled, which the verifier with field-inline enabled rejects at the
// protocol-config gate. The field-inline path gets its own modular-prover-backed module
// (`field_inline`).
#[cfg(all(
    feature = "prover-fixtures",
    not(feature = "akita"),
    not(feature = "field-inline")
))]
pub mod advice;
#[cfg(all(feature = "prover-fixtures", feature = "akita", not(feature = "zk")))]
pub mod akita;
#[cfg(all(
    feature = "prover-fixtures",
    feature = "field-inline",
    not(feature = "akita")
))]
pub mod field_inline;
#[cfg(all(
    feature = "prover-fixtures",
    not(feature = "akita"),
    not(feature = "field-inline")
))]
pub mod standard;
#[cfg(all(not(feature = "akita"), not(feature = "field-inline")))]
pub mod zk;

#[cfg(all(
    feature = "prover-fixtures",
    feature = "akita",
    feature = "zk",
    not(feature = "field-inline")
))]
mod akita_zk {
    use crate::support::akita_fixtures::whiteout::Guest;

    #[test]
    fn muldiv_verifies() {
        let case = Guest::Muldiv.prove();
        crate::support::assert_zk_accepts(case.verify(&case.public_io));
    }

    #[test]
    fn committed_advice_verifies() {
        let case = Guest::CommittedAdvice.prove();
        crate::support::assert_zk_accepts(case.verify(&case.public_io));
    }
}
