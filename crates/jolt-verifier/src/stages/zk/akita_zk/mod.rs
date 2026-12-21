mod groups;
mod replay;
mod residual;
mod verify;

pub(crate) use residual::{canonical_opening_ids, resolve_output};
pub use residual::{member, member_input};
pub use residual::{JoltResidual, Member, Opening, ResolvedExpr};

pub use groups::GroupPlans;
pub use verify::{
    count_pad_schedule, pad_layout_from_preprocessing, prepare_verifier, verify_akita_zk,
    verify_akita_zk_observed, AkitaZkContext, AkitaZkJoltProof, AkitaZkStatement, PadSchedule,
};
