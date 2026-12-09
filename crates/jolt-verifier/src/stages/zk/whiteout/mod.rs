mod groups;
mod replay;
mod residual;
mod verify;

pub(crate) use residual::{canonical_opening_ids, resolve_output};
pub use residual::{member, member_input};
pub use residual::{JoltResidual, Member, Opening, ResolvedExpr};

pub use groups::GroupPlans;
pub use verify::{
    pad_layout_from_preprocessing, verify_whiteout, verify_whiteout_observed, PadSchedule,
    WhiteoutContext, WhiteoutProof, WhiteoutStatement,
};
