use akita_params::PolynomialGroupLayout;
use serde::{Deserialize, Serialize};

/// Physical shape and admitted coefficient range of one dense commitment group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DenseGroupLayout {
    Bounded { num_vars: usize },
    FullWidth { num_vars: usize },
}

/// Public inputs needed to construct this setup's grouped schedules.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroupedScheduleParams {
    #[doc(hidden)]
    pub untrusted_physical_arity: Option<usize>,
    #[doc(hidden)]
    pub trusted_physical_arity: Option<usize>,
    #[serde(default)]
    #[doc(hidden)]
    pub mandatory_dense_layouts: Vec<DenseGroupLayout>,
    final_group: PolynomialGroupLayout,
}

impl GroupedScheduleParams {
    pub fn new(
        untrusted_physical_num_vars: Option<usize>,
        trusted_physical_num_vars: Option<usize>,
        mandatory_dense_layouts: Vec<DenseGroupLayout>,
        final_group: PolynomialGroupLayout,
    ) -> Self {
        Self {
            untrusted_physical_arity: untrusted_physical_num_vars,
            trusted_physical_arity: trusted_physical_num_vars,
            mandatory_dense_layouts,
            final_group,
        }
    }

    pub fn full_width_arities(&self) -> impl Iterator<Item = usize> + '_ {
        self.mandatory_dense_layouts
            .iter()
            .filter_map(|layout| match layout {
                DenseGroupLayout::FullWidth { num_vars } => Some(*num_vars),
                DenseGroupLayout::Bounded { .. } => None,
            })
    }

    pub fn final_group(&self) -> PolynomialGroupLayout {
        self.final_group
    }
}
