use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_params::OpeningScheduleSelection;
use akita_pcs::{AkitaCommitmentScheme, AkitaError, AkitaVerifier, TrustedTerminalCache};
use akita_types::AkitaVerifierSetup;

use crate::configs::{AkitaChunkProfile, JoltOneHotK16};
use crate::family_contract::OneHotFamilyContract;
pub use crate::family_contract::{AKITA_ONE_HOT_K16, AKITA_ONE_HOT_K256};

macro_rules! one_hot_families {
    ($callback:ident { $($args:tt)* }) => {
        $callback! {
            $($args)*;
            (K16, $crate::one_hot_family::AKITA_ONE_HOT_K16, $crate::configs::JoltOneHotK16),
            (K256, $crate::one_hot_family::AKITA_ONE_HOT_K256, $crate::configs::JoltOneHotK256),
            (K256SmallRing, $crate::one_hot_family::AKITA_ONE_HOT_K256, $crate::configs::JoltOneHotK256SmallRing),
        }
    };
}
pub(crate) use one_hot_families;

macro_rules! define_family_types {
    (; $(($variant:ident, $k:path, $cfg:ty)),+ $(,)?) => {
        /// Trusted one-hot schedule policy, independent of witness chunking.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
        pub enum AkitaOneHotFamily {
            $($variant),+
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) struct OneHotFamily {
            pub(crate) kind: AkitaOneHotFamily,
            profile: AkitaChunkProfile,
        }

        pub(crate) enum AkitaOneHotBackendScheme {
            $($variant(AkitaCommitmentScheme<$cfg>)),+
        }

        pub(crate) enum AkitaOneHotBackendVerifier {
            $($variant(AkitaVerifier<$cfg>)),+
        }

        impl AkitaOneHotFamily {
            /// Select the default policy for a numeric one-hot alphabet size.
            /// Small-ring planning is always an explicit selection.
            pub fn for_k(k: usize) -> Result<Self, AkitaError> {
                match k {
                    AKITA_ONE_HOT_K16 => Ok(Self::K16),
                    AKITA_ONE_HOT_K256 => Ok(Self::K256),
                    _ => Err(AkitaError::InvalidSetup(format!("unsupported Akita one-hot K={k}"))),
                }
            }

            pub const fn k(self) -> usize {
                match self {
                    $(Self::$variant => $k),+
                }
            }
        }

        impl OneHotFamily {
            pub(crate) fn new(
                kind: AkitaOneHotFamily,
                profile: AkitaChunkProfile,
            ) -> Result<Self, AkitaError> {
                profile.witness_cfg().validate()?;
                Ok(Self { kind, profile })
            }

            pub(crate) fn from_parts(k: usize, profile: AkitaChunkProfile) -> Result<Self, AkitaError> {
                Self::new(AkitaOneHotFamily::for_k(k)?, profile)
            }

            pub(crate) const fn k(self) -> usize {
                self.kind.k()
            }

            pub(crate) const fn profile(self) -> AkitaChunkProfile {
                self.profile
            }

            pub(crate) fn num_vars_range(self, num_polys: usize) -> (usize, usize) {
                let contract = if self.k() == AKITA_ONE_HOT_K16 {
                    OneHotFamilyContract::K16(self.profile())
                } else {
                    OneHotFamilyContract::K256(self.profile())
                };
                contract.num_vars_range(num_polys)
            }

            pub(crate) fn validate_num_vars(
                self,
                num_vars: usize,
                num_polys: usize,
            ) -> Result<(), AkitaError> {
                let (min, max) = self.num_vars_range(num_polys);
                if !(min..=max).contains(&num_vars) {
                    return Err(AkitaError::InvalidSetup(format!(
                        "one-hot K={} profile {:?} final arity {num_vars} with {num_polys} polynomials is outside the supported range {min}..={max}",
                        self.k(), self.profile(),
                    )));
                }
                Ok(())
            }


        }

        impl AkitaOneHotBackendScheme {
            pub(crate) fn from_artifact(
                family: OneHotFamily,
                bytes: &[u8],
            ) -> Result<Self, AkitaError> {
                match family.kind {
                    $(AkitaOneHotFamily::$variant =>
                        TrustedScheduleCatalog::<$cfg>::from_artifact_bytes(
                            bytes, family.profile().witness_cfg(),
                        ).map(AkitaCommitmentScheme::new).map(Self::$variant)),+
                }
            }

            /// The scheme over a catalog verifier view (see
            /// [`crate::AkitaVerifierSetup::prepare_verifier`]).
            pub(crate) fn from_verifier_view(
                family: OneHotFamily,
                view: &[u8],
            ) -> Result<Self, AkitaError> {
                match family.kind {
                    $(AkitaOneHotFamily::$variant =>
                        TrustedScheduleCatalog::<$cfg>::from_verifier_view(
                            view, family.profile().witness_cfg(),
                        )
                            .map(AkitaCommitmentScheme::new)
                            .map(Self::$variant)),+
                }
            }

            pub(crate) fn verifier(
                &self,
                setup: AkitaVerifierSetup<<JoltOneHotK16 as CommitmentConfig>::Field>,
            ) -> Result<AkitaOneHotBackendVerifier, AkitaError> {
                match self {
                    $(Self::$variant(scheme) => scheme.verifier(setup)
                        .map(AkitaOneHotBackendVerifier::$variant)),+
                }
            }

            /// The verifier for one prepared schedule row, over a trusted key
            /// and terminal NTT cache.
            pub(crate) fn verifier_for_selection(
                &self,
                setup: AkitaVerifierSetup<<JoltOneHotK16 as CommitmentConfig>::Field>,
                selection: OpeningScheduleSelection,
                terminal_cache: TrustedTerminalCache<'_>,
            ) -> Result<AkitaOneHotBackendVerifier, AkitaError> {
                match self {
                    $(Self::$variant(scheme) => AkitaVerifier::for_selection(
                        setup,
                        scheme.schedules().clone(),
                        selection,
                        Some(terminal_cache),
                    )
                    .map(AkitaOneHotBackendVerifier::$variant)),+
                }
            }
        }
    };
}
one_hot_families!(define_family_types {});

macro_rules! dispatch_family {
    ($family:expr, |$cfg:ident| $body:expr; $(($variant:ident, $k:path, $family_cfg:ty)),+ $(,)?) => {{
        match $family.kind {
            $(
                $crate::one_hot_family::AkitaOneHotFamily::$variant => {
                    type $cfg = $family_cfg;
                    $body
                }
            ),+
        }
    }};

}
pub(crate) use dispatch_family;

macro_rules! dispatch_scheme {
    ($scheme:expr, |$typed:ident| $body:expr; $(($variant:ident, $k:path, $family_cfg:ty)),+ $(,)?) => {{
        match $scheme {
            $(
                $crate::one_hot_family::AkitaOneHotBackendScheme::$variant($typed) => $body
            ),+
        }
    }};
    ($scheme:expr, |$typed:ident, $cfg:ident| $body:expr; $(($variant:ident, $k:path, $family_cfg:ty)),+ $(,)?) => {{
        match $scheme {
            $(
                $crate::one_hot_family::AkitaOneHotBackendScheme::$variant($typed) => {
                    type $cfg = $family_cfg;
                    $body
                }
            ),+
        }
    }};
}
pub(crate) use dispatch_scheme;

macro_rules! dispatch_verifier {
    ($verifier:expr, |$typed:ident| $body:expr; $(($variant:ident, $k:path, $family_cfg:ty)),+ $(,)?) => {{
        match $verifier {
            $(
                $crate::one_hot_family::AkitaOneHotBackendVerifier::$variant($typed) => $body
            ),+
        }
    }};
}
pub(crate) use dispatch_verifier;

macro_rules! with_one_hot_family {
    ($family:expr, |$cfg:ident| $body:expr) => {{
        use $crate::one_hot_family::dispatch_family;
        $crate::one_hot_family::one_hot_families!(dispatch_family { $family, |$cfg| $body })
    }};
    (scheme $scheme:expr, |$typed:ident| $body:expr) => {{
        use $crate::one_hot_family::dispatch_scheme;
        $crate::one_hot_family::one_hot_families!(dispatch_scheme { $scheme, |$typed| $body })
    }};
    (scheme $scheme:expr, |$typed:ident, $cfg:ident| $body:expr) => {{
        use $crate::one_hot_family::dispatch_scheme;
        $crate::one_hot_family::one_hot_families!(dispatch_scheme { $scheme, |$typed, $cfg| $body })
    }};
    (verifier $verifier:expr, |$typed:ident| $body:expr) => {{
        use $crate::one_hot_family::dispatch_verifier;
        $crate::one_hot_family::one_hot_families!(dispatch_verifier { $verifier, |$typed| $body })
    }};
}
pub(crate) use with_one_hot_family;
