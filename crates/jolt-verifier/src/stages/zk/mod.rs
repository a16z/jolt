/// BlindFold is the Dory zero-knowledge backend.
#[cfg(not(feature = "akita"))]
#[doc(hidden)]
pub mod blindfold;
pub(crate) mod committed;
#[cfg(not(feature = "akita"))]
#[doc(hidden)]
pub mod inputs;
#[doc(hidden)]
pub mod outputs;

#[cfg(all(feature = "akita", feature = "zk"))]
#[doc(hidden)]
pub mod whiteout;
