use jolt_field::CanonicalBytes;
use serde::{Deserialize, Serialize};

use crate::Encoding;

/// An empty commitment for protocols that have no commitment to send.
/// Its empty encoding lets generic transcript code use the same message schedule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoCommitment;

impl CanonicalBytes for NoCommitment {
    const NUM_BYTES: usize = 0;

    fn to_bytes_le(&self, _out: &mut [u8]) {}
}

impl Encoding for NoCommitment {
    fn encode(&self) -> impl AsRef<[u8]> {
        []
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_commitment_encodes_no_bytes() {
        assert_eq!(NoCommitment::NUM_BYTES, 0);
        assert_eq!(NoCommitment.encode().as_ref(), []);

        let mut output = [0xa5];
        NoCommitment.to_bytes_le(&mut output);
        assert_eq!(output, [0xa5]);
    }
}
