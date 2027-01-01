#![no_main]
use jolt_dory::{DoryCommitment, DoryProof, DoryVerifierSetup};
use libfuzzer_sys::fuzz_target;

macro_rules! decode_as {
    ($data:expr, $config:expr, $($ty:ty),+ $(,)?) => {
        $(
            let _ = serde_json::from_slice::<$ty>($data);
            let _ = bincode::serde::decode_from_slice::<$ty, _>($data, $config);
        )+
    };
}

fuzz_target!(|data: &[u8]| {
    let config = bincode::config::standard();

    decode_as!(data, config, DoryCommitment, DoryProof, DoryVerifierSetup);
});
