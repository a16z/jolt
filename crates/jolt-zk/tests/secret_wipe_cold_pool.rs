#![cfg(feature = "parallel")]

use jolt_zk::secret::{wipe, SecretVec};
use rayon::ThreadPoolBuilder;

#[test]
fn wipe_outside_rayon_does_not_initialize_global_pool() {
    let mut words = vec![0xA5A5_A5A5u64; (1 << 16) + 7];
    wipe(&mut words);
    assert_eq!(words, [] as [u64; 0]);

    let secret = SecretVec::from(vec![0x5A5A_5A5Au64; (1 << 16) + 7]);
    drop(secret);

    assert!(
        ThreadPoolBuilder::new()
            .num_threads(1)
            .build_global()
            .is_ok(),
        "wipe outside a Rayon pool must not eagerly initialize the global pool"
    );
}
