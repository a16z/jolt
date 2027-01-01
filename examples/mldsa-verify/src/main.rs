use std::time::Instant;

use guest::Message;
use ml_dsa::signature::{Keypair, SignatureEncoding, Signer, Verifier};
use ml_dsa::{MlDsa44, MlDsa65, MlDsa87, MlDsaParams, SigningKey};
use tracing::info;

const MESSAGE: &[u8] = b"jolt ml-dsa guest verification benchmark";
const PURE: Message<'static> = Message::Pure {
    ctx: &[],
    msg: MESSAGE,
};

struct Vector {
    level: u8,
    pk: Vec<u8>,
    sig: Vec<u8>,
    /// FIPS 204 Table 1 `omega` and `k`, which size the trailing hint encoding.
    omega: usize,
    k: usize,
}

impl Vector {
    /// Signatures the verifier must reject. Flipping a `c_tilde` byte fails
    /// the final challenge comparison. A nonzero byte in the unused hint
    /// index slots changes no hint, so only HintBitUnpack's padding check
    /// (FIPS 204 Algorithm 21) can reject it.
    fn malformed(&self) -> Vec<Vec<u8>> {
        let mut challenge = self.sig.clone();
        challenge[0] ^= 1;
        let hints = self.sig.len() - self.omega - self.k;
        let used = usize::from(self.sig[self.sig.len() - 1]);
        assert!(used < self.omega, "test vector fills every hint slot");
        let mut padding = self.sig.clone();
        padding[hints + used] = 1;
        vec![challenge, padding]
    }
}

fn vector<P: MlDsaParams>(level: u8, omega: usize, k: usize) -> Vector {
    let signing_key = SigningKey::<P>::from_seed(&[level; 32].into());
    let verifying_key = signing_key.verifying_key();
    let signature = signing_key.sign(MESSAGE);
    verifying_key
        .verify(MESSAGE, &signature)
        .expect("ml-dsa crate rejects its own signature");
    Vector {
        level,
        pk: verifying_key.encode().to_vec(),
        sig: signature.to_bytes().to_vec(),
        omega,
        k,
    }
}

pub fn main() {
    tracing_subscriber::fmt::init();
    let prove_level = std::env::args()
        .skip_while(|arg| arg != "--prove")
        .nth(1)
        .map(|level| level.parse::<u8>().expect("--prove takes 44, 65 or 87"));

    let vectors = [
        vector::<MlDsa44>(44, 80, 4),
        vector::<MlDsa65>(65, 55, 6),
        vector::<MlDsa87>(87, 75, 8),
    ];

    for v in &vectors {
        for verify in [
            guest::mldsa_verify_software,
            guest::mldsa_verify_plain,
            guest::mldsa_verify_inlines,
        ] {
            assert!(verify(v.level, &v.pk, PURE, &v.sig));
            for sig in v.malformed() {
                assert!(!verify(v.level, &v.pk, PURE, &sig));
            }
        }
    }
    info!("native guest code accepts all ml-dsa crate signatures and rejects malformed ones");

    let mut rows = Vec::new();
    for v in &vectors {
        info!("ML-DSA-{} software", v.level);
        let software = guest::analyze_mldsa_verify_software(v.level, &v.pk, PURE, &v.sig);
        info!("ML-DSA-{} plain", v.level);
        let plain = guest::analyze_mldsa_verify_plain(v.level, &v.pk, PURE, &v.sig);
        info!("ML-DSA-{} inlines", v.level);
        let inlines = guest::analyze_mldsa_verify_inlines(v.level, &v.pk, PURE, &v.sig);
        rows.push((
            v.level,
            [software.trace_len(), plain.trace_len(), inlines.trace_len()],
        ));
    }
    println!(
        "| Parameter set | RustCrypto cycles | Plain cycles | Inline cycles | Inline vs. plain |"
    );
    println!("|---|---:|---:|---:|---:|");
    for (level, [software, plain, inline]) in rows {
        println!(
            "| ML-DSA-{level} | {software} | {plain} | {inline} | {:.2}x |",
            plain as f64 / inline as f64
        );
    }

    if let Some(level) = prove_level {
        let v = vectors
            .iter()
            .find(|v| v.level == level)
            .expect("--prove takes 44, 65 or 87");
        let target_dir = std::env::temp_dir().join("jolt-guest-targets");
        let mut program = guest::compile_mldsa_verify_inlines(&target_dir.to_string_lossy());
        let shared = guest::preprocess_shared_mldsa_verify_inlines(&mut program).unwrap();
        let prover_preprocessing = guest::preprocess_prover_mldsa_verify_inlines(shared);
        let verifier_preprocessing =
            guest::verifier_preprocessing_from_prover_mldsa_verify_inlines(&prover_preprocessing);
        let prove = guest::build_prover_mldsa_verify_inlines(program, prover_preprocessing);
        let verify = guest::build_verifier_mldsa_verify_inlines(verifier_preprocessing);

        let now = Instant::now();
        let (output, proof, io) = prove(v.level, &v.pk, PURE, &v.sig);
        info!(
            "ML-DSA-{level} inline prover runtime: {} s",
            now.elapsed().as_secs_f64()
        );
        assert!(output, "guest rejected a valid signature");
        let now = Instant::now();
        verify(v.level, &v.pk, PURE, &v.sig, output, io.panic, proof)
            .expect("proof verification failed");
        info!("verifier runtime: {} s", now.elapsed().as_secs_f64());
    }
}
