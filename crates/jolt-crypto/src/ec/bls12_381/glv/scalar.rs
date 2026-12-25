use ark_bls12_381::{Config, Fr};
use ark_ec::bls12::Bls12Config;
use ark_ff::{BigInt, PrimeField};

pub(super) const RADIX: u64 = match (Config::X_IS_NEGATIVE, Config::X) {
    (true, &[radix]) => radix,
    _ => panic!("the decomposition requires a negative, single-limb BLS parameter"),
};

const fn div_radix(limbs: [u64; 4]) -> ([u64; 4], u64) {
    let mut quotient = [0; 4];
    let mut remainder = 0;
    let mut i = 4;
    #[expect(
        clippy::indexing_slicing,
        reason = "the decrement gives indices 3 through 0"
    )]
    while i != 0 {
        i -= 1;
        let limb = (remainder as u128) << 64 | limbs[i] as u128;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the previous remainder is below RADIX"
        )]
        {
            quotient[i] = (limb / RADIX as u128) as u64;
            remainder = (limb % RADIX as u128) as u64;
        }
    }
    (quotient, remainder)
}

// r = RADIX^4 - RADIX^2 + 1, so the final quotient fits in one radix digit.
const fn split(limbs: [u64; 4]) -> [u64; 4] {
    let (quotient, d0) = div_radix(limbs);
    let (quotient, d1) = div_radix(quotient);
    let ([d3, ..], d2) = div_radix(quotient);
    [d0, d1, d2, d3]
}

// Every power through 2^254 is canonical. Generate its digits with the same
// division used for general scalars so the table needs no external constants.
const fn powers_of_two() -> [[u64; 4]; Fr::MODULUS_BIT_SIZE as usize] {
    let mut table = [[0; 4]; Fr::MODULUS_BIT_SIZE as usize];
    let mut bit = 0;
    #[expect(
        clippy::indexing_slicing,
        reason = "the loop bounds bit below the table length and bit / 64 below four"
    )]
    while bit < table.len() {
        let mut limbs = [0; 4];
        limbs[bit / 64] = 1 << (bit % 64);
        table[bit] = split(limbs);
        bit += 1;
    }
    table
}

static POWERS_OF_TWO: [[u64; 4]; Fr::MODULUS_BIT_SIZE as usize] = powers_of_two();

pub(super) fn radix_digits(scalar: Fr) -> [u64; 4] {
    let BigInt(limbs) = scalar.into_bigint();
    let [lo, hi, upper, top] = limbs;
    if hi | upper | top == 0 && lo < RADIX {
        return [lo, 0, 0, 0];
    }
    if (lo.count_ones() + hi.count_ones() + upper.count_ones() + top.count_ones()) == 1 {
        let bit = if top != 0 {
            192 + top.trailing_zeros()
        } else if upper != 0 {
            128 + upper.trailing_zeros()
        } else if hi != 0 {
            64 + hi.trailing_zeros()
        } else {
            lo.trailing_zeros()
        };
        #[expect(
            clippy::indexing_slicing,
            reason = "a canonical scalar has no bits above Fr::MODULUS_BIT_SIZE"
        )]
        return POWERS_OF_TWO[bit as usize];
    }
    split(limbs)
}

/// The eigenvalue of arkworks' G1 endomorphism is -RADIX². Grouping adjacent
/// radix digits gives k = low - high * lambda, with both magnitudes < RADIX².
pub(super) fn g1_digits(scalar: Fr) -> [u128; 2] {
    let [d0, d1, d2, d3] = radix_digits(scalar);
    let radix = u128::from(RADIX);
    [
        u128::from(d0) + radix * u128::from(d1),
        u128::from(d2) + radix * u128::from(d3),
    ]
}
