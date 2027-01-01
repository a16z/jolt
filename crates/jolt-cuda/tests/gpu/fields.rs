use bytemuck::{NoUninit, Zeroable};
use jolt_cuda::{Context, ContextOptions, CudaField, DeviceBuffer, Grid, Lane, Module, Stream};
use jolt_field::solinas::Prime128Offset6A23801F as Fp128;
use jolt_field::{Fr, Ring};
use rand::rngs::StdRng;
use rand::{RngCore, SeedableRng};

use super::support::device;
use crate::abi::fields::FieldKernels;

// Metal's Fp128 vectors. `fp128.rs` imports `super::field::modulus`, so
// the edges take that module name here.
#[path = "../../../jolt-metal/tests/support/edges.rs"]
mod field;
#[path = "../../../jolt-metal/tests/support/fp128.rs"]
mod fp128;

fn upload<T: NoUninit>(stream: Stream<'_>, data: &[T]) -> DeviceBuffer<T> {
    let mut buffer = DeviceBuffer::alloc(stream, data.len()).unwrap();
    buffer.copy_in(stream, 0, data).unwrap();
    buffer
}

fn download<F: CudaField>(stream: Stream<'_>, buffer: &DeviceBuffer<F::Device>) -> Vec<F> {
    let mut bits = vec![Zeroable::zeroed(); buffer.len()];
    buffer.copy_out_bits(stream, 0, &mut bits).unwrap();
    bits.into_iter().map(|x| F::read(x).unwrap()).collect()
}

fn conformance<F: CudaField>(edges: &[F], mut cases: Vec<(F, F, u64)>, largest: F) {
    const BLOCK: usize = 96;
    for &a in edges {
        for &b in edges {
            cases.push((a, b, u64::MAX));
        }
        for s in [0, 1, 2, u32::MAX as u64, 1 << 32, 1 << 63, u64::MAX - 1] {
            cases.push((a, a, s));
        }
    }
    let mut rng = StdRng::seed_from_u64(0xf128_6a23_801f);
    let n = (cases.len() + (1 << 16)).next_multiple_of(BLOCK);
    cases.resize_with(n, || {
        (F::random(&mut rng), F::random(&mut rng), rng.next_u64())
    });
    let context = Context::new(&device(), &ContextOptions::default()).unwrap();
    let stream = context.stream(Lane::Compute);
    // SAFETY: nvcc checks both instantiations against the generated declarations.
    let kernels: FieldKernels<F> = unsafe {
        Module::load(
            &context,
            include_bytes!(concat!(env!("OUT_DIR"), "/fields.fatbin")),
        )
    }
    .unwrap();
    let a = upload(
        stream,
        &cases.iter().map(|v| v.0.to_device()).collect::<Vec<_>>(),
    );
    let b = upload(
        stream,
        &cases.iter().map(|v| v.1.to_device()).collect::<Vec<_>>(),
    );
    let scalars = upload(stream, &cases.iter().map(|v| v.2).collect::<Vec<_>>());
    let mut out = DeviceBuffer::alloc(stream, 12 * n).unwrap();
    let _ = u32::try_from(out.len()).unwrap();
    let grid = Grid::new(u32::try_from(n / BLOCK).unwrap(), BLOCK as u32);
    // SAFETY: three complete warps per block. Each of n threads has an
    // element in every input and twelve exclusive outputs with u32 indices.
    unsafe {
        kernels
            .operations
            .launch(stream, grid, &a, &b, &scalars, &mut out)
    }
    .unwrap();
    let results = download::<F>(stream, &out);
    for (block, values) in cases.as_chunks::<BLOCK>().0.iter().enumerate() {
        let mut grouped = [0u64; 2];
        for (i, &(_, _, s)) in values.iter().enumerate() {
            grouped[i % 2] += s & u64::from(u32::MAX);
        }
        let block_sum = values.iter().map(|v| v.0).sum::<F>();
        for (warp, lanes) in values.as_chunks::<32>().0.iter().enumerate() {
            let warp_sum = lanes.iter().map(|v| v.0).sum::<F>();
            for (lane, &(x, y, s)) in lanes.iter().enumerate() {
                let i = block * BLOCK + warp * 32 + lane;
                let expected = [
                    x + y,
                    x - y,
                    -x,
                    x * y,
                    x.square(),
                    F::from_u64(s),
                    x.mul_u64(s),
                    x.mul_u64(s) + y.mul_u64(u64::MAX),
                    x * y + y.square() + x.square(),
                    warp_sum,
                    block_sum,
                    F::from_u64(grouped[i % 2]),
                ];
                assert_eq!(
                    &results[12 * i..12 * i + 12],
                    &expected,
                    "case {i}: {x}, {y}, {s}"
                );
            }
        }
    }

    // A 1024-thread block uses every `partials` slot of `block_sum`. BN254's
    // kernel above needs too many registers per thread to launch one.
    const FULL_BLOCK: usize = 1024;
    let blocks = n / FULL_BLOCK;
    let mut block_sums = DeviceBuffer::alloc(stream, blocks * FULL_BLOCK).unwrap();
    let grid = Grid::new(u32::try_from(blocks).unwrap(), FULL_BLOCK as u32);
    // SAFETY: 32 complete warps per block. Each thread has an input element
    // and one exclusive output.
    unsafe { kernels.block_sums.launch(stream, grid, &a, &mut block_sums) }.unwrap();
    let results = download::<F>(stream, &block_sums);
    let chunks = cases.as_chunks::<FULL_BLOCK>().0.iter();
    for (block, (values, sums)) in chunks.zip(results.as_chunks::<FULL_BLOCK>().0).enumerate() {
        // Every thread sums the block sums that the block's threads received.
        let expected = values
            .iter()
            .map(|v| v.0)
            .sum::<F>()
            .mul_u64(FULL_BLOCK as u64);
        assert!(sums.iter().all(|&sum| sum == expected), "block {block}");
    }

    let mut sums = DeviceBuffer::alloc(stream, 2).unwrap();
    let mut count = DeviceBuffer::alloc(stream, 1).unwrap();
    // SAFETY: one thread writes exactly the two sums and one term count.
    unsafe {
        kernels
            .capacity
            .launch(stream, Grid::new(1, 1), largest, &mut sums, &mut count)
    }
    .unwrap();
    let mut terms = [0u64];
    count.copy_out(stream, 0, &mut terms).unwrap();
    assert_eq!(terms, [1 << 32]);
    let scale = F::from_u64(terms[0]);
    assert_eq!(
        download::<F>(stream, &sums),
        [scale * largest.square(), scale * largest.mul_u64(u64::MAX)]
    );
}

#[test]
fn fp128_matches_jolt_field() {
    let edges = field::edges::<Fp128>()
        .into_iter()
        .map(Fp128::from_u128)
        .collect::<Vec<_>>();
    let mut cases = fp128::mul_windows::<Fp128>()
        .into_iter()
        .map(|(x, y)| (Fp128::from_u128(x), Fp128::from_u128(y), 1))
        .collect::<Vec<_>>();
    cases.extend(
        fp128::mul_u64_windows::<Fp128>()
            .into_iter()
            .map(|(x, s)| (Fp128::from_u128(x), Fp128::default(), s)),
    );
    conformance(&edges, cases, -Fp128::from_u64(1));
}

#[test]
fn bn254_fr_matches_jolt_field() {
    let mut limbs = Fr::MODULUS_LIMBS;
    limbs[0] -= 1;
    let largest = Fr::from_montgomery_limbs(limbs).unwrap();
    let one = Fr::from_u64(1);
    let mut edges = vec![Fr::default(), one, -one, largest];
    for n in 1..=3 {
        let mut power = [0u64; 4];
        power[n] = 1;
        let mut below = [0u64; 4];
        below[..n].fill(u64::MAX);
        edges.push(Fr::from_montgomery_limbs(power).unwrap());
        edges.push(Fr::from_montgomery_limbs(below).unwrap());
    }
    conformance(&edges, vec![], largest);
}
