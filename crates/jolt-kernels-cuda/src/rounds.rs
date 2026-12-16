use bytemuck::Zeroable;
use jolt_cuda::{AbiType, CudaError, CudaField, DeviceBuffer, Stream, Violation};
use jolt_field::Zero;
use jolt_kernels::SumcheckKernelError;

use crate::Scalar;

pub(crate) type Buffer = DeviceBuffer<<Scalar as AbiType>::Device>;
pub(crate) const HOST_PAIRS: usize = 128;

/// One inner table per scale, then the worker's contiguous outer weights.
/// The outer table must split exactly across the power-of-two gang.
pub(crate) struct Factors {
    pub values: Vec<Scalar>,
    pub width: usize,
    pub terms: usize,
}

impl Factors {
    pub(crate) fn shards<'a>(
        inner: &'a [Scalar],
        outer: &'a [Scalar],
        scales: &'a [Scalar],
        workers: usize,
    ) -> impl Iterator<Item = Self> + 'a {
        // A short outer dimension must produce a typed WaveSize error, never
        // panic on a zero chunk size. All dimensions here are powers of two.
        outer
            .chunks_exact(outer.len().div_ceil(workers).max(1))
            .map(move |chunk| {
                let values = scales
                    .iter()
                    .flat_map(|&scale| inner.iter().map(move |&v| scale * v))
                    .chain(chunk.iter().copied())
                    .collect();
                Self {
                    values,
                    width: inner.len(),
                    terms: inner.len() * chunk.len(),
                }
            })
    }
}

pub(crate) fn round_error(error: CudaError) -> SumcheckKernelError<Scalar> {
    SumcheckKernelError::ComputeBackend {
        backend: "cuda",
        message: error.to_string(),
    }
}

pub(crate) fn combine<const N: usize>(shards: Vec<Vec<Scalar>>) -> Result<[Scalar; N], CudaError> {
    let mut result = [Scalar::zero(); N];
    for shard in shards {
        if shard.len() != N {
            return Err(CudaError::Contract {
                operation: "gang reduction",
                violation: Violation::LengthMismatch {
                    from: shard.len(),
                    to: N,
                },
            });
        }
        for (acc, x) in result.iter_mut().zip(shard) {
            *acc += x;
        }
    }
    Ok(result)
}

pub(crate) fn upload(stream: Stream<'_>, values: &[Scalar]) -> Result<Buffer, CudaError> {
    let bits = values
        .iter()
        .copied()
        .map(AbiType::to_device)
        .collect::<Vec<_>>();
    let mut buffer = Buffer::alloc(stream, bits.len())?;
    buffer.copy_in(stream, 0, &bits)?;
    Ok(buffer)
}

pub(crate) fn download(
    stream: Stream<'_>,
    buffer: &Buffer,
    count: usize,
) -> Result<Vec<Scalar>, CudaError> {
    let mut bits = vec![Zeroable::zeroed(); count];
    buffer.copy_out_bits(stream, 0, &mut bits)?;
    bits.into_iter().map(Scalar::read).collect()
}
