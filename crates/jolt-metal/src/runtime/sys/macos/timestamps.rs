//! Optional dispatch- or encoder-boundary diagnostics in the GPU's raw
//! clock domain. Sampling never changes command-buffer submission boundaries.
use std::mem::size_of;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLCommonCounterSetTimestamp, MTLCounterErrorDomain, MTLCounterSampleBuffer,
    MTLCounterSampleBufferDescriptor, MTLCounterSampleBufferError, MTLCounterSamplingPoint,
    MTLCounterSet, MTLDevice, MTLStorageMode,
};

use super::{describe, objc};
use crate::error::MetalError;
use crate::runtime::TimestampSampling;

pub(super) struct TimestampSamples {
    pub(super) buffer: Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>,
    pub(super) mode: TimestampSampling,
    capacity: usize,
    used: usize,
}

impl TimestampSamples {
    pub(super) fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        max_dispatches: usize,
        mode: TimestampSampling,
    ) -> Result<Option<Self>, MetalError> {
        let capacity =
            max_dispatches
                .checked_mul(2)
                .filter(|&n| n > 0)
                .ok_or(MetalError::InvalidBatch {
                    reason: "invalid timestamp sample capacity",
                })?;
        objc("timestamp counter creation", || {
            let point = match mode {
                TimestampSampling::DispatchBoundary => MTLCounterSamplingPoint::AtDispatchBoundary,
                TimestampSampling::EncoderBoundary => MTLCounterSamplingPoint::AtStageBoundary,
            };
            if !device.supportsCounterSampling(point) {
                return Ok(None);
            }
            let Some(sets) = device.counterSets() else {
                return Ok(None);
            };
            // SAFETY: immutable framework-provided NSString constant.
            let timestamp_name = unsafe { MTLCommonCounterSetTimestamp };
            let Some(set) = (0..sets.count())
                .map(|index| sets.objectAtIndex(index))
                .find(|set| *set.name() == *timestamp_name)
            else {
                return Ok(None);
            };
            let bytes = capacity
                .checked_mul(size_of::<u64>())
                .ok_or(MetalError::InvalidBatch {
                    reason: "timestamp sample bytes overflow",
                })?;
            if bytes > device.maxBufferLength() {
                return Err(MetalError::InvalidBatch {
                    reason: "timestamp sample capacity exceeds device buffer limit",
                });
            }
            let descriptor = MTLCounterSampleBufferDescriptor::new();
            descriptor.setCounterSet(Some(&set));
            descriptor.setStorageMode(MTLStorageMode::Shared);
            // SAFETY: positive count checked for multiplication overflow and
            // bounded by the device's maximum buffer allocation above.
            unsafe {
                descriptor.setSampleCount(capacity);
            }
            let buffer = device
                .newCounterSampleBufferWithDescriptor_error(&descriptor)
                .map_err(|error| {
                    // SAFETY: immutable framework-provided NSString constant.
                    let domain = unsafe { MTLCounterErrorDomain };
                    if *error.domain() == *domain
                        && error.code() == MTLCounterSampleBufferError::OutOfMemory.0
                    {
                        MetalError::AllocationFailed { bytes }
                    } else {
                        MetalError::TimestampSampling {
                            reason: describe(&error),
                        }
                    }
                })?;
            Ok(Some(TimestampSamples {
                buffer,
                mode,
                capacity,
                used: 0,
            }))
        })?
    }

    pub(super) fn reserve_pair(&mut self) -> Result<[usize; 2], MetalError> {
        let next = self
            .used
            .checked_add(2)
            .filter(|&n| n <= self.capacity)
            .ok_or(MetalError::InvalidBatch {
                reason: "timestamp dispatch capacity exceeded",
            })?;
        let end = self.used.checked_add(1).ok_or(MetalError::InvalidBatch {
            reason: "timestamp index overflows",
        })?;
        let start = self.used;
        self.used = next;
        Ok([start, end])
    }

    #[expect(
        clippy::arithmetic_side_effects,
        clippy::indexing_slicing,
        reason = "sample bytes are bounded by capacity <= maxBufferLength/8; as_chunks::<16>() bounds both 8-byte slices"
    )]
    pub(super) fn resolve(&self) -> Result<Vec<[u64; 2]>, MetalError> {
        if self.used == 0 {
            return Ok(Vec::new());
        }
        objc("timestamp counter resolution", || {
            // SAFETY: every sample in this range was encoded within the
            // allocation and command-buffer completion has been confirmed.
            let data = unsafe { self.buffer.resolveCounterRange(NSRange::new(0, self.used)) }
                .ok_or(MetalError::TimestampSampling {
                    reason: "counter resolution returned no data".to_owned(),
                })?;
            // SAFETY: NSData is retained, immutable, and confined to this
            // closure. Parsing byte arrays avoids an alignment assumption.
            let bytes = unsafe { data.as_bytes_unchecked() };
            if bytes.len() != self.used * size_of::<u64>() {
                return Err(MetalError::TimestampSampling {
                    reason: "unexpected timestamp result length".to_owned(),
                });
            }
            let mut result = Vec::with_capacity(self.used / 2);
            let mut previous_start = 0;
            let mut previous = 0;
            for (index, pair) in bytes.as_chunks::<16>().0.iter().enumerate() {
                let mut start = [0; 8];
                let mut end = [0; 8];
                start.copy_from_slice(&pair[..8]);
                end.copy_from_slice(&pair[8..]);
                let start = u64::from_ne_bytes(start);
                let end = u64::from_ne_bytes(end);
                let failure = if start == u64::MAX || end == u64::MAX {
                    Some("counter error sentinel")
                } else if end < start {
                    Some("reversed interval")
                } else if self.mode == TimestampSampling::DispatchBoundary && start < previous {
                    Some("overlap with previous interval")
                } else {
                    None
                };
                if let Some(failure) = failure {
                    return Err(MetalError::TimestampSampling {
                        reason: format!(
                            "{failure}: mode={:?}, dispatch_index={index}, sample_indices=[{}, {}], \
                             start={start} ({start:#018x}), end={end} ({end:#018x}), \
                             previous_start={previous_start} ({previous_start:#018x}), \
                             previous_end={previous} ({previous:#018x}), used={}, capacity={}",
                            self.mode,
                            index * 2,
                            index * 2 + 1,
                            self.used,
                            self.capacity,
                        ),
                    });
                }
                result.push([start, end]);
                previous_start = start;
                previous = end;
            }
            Ok(result)
        })?
    }
}
