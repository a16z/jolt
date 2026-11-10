//! Explicit diagnostic sampling. Ordinary commitments do not request counters.
use std::env::VarError;

use akita_error::AkitaError;
use jolt_metal::runtime::{BatchTimings, TimestampSampling};

use super::compute_error;

pub(super) struct CommitSampling {
    mode: Option<TimestampSampling>,
}

impl CommitSampling {
    pub(super) fn from_env(one_hot_k: usize) -> Result<Self, AkitaError> {
        let mode = match std::env::var("JOLT_METAL_K16_TIMESTAMPS") {
            Err(VarError::NotPresent) => None,
            Ok(value) if value == "stage" && one_hot_k == 16 => {
                Some(TimestampSampling::EncoderBoundary)
            }
            _ => {
                return Err(compute_error(
                    "JOLT_METAL_K16_TIMESTAMPS requires value stage and the K16 family",
                ))
            }
        };
        Ok(Self { mode })
    }

    pub(super) fn mode(&self) -> Option<TimestampSampling> {
        self.mode
    }

    pub(super) fn report(
        &self,
        first_block: usize,
        window_blocks: usize,
        timings: &BatchTimings,
    ) -> Result<(), AkitaError> {
        if self.mode.is_none() {
            return Ok(());
        }
        let samples = timings
            .dispatch_timestamps
            .as_ref()
            .ok_or_else(|| compute_error("requested K16 timestamp samples are unavailable"))?;
        if samples.is_empty() || !samples.len().is_multiple_of(4) {
            return Err(compute_error(
                "K16 timestamp dispatch coverage is incomplete",
            ));
        }
        for (dispatch_index, (sample, expected)) in samples
            .iter()
            .zip(
                [
                    "akita_onehot_shared_source_fp128",
                    "akita_onehot_shared_dot_fp128",
                    "akita_onehot_shared_inverse_fp128",
                    "akita_onehot_limb_combine_fp128",
                ]
                .into_iter()
                .cycle(),
            )
            .enumerate()
        {
            if sample.pipeline.as_ref() != expected {
                return Err(compute_error(
                    "K16 timestamp pipeline order differs from the dispatch loop",
                ));
            }
            tracing::info!(
                first_block,
                window_blocks,
                dispatch_index,
                pipeline = %sample.pipeline,
                start_tick = sample.start,
                end_tick = sample.end,
                "Metal K16 raw dispatch timestamps"
            );
        }
        tracing::info!(
            first_block,
            window_blocks,
            mode = "encoder_boundary",
            dispatches = samples.len(),
            command_buffer_gpu_s = timings.gpu_time.as_secs_f64(),
            scope = "diagnostic raw ticks; encoder intervals may overlap and are not production time fractions",
            "Metal K16 timestamp window"
        );
        Ok(())
    }
}
