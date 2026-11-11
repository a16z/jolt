//! Reuse class-local RAF partials only when the suffix is the same function.
use std::collections::BTreeMap;

use super::{JOB_LANES, NONE};

type Job = [u32; 5 + 2 * JOB_LANES];
pub(super) type AliasedJob = [u32; 5 + 3 * JOB_LANES];

pub(super) fn phase_jobs(
    jobs: &[Job],
    raf_jobs: usize,
    suffix_bits: usize,
    enabled: bool,
) -> Vec<AliasedJob> {
    let mut result: Vec<_> = jobs
        .iter()
        .map(|job| {
            let mut extended = [NONE; 5 + 3 * JOB_LANES];
            extended[..job.len()].copy_from_slice(job);
            extended
        })
        .collect();
    if !enabled {
        return result;
    }
    // RAF intervals partition representatives. Every suffix job covers one
    // of those same intervals, so sharing never combines different classes.
    let intervals: BTreeMap<_, _> = jobs[..raf_jobs]
        .iter()
        .enumerate()
        .map(|(index, job)| (job[0], index))
        .collect();
    for index in raf_jobs..jobs.len() {
        let job = jobs[index];
        let Some(&raf) = intervals.get(&job[0]) else {
            continue;
        };
        if jobs[raf][1] != job[1] || jobs[raf][2] != job[2] {
            continue;
        }
        let mut retained = 0;
        for slot in 0..job[4] as usize {
            // RAF lane0 is sum(weight). For interleaved operands lane2 is
            // sum(weight*right). For direct keys lane1 is sum(weight*key),
            // equal to LowerWord only once the remaining key fits in u64.
            let source = match job[5 + slot] {
                0 => Some(0),
                5 if job[2] == 0 => Some(2),
                7 if job[2] != 0 && suffix_bits <= 64 => Some(1),
                _ => None,
            };
            if let Some(source) = source {
                let alias = &mut result[raf][11 + source];
                if *alias == NONE {
                    *alias = job[8 + slot];
                    continue;
                }
            }
            result[index][5 + retained] = job[5 + slot];
            result[index][8 + retained] = job[8 + slot];
            retained += 1;
        }
        result[index][4] = retained as u32;
        for slot in retained..JOB_LANES {
            result[index][5 + slot] = NONE;
            result[index][8 + slot] = NONE;
        }
    }
    result.retain(|job| job[3] != 0 || job[4] != 0);
    result
}
