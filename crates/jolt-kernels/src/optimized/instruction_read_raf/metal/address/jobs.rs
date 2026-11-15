//! One phase's address jobs. A class's RAF histograms and its first suffix
//! histograms come from the same visit of its rows, and a suffix that is the
//! same function as a RAF histogram reuses that histogram.
use std::ops::Range;

use super::{JOB_LANES, JOB_ROWS, NONE, RAF_LANES};

/// `start, end, direct, emit_raf, suffix_count, cached`, then per lane the
/// suffix opcode and the output lane. A RAF job's lanes `0..RAF_LANES` are
/// its RAF histograms; its suffix lanes follow them.
pub(super) type Job = [u32; HEADER + 2 * JOB_LANES];

const HEADER: usize = 6;
const OPCODES: usize = HEADER;
const OUTPUTS: usize = OPCODES + JOB_LANES;

/// The representatives of one scan class and the histograms they feed.
pub(super) struct ScanClass {
    pub(super) rows: Range<u32>,
    /// Direct keys rather than interleaved operands.
    pub(super) direct: bool,
    /// Rows carry prefix-cache records.
    pub(super) cached: bool,
    /// Suffix opcode and output lane of each suffix of the class's table.
    pub(super) suffixes: Vec<[u32; 2]>,
}

/// Histogram lanes a job fills.
pub(super) fn lanes(job: &Job) -> u32 {
    job[3] * RAF_LANES as u32 + job[4]
}

pub(super) struct PhaseJobs {
    /// RAF jobs, then the jobs of the suffixes they had no lane for. RAF
    /// jobs partition the representatives, so each weight is condensed once
    /// and before any later job reads it.
    pub(super) jobs: Vec<Job>,
    pub(super) raf_jobs: usize,
    /// Output lanes that take RAF job `index`'s histograms as they are.
    shared: Vec<[u32; RAF_LANES]>,
}

impl PhaseJobs {
    pub(super) fn new(classes: &[ScanClass], suffix_bits: usize, share: bool) -> Self {
        let mut jobs = Vec::new();
        let mut shared = Vec::new();
        let mut suffix_jobs = Vec::new();
        for class in classes {
            let mut reused = [NONE; RAF_LANES];
            let mut owned = Vec::with_capacity(class.suffixes.len());
            for &[opcode, output] in &class.suffixes {
                // RAF lane 0 is sum(weight). For interleaved operands lane 2
                // is sum(weight*right). For direct keys lane 1 is
                // sum(weight*key), equal to LowerWord only once the
                // remaining key fits in u64.
                let source = match opcode {
                    0 => Some(0),
                    5 if !class.direct => Some(2),
                    7 if class.direct && suffix_bits <= 64 => Some(1),
                    _ => None,
                };
                match source.filter(|&source| share && reused[source] == NONE) {
                    Some(source) => reused[source] = output,
                    None => owned.push([opcode, output]),
                }
            }
            let (fused, later) = owned.split_at(owned.len().min(JOB_LANES - RAF_LANES));
            let raf_outputs: [u32; RAF_LANES] = if class.direct { [3, 4, 5] } else { [0, 1, 2] };
            for start in class.rows.clone().step_by(JOB_ROWS) {
                let end = start.saturating_add(JOB_ROWS as u32).min(class.rows.end);
                let header = |emit_raf: bool, suffixes: usize| {
                    let mut job = [NONE; HEADER + 2 * JOB_LANES];
                    job[..HEADER].copy_from_slice(&[
                        start,
                        end,
                        u32::from(class.direct),
                        u32::from(emit_raf),
                        suffixes as u32,
                        u32::from(class.cached),
                    ]);
                    job
                };
                let mut job = header(true, fused.len());
                job[OUTPUTS..OUTPUTS + RAF_LANES].copy_from_slice(&raf_outputs);
                for (slot, &[opcode, output]) in fused.iter().enumerate() {
                    job[OPCODES + RAF_LANES + slot] = opcode;
                    job[OUTPUTS + RAF_LANES + slot] = output;
                }
                jobs.push(job);
                shared.push(reused);
                for part in later.chunks(JOB_LANES) {
                    let mut job = header(false, part.len());
                    for (slot, &[opcode, output]) in part.iter().enumerate() {
                        job[OPCODES + slot] = opcode;
                        job[OUTPUTS + slot] = output;
                    }
                    suffix_jobs.push(job);
                }
            }
        }
        let raf_jobs = jobs.len();
        jobs.append(&mut suffix_jobs);
        Self {
            jobs,
            raf_jobs,
            shared,
        }
    }

    /// Output lanes filled from another lane's histograms.
    pub(super) fn shared_lanes(&self) -> usize {
        self.shared
            .iter()
            .flatten()
            .filter(|&&lane| lane != NONE)
            .count()
    }

    /// Job ranges dispatched together: RAF jobs before every other job.
    pub(super) fn windows(&self, batch: usize) -> Vec<Range<usize>> {
        let split = |jobs: Range<usize>| {
            let end = jobs.end;
            jobs.step_by(batch)
                .map(move |start| start..(start + batch).min(end))
        };
        split(0..self.raf_jobs)
            .chain(split(self.raf_jobs..self.jobs.len()))
            .collect()
    }

    /// For the jobs of one window, the partial histograms each output lane
    /// sums: `sources[starts[lane]..starts[lane + 1]]`, a partial being its
    /// job's index in the window times `JOB_LANES` plus its lane in the job.
    pub(super) fn sources(&self, window: Range<usize>, lanes: usize) -> (Vec<u32>, Vec<u32>) {
        let feeds = |visit: &mut dyn FnMut(u32, u32)| {
            for (local, index) in window.clone().enumerate() {
                for slot in 0..JOB_LANES {
                    let partial = (local * JOB_LANES + slot) as u32;
                    visit(self.jobs[index][OUTPUTS + slot], partial);
                    if let Some(reused) = self.shared.get(index).and_then(|lanes| lanes.get(slot)) {
                        visit(*reused, partial);
                    }
                }
            }
        };
        let mut starts = vec![0u32; lanes + 1];
        feeds(&mut |lane, _| {
            if lane != NONE {
                starts[lane as usize + 1] += 1;
            }
        });
        for lane in 0..lanes {
            starts[lane + 1] += starts[lane];
        }
        let mut next = starts.clone();
        let mut sources = vec![0u32; starts[lanes] as usize];
        feeds(&mut |lane, partial| {
            if lane != NONE {
                sources[next[lane as usize] as usize] = partial;
                next[lane as usize] += 1;
            }
        });
        (starts, sources)
    }
}
