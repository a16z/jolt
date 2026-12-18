use std::collections::hash_map::Entry;
use std::collections::HashMap;

use jolt_claims::protocols::jolt::{JoltPolynomialId, JoltVirtualPolynomial};
use jolt_cuda::{Context, CudaError, DeviceBuffer, Grid, Lane, Stream, Violation};
use jolt_kernels::KernelError;
use jolt_witness::JoltWitnessPlane;

use crate::abi::LookupKernels;
use crate::lookup::Lookup;
use crate::prefix::dimension;
use crate::ram_rw::RamWorker;
use crate::resident::DeviceRows;
use crate::rounds::THREADS;
use crate::slot::{Decline, Plan, PlanContext};
use crate::Scalar;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Domain {
    lowest: u64,
    words: usize,
    bytecode: usize,
}

impl Domain {
    fn ram_bits(witness: &dyn JoltWitnessPlane<Scalar>) -> Result<usize, KernelError<Scalar>> {
        Ok(witness
            .shape(JoltPolynomialId::Virtual(
                JoltVirtualPolynomial::RamValFinal,
            ))?
            .log_rows)
    }

    pub fn new(witness: &dyn JoltWitnessPlane<Scalar>) -> Result<Self, KernelError<Scalar>> {
        let program = witness.program_preprocessing();
        let log_k = Self::ram_bits(witness)?;
        let bytecode = program.bytecode.bytecode.len();
        if log_k >= 32 || !bytecode.is_power_of_two() {
            return Err(KernelError::InvariantViolation {
                reason: "invalid one-hot RAM or bytecode domain",
            });
        }
        Ok(Self {
            lowest: program.memory_layout.get_lowest_address(),
            words: 1 << log_k,
            bytecode,
        })
    }
}

pub(crate) struct Hot {
    pub pc: DeviceBuffer<u32>,
    pub ram: DeviceBuffer<u32>,
    domain: Domain,
}

impl Hot {
    pub fn preflight(
        witness: &dyn JoltWitnessPlane<Scalar>,
    ) -> Result<Option<Decline>, KernelError<Scalar>> {
        Ok(
            (Domain::ram_bits(witness)? >= 32).then_some(Decline::UnsupportedShape(
                "RAM word and presence bit must fit a one-hot row",
            )),
        )
    }

    pub fn bytecode_len(&self) -> usize {
        self.domain.bytecode
    }

    pub fn len(&self) -> usize {
        self.pc.len()
    }
}

pub(crate) enum HotSource {
    Lookup,
    Addresses,
    Both,
}

impl HotSource {
    pub(crate) fn cache_bytes(&self, live: usize, lookup_cached: bool, hot_cached: bool) -> usize {
        let indices = if !lookup_cached && !matches!(self, Self::Addresses) {
            Lookup::bytes_without_pc(live)
        } else {
            0
        };
        // Either cold path produces the PC. RAM validation also needs one flag.
        let pc = !hot_cached && !lookup_cached;
        let ram = !hot_cached && !matches!(self, Self::Lookup);
        let words = usize::from(pc) * live + usize::from(ram) * (live + 1);
        indices + words * size_of::<u32>()
    }
}

impl PlanContext<'_> {
    pub(crate) fn one_hot(self, source: HotSource, scratch: usize) -> Result<Plan, Decline> {
        self.one_hot_with(source, |_| scratch)
    }

    pub(crate) fn one_hot_with(
        self,
        source: HotSource,
        scratch: impl Fn(usize) -> usize,
    ) -> Result<Plan, Decline> {
        let local = self.rows.cycles() / self.workers;
        let physical = self.rows.physical_cycles();
        let lookup = self.lookup;
        let hot = self.hot;
        self.trace_with(|i| {
            let live = physical.saturating_sub(i * local).min(local);
            source.cache_bytes(live, lookup, hot) + scratch(live)
        })
    }
}

enum State {
    Pc { values: DeviceBuffer<u32>, max: u64 },
    Ready(Hot),
}

#[derive(Default)]
pub(crate) struct HotWorker(HashMap<u64, State>);

impl HotWorker {
    pub fn release(&mut self, id: u64) {
        let _ = self.0.remove(&id);
    }

    pub fn get(&self, id: u64) -> Result<&Hot, CudaError> {
        match self.0.get(&id) {
            Some(State::Ready(hot)) => Ok(hot),
            _ => Err(CudaError::Contract {
                operation: "one-hot rows",
                violation: Violation::MissingAllocation,
            }),
        }
    }

    // The lookup scan may precede bytecode validation, or follow it when
    // instruction read RAF declined and bytecode was the first admitted slot.
    pub fn capture_pc(
        &mut self,
        stream: Stream<'_>,
        id: u64,
        live: usize,
        fill: impl FnOnce(&mut DeviceBuffer<u32>) -> Result<u64, CudaError>,
    ) -> Result<(), CudaError> {
        match self.0.entry(id) {
            Entry::Vacant(entry) => {
                let mut values = DeviceBuffer::alloc(stream, live)?;
                let max = fill(&mut values)?;
                let _ = entry.insert(State::Pc { values, max });
            }
            Entry::Occupied(mut entry) => {
                let values = match entry.get_mut() {
                    State::Pc { values, .. } => values,
                    State::Ready(hot) => &mut hot.pc,
                };
                if values.len() != live {
                    return Err(CudaError::Contract {
                        operation: "lookup PC column",
                        violation: Violation::LengthMismatch {
                            from: values.len(),
                            to: live,
                        },
                    });
                }
                let _ = fill(values)?;
            }
        }
        Ok(())
    }

    #[expect(unsafe_code, reason = "checked PC and RAM extraction for cold rows")]
    pub fn ensure(
        &mut self,
        context: &Context,
        id: u64,
        rows: &DeviceRows,
        kernels: &LookupKernels,
        ram: &mut RamWorker,
        domain: Domain,
    ) -> Result<bool, CudaError> {
        let stream = context.stream(Lane::Compute);
        let live = rows.len();
        let (mut pc, has_pc) = match self.0.remove(&id) {
            Some(State::Ready(hot)) => {
                let valid = hot.domain == domain && hot.len() == live;
                let _ = self.0.insert(id, State::Ready(hot));
                return Ok(valid);
            }
            Some(State::Pc { values, max }) => {
                if max >= domain.bytecode as u64 || values.len() != live {
                    return Ok(false);
                }
                (values, true)
            }
            None => (DeviceBuffer::alloc(stream, live)?, false),
        };
        let cached = ram.take_mapped(id, domain.lowest, domain.words, live)?;
        let has_ram = cached.is_some();
        let mut mapped = match cached {
            Some(buffer) => buffer,
            None => DeviceBuffer::alloc(stream, live)?,
        };
        if live != 0 && !(has_pc && has_ram) {
            let n = dimension(live)?;
            let mut invalid = DeviceBuffer::alloc(stream, 1)?;
            invalid.copy_in(stream, 0, &[0])?;
            // SAFETY: the two physical columns each hold live rows.
            // Cached columns have already been validated against this domain.
            unsafe {
                kernels.hot_rows.launch(
                    stream,
                    Grid::new(n.div_ceil(THREADS), THREADS),
                    rows.values(),
                    rows.ids(),
                    rows.tails(),
                    n,
                    domain.bytecode as u64,
                    domain.lowest,
                    dimension(domain.words)?,
                    u32::from(has_pc),
                    u32::from(has_ram),
                    &mut pc,
                    &mut mapped,
                    &mut invalid,
                )?;
            }
            let mut flag = 0;
            invalid.copy_out(stream, 0, std::slice::from_mut(&mut flag))?;
            if flag != 0 {
                return Ok(false);
            }
        }
        let _ = self.0.insert(
            id,
            State::Ready(Hot {
                pc,
                ram: mapped,
                domain,
            }),
        );
        Ok(true)
    }
}
