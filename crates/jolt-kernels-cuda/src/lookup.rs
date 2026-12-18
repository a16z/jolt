use std::collections::hash_map::Entry;
use std::collections::HashMap;

use jolt_cuda::{Context, CudaError, DeviceBuffer, Grid, Lane, Module, Violation};
use jolt_kernels::__device::read_raf_claim_byte;
use jolt_lookup_tables::{InstructionLookupTable, LookupTableKind, XLEN};
use jolt_riscv::{
    Flags, InterleavedBitsMarker, JoltInstruction, JoltInstructionKind as Kind, JoltInstructionRow,
    JoltTraceRow,
};

use crate::abi::LookupKernels;
use crate::hot::HotWorker;
use crate::prefix::dimension;
use crate::rounds::THREADS;

const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/lookup.fatbin"));
const _: () = assert!(LookupTableKind::<XLEN>::COUNT <= u64::BITS as usize);

/// Only physical cycles are stored. Padded cycles have zero index and flags.
pub(crate) struct Lookup {
    pub bits: DeviceBuffer<u64>,
    pub flags: DeviceBuffer<u8>,
    pub present: u64,
}

impl Lookup {
    pub fn len(&self) -> usize {
        self.flags.len()
    }

    pub fn bytes(live: usize) -> usize {
        Self::bytes_without_pc(live) + live * size_of::<u32>()
    }

    pub fn bytes_without_pc(live: usize) -> usize {
        live * (2 * size_of::<u64>() + 1) + 2 * size_of::<u64>() + Self::tag_count()
    }

    fn tag_count() -> usize {
        Kind::ALL
            .iter()
            .map(|kind| usize::from(kind.tag().0))
            .max()
            .unwrap_or(0)
            + 1
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "tag_count covers every tag in Kind::ALL"
    )]
    fn tags() -> Vec<u8> {
        let mut tags = vec![0; Self::tag_count()];
        for &kind in Kind::ALL {
            let instruction = JoltInstruction::from(JoltInstructionRow {
                instruction_kind: kind,
                ..Default::default()
            });
            let table = InstructionLookupTable::<XLEN>::lookup_table(&instruction);
            let raf = !instruction.circuit_flags().is_interleaved_operands();
            tags[usize::from(kind.tag().0)] = read_raf_claim_byte(table.map(|t| t.index()), raf);
        }
        tags
    }

    #[expect(unsafe_code, reason = "typed lookup index extraction")]
    fn build(
        context: &Context,
        kernels: &LookupKernels,
        rows: &DeviceBuffer<u8>,
        id: u64,
        hot: &mut HotWorker,
    ) -> Result<Self, CudaError> {
        let stream = context.stream(Lane::Compute);
        let live = rows.len() / size_of::<JoltTraceRow>();
        let n = dimension(live)?;
        let mut bits = DeviceBuffer::alloc(stream, 2 * live)?;
        let mut flags = DeviceBuffer::alloc(stream, live)?;
        let mut present = 0;
        if n != 0 {
            let tags = Self::tags();
            let mut tag_table = DeviceBuffer::alloc(stream, tags.len())?;
            tag_table.copy_in(stream, 0, &tags)?;
            let mut meta = DeviceBuffer::alloc(stream, 2)?;
            meta.copy_in(stream, 0, &[0; 2])?;
            hot.capture_pc(stream, id, live, |pc| {
                // SAFETY: resident rows were uploaded as JoltTraceRow values. Their
                // tags come from Kind::ALL. bits, flags and pc hold two limbs, one
                // byte and one PC per row (capture_pc supplies live PC entries), and
                // meta holds two zeroed words.
                unsafe {
                    kernels.lookup_rows.launch(
                        stream,
                        Grid::new(n.div_ceil(THREADS), THREADS),
                        rows,
                        n,
                        &tag_table,
                        &mut bits,
                        &mut flags,
                        &mut meta,
                        pc,
                    )?;
                }
                let mut metadata = [0; 2];
                meta.copy_out(stream, 0, &mut metadata)?;
                let [tables, max] = metadata;
                present = tables;
                Ok(max)
            })?;
        }
        Ok(Self {
            bits,
            flags,
            present,
        })
    }
}

pub(crate) struct LookupWorker {
    pub kernels: LookupKernels,
    shards: HashMap<u64, Lookup>,
}

impl LookupWorker {
    #[expect(unsafe_code, reason = "load embedded nvcc image")]
    pub fn load(context: &Context) -> Result<Self, CudaError> {
        // SAFETY: lookup.cu includes the generated LookupKernels prototypes.
        let kernels = unsafe { Module::load(context, IMAGE)? };
        Ok(Self {
            kernels,
            shards: HashMap::new(),
        })
    }

    pub fn ensure(
        &mut self,
        context: &Context,
        id: u64,
        rows: &DeviceBuffer<u8>,
        hot: &mut HotWorker,
    ) -> Result<u64, CudaError> {
        let lookup = match self.shards.entry(id) {
            Entry::Vacant(entry) => {
                entry.insert(Lookup::build(context, &self.kernels, rows, id, hot)?)
            }
            Entry::Occupied(entry) => entry.into_mut(),
        };
        Ok(lookup.present)
    }

    pub fn get(&self, id: u64) -> Result<&Lookup, CudaError> {
        self.shards.get(&id).ok_or(CudaError::Contract {
            operation: "instruction lookup rows",
            violation: Violation::MissingAllocation,
        })
    }

    pub fn release(&mut self, id: u64) {
        let _ = self.shards.remove(&id);
    }
}
