use jolt_cuda::{Context, ContextOptions, Device, DeviceBuffer, Lane};
use jolt_program::preprocess::JoltProgramPreprocessing;
use jolt_riscv::JoltInstructionKind as Kind;
use jolt_witness::witnesses::{Extract, InstructionRafFlag, LookupIndex, TableIndex, WitnessEnv};

use super::instruction_row;
use crate::lookup::LookupWorker;

#[test]
fn lookup_indices_and_flags_match_witness_for_all_tags() {
    let rows = Kind::ALL
        .iter()
        .flat_map(|&kind| {
            [
                instruction_row(kind, u64::MAX, 16),
                instruction_row(kind, 1, -8),
            ]
        })
        .collect::<Vec<_>>();
    let context = Context::new(&Device::open(0).unwrap(), &ContextOptions::default()).unwrap();
    let stream = context.stream(Lane::Compute);
    let mut worker = LookupWorker::load(&context).unwrap();
    let mut buffer = DeviceBuffer::alloc(stream, size_of_val(rows.as_slice())).unwrap();
    buffer
        .copy_in(stream, 0, bytemuck::cast_slice(&rows))
        .unwrap();
    let present = worker
        .ensure(&context, 1, &buffer, &mut Default::default())
        .unwrap();
    let shard = worker.get(1).unwrap();
    let mut bits = vec![0; 2 * rows.len()];
    let mut flags = vec![0; rows.len()];
    shard.bits.copy_out(stream, 0, &mut bits).unwrap();
    shard.flags.copy_out(stream, 0, &mut flags).unwrap();

    let preprocessing = JoltProgramPreprocessing {
        bytecode: Default::default(),
        ram: Default::default(),
        memory_layout: Default::default(),
        max_padded_trace_length: rows.len().next_power_of_two(),
    };
    let env = WitnessEnv::new(&preprocessing);
    let mut tables = 0;
    for ((row, [lo, hi]), flag) in rows.iter().zip(bits.as_chunks::<2>().0).zip(flags) {
        let index = LookupIndex::extract(row, None, &env).unwrap();
        let table = TableIndex::extract(row, None, &env).unwrap();
        let raf = InstructionRafFlag::extract(row, None, &env).unwrap();
        assert_eq!(
            u128::from(*lo) | (u128::from(*hi) << 64),
            index.0,
            "{row:?}"
        );
        assert_eq!((flag & 127).checked_sub(1).map(usize::from), table.0);
        assert_eq!(flag & 128 != 0, raf.0);
        if let Some(id) = table.0 {
            tables |= 1u64 << id;
        }
    }
    assert_eq!(present, tables);
}
