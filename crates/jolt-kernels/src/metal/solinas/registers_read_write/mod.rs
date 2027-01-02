mod sequence;

pub(super) const SOURCE: &str = concat!(
    include_str!("shader.metal"),
    "\n",
    include_str!("fused_sequence.metal")
);

pub(crate) use sequence::{
    RegistersReadWriteCycleFinish, RegistersReadWriteCycleSequence, RegistersReadWriteWorkspace,
    MAX_REGISTER_BLOCK_CAPACITY,
};

const REGISTERS_READ_WRITE_FIRST_MESSAGE_INTERSECTION_PIPELINE: &str =
    "solinas_registers_read_write_first_message_intersection";
const REGISTERS_READ_WRITE_STATELESS_BOOTSTRAP_PIPELINE: &str =
    "solinas_registers_read_write_stateless_bootstrap_message";
const REGISTERS_READ_WRITE_STATELESS_REPLAY_BOOTSTRAP_PIPELINE: &str =
    "solinas_registers_read_write_stateless_replay_bootstrap_message";
const REGISTERS_READ_WRITE_STATELESS_REPLAY_THREE_PIPELINE: &str =
    "solinas_registers_read_write_stateless_replay_three_message";
const REGISTERS_READ_WRITE_REPLAY_FOUR_MATERIALIZE_PIPELINE: &str =
    "solinas_registers_read_write_replay_four_materialize";
const REGISTERS_READ_WRITE_GEOMETRY_PIPELINE: &str = "solinas_registers_read_write_geometry";
const REGISTERS_READ_WRITE_WIDE_INDEXED_STATE_MESSAGE_PIPELINE: &str =
    "solinas_registers_read_write_wide_indexed_state_message";
const REGISTERS_READ_WRITE_WIDE_TRANSITION_COOPERATIVE_PIPELINE: &str =
    "solinas_registers_read_write_wide_transition_bind_message_cooperative";
const REGISTERS_READ_WRITE_DIRECT_COOPERATIVE_PIPELINE: &str =
    "solinas_registers_read_write_direct_bind_message_cooperative";
const REGISTERS_READ_WRITE_REDUCTION_PIPELINE: &str = "solinas_registers_read_write_reduce";
const REGISTERS_READ_WRITE_THREADS: usize = 256;
const REGISTERS_READ_WRITE_SIMD_WIDTH: usize = 32;
const REGISTERS_READ_WRITE_THREADGROUP_BYTES_MAX: u64 = 16 * 1024;
