use std::fmt::Debug;
use std::num::NonZeroUsize;
use std::thread;

use jolt_cuda::launch::Argument;
use jolt_cuda::{
    Context, ContextOptions, CudaError, DeviceBuffer, DevicePtr, ErrorClass, Fence, Lane,
    PinnedBuffer, Staging, TransferTally, Violation,
};

use super::support::device;

const LEN: usize = 1 << 20;
/// Bytes of each of the two buffers [`occupy`] copies between, and the
/// copies it makes: 8 GiB of traffic, at least 25 ms at a T4's 320 GB/s, far
/// longer than enqueueing the operations a test races against them.
const BUSY_BYTES: usize = 256 << 20;
const BUSY_COPIES: usize = 16;

fn context(options: &ContextOptions) -> Context {
    Context::new(&device(), options).unwrap()
}

fn values(len: usize, seed: u64) -> Vec<u64> {
    (0..len as u64)
        .map(|index| index.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed)
        .collect()
}

fn read(buffer: &DeviceBuffer<u64>, context: &Context) -> Vec<u64> {
    let mut host = vec![0; buffer.len()];
    buffer
        .copy_out(context.stream(buffer.lane()), 0, &mut host)
        .unwrap();
    host
}

/// Keeps `lane` busy with device-to-device copies, so the operations a test
/// enqueues on it next are still queued while the test enqueues work on the
/// other lane. The caller holds the returned buffers until the test ends, so
/// no allocation in between can reuse their memory.
fn occupy(context: &Context, lane: Lane) -> [DeviceBuffer<u8>; 2] {
    let stream = context.stream(lane);
    let mut first = DeviceBuffer::<u8>::alloc(stream, BUSY_BYTES).unwrap();
    let mut second = DeviceBuffer::<u8>::alloc(stream, BUSY_BYTES).unwrap();
    first.copy_in(stream, 0, &vec![0; BUSY_BYTES]).unwrap();
    for _ in 0..BUSY_COPIES / 2 {
        second.copy_from(stream, &first).unwrap();
        first.copy_from(stream, &second).unwrap();
    }
    [first, second]
}

/// Asserts that the slices are equal, reporting the first difference rather
/// than every element.
#[track_caller]
fn assert_same<T: PartialEq + Debug>(actual: &[T], expected: &[T], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: lengths");
    let first = actual
        .iter()
        .zip(expected)
        .enumerate()
        .find(|(_, (actual, expected))| actual != expected);
    assert_eq!(
        first, None,
        "{what}: first (index, (actual, expected)) that differs"
    );
}

fn violation(result: Result<(), CudaError>) -> Violation {
    let error = result.unwrap_err();
    assert_eq!(error.class(), ErrorClass::Fault);
    match error {
        CudaError::Contract { violation, .. } => violation,
        error => unreachable!("expected a contract violation, got {error}"),
    }
}

#[test]
fn pageable_copies_round_trip() {
    let context = context(&ContextOptions::default());
    for lane in [Lane::Compute, Lane::Transfer] {
        let stream = context.stream(lane);
        let values = values(1000, 1);
        let mut buffer = DeviceBuffer::<u64>::alloc(stream, 1000).unwrap();
        buffer.copy_in(stream, 0, &values).unwrap();
        buffer.copy_in(stream, 900, &values[..100]).unwrap();

        let mut expected = values[..900].to_vec();
        expected.extend_from_slice(&values[..100]);
        assert_same(&read(&buffer, &context), &expected, "after both writes");
        let mut tail = vec![0; 100];
        buffer.copy_out(stream, 900, &mut tail).unwrap();
        assert_eq!(tail, values[..100]);
    }
}

/// Copies with page-locked memory, which the device reads and writes
/// directly, return only once they have completed. Each starts behind
/// [`occupy`], so the source is overwritten, and the destination read, while
/// a copy that returned early would still be queued.
#[test]
fn pinned_copies_complete_before_returning() {
    let context = context(&ContextOptions::default());
    let stream = context.stream(Lane::Transfer);
    let values = values(LEN, 2);
    let mut source = PinnedBuffer::<u64>::zeroed(&context, LEN).unwrap();
    assert!(source.iter().all(|&value| value == 0));
    source.copy_from_slice(&values);

    let mut buffer = DeviceBuffer::<u64>::alloc(stream, LEN).unwrap();
    let _busy = occupy(&context, Lane::Transfer);
    buffer.copy_in(stream, 0, &source).unwrap();
    source.fill(0);
    let mut destination = PinnedBuffer::<u64>::zeroed(&context, LEN).unwrap();
    let _busy_again = occupy(&context, Lane::Transfer);
    buffer.copy_out(stream, 0, &mut destination).unwrap();
    assert_same(&destination, &values, "pinned destination");
}

#[test]
fn device_copies_round_trip() {
    let context = context(&ContextOptions::default());
    let stream = context.stream(Lane::Compute);
    let values = values(LEN, 3);
    let mut source = DeviceBuffer::<u64>::alloc(stream, LEN).unwrap();
    source.copy_in(stream, 0, &values).unwrap();
    let mut copy = DeviceBuffer::<u64>::alloc(stream, LEN).unwrap();
    copy.copy_from(stream, &source).unwrap();
    assert_same(&read(&copy, &context), &values, "device copy");
}

/// Sources shorter than a stage, one byte either side of whole stages, and
/// many stages with a remainder, written at an offset that leaves the stage
/// boundaries unaligned with the buffer's. Each staged copy starts behind
/// [`occupy`], so from the third stage on the host comes back to a half
/// while the copy that last read it is still queued.
#[test]
fn staged_copies_round_trip_at_lengths_off_the_stage() {
    // Exercise parallel fills with a partial cache line at the end.
    const STAGE: usize = (1 << 20) + 3;
    const OFFSET: usize = 3;
    let context = context(&ContextOptions::default());
    let stream = context.stream(Lane::Transfer);
    let mut staging = Staging::new(&context, NonZeroUsize::new(STAGE).unwrap()).unwrap();
    for len in [
        0,
        1,
        STAGE - 1,
        STAGE,
        STAGE + 1,
        2 * STAGE - 1,
        2 * STAGE + 1,
        10 * STAGE + 17,
    ] {
        let words = values(len.div_ceil(size_of::<u64>()), len as u64);
        let source = &bytemuck::cast_slice::<_, u8>(&words)[..len];
        let mut buffer = DeviceBuffer::<u8>::alloc(stream, OFFSET + len).unwrap();
        buffer.copy_in(stream, 0, &vec![0; OFFSET + len]).unwrap();
        let _busy = occupy(&context, Lane::Transfer);
        buffer
            .copy_in_staged(stream, OFFSET, source, &mut staging)
            .unwrap();

        let mut back = vec![0xFF; OFFSET + len];
        buffer.copy_out(stream, 0, &mut back).unwrap();
        assert_eq!(back[..OFFSET], [0; OFFSET], "len {len}");
        assert_same(&back[OFFSET..], source, &format!("len {len}"));
    }
}

/// After the buffer is allocated on the transfer lane and handed to the
/// compute lane, a first write there lands after the allocation's poison
/// fill, which would otherwise overwrite it.
#[test]
fn compute_write_after_a_handoff_follows_the_allocation() {
    let context = context(&ContextOptions {
        debug_poison: true,
        ..ContextOptions::default()
    });
    let _busy = occupy(&context, Lane::Transfer);
    let mut buffer = DeviceBuffer::<u64>::alloc(context.stream(Lane::Transfer), LEN).unwrap();
    buffer.hand_to(Lane::Compute).unwrap();
    assert_eq!(buffer.lane(), Lane::Compute);
    let values = values(LEN, 4);
    buffer
        .copy_in(context.stream(Lane::Compute), 0, &values)
        .unwrap();

    context
        .stream(Lane::Transfer)
        .record()
        .unwrap()
        .wait()
        .unwrap();
    assert_same(&read(&buffer, &context), &values, "compute write");
}

/// An overwrite on the transfer lane, after the buffer is handed back,
/// leaves unchanged the result of a compute-lane read still queued at the
/// handoff.
#[test]
fn transfer_overwrite_after_a_handoff_waits_for_a_queued_read() {
    let context = context(&ContextOptions::default());
    let (compute, transfer) = (
        context.stream(Lane::Compute),
        context.stream(Lane::Transfer),
    );
    let first = values(LEN, 5);
    let mut source = DeviceBuffer::<u64>::alloc(transfer, LEN).unwrap();
    source.copy_in(transfer, 0, &first).unwrap();
    source.hand_to(Lane::Compute).unwrap();
    let _busy = occupy(&context, Lane::Compute);
    let mut copy = DeviceBuffer::<u64>::alloc(compute, LEN).unwrap();
    copy.copy_from(compute, &source).unwrap();

    source.hand_to(Lane::Transfer).unwrap();
    source.copy_in(transfer, 0, &values(LEN, 6)).unwrap();
    assert_same(&read(&copy, &context), &first, "queued read");
}

/// A buffer dropped right after a handoff is freed after the old lane's
/// queued read: a new allocation on the new lane gets the freed bytes, and
/// overwriting them leaves the read's result intact.
#[test]
fn drop_after_a_handoff_frees_after_a_queued_read() {
    let context = context(&ContextOptions::default());
    let (compute, transfer) = (
        context.stream(Lane::Compute),
        context.stream(Lane::Transfer),
    );
    let first = values(LEN, 7);
    let mut source = DeviceBuffer::<u64>::alloc(compute, LEN).unwrap();
    source.copy_in(compute, 0, &first).unwrap();
    let _busy = occupy(&context, Lane::Compute);
    let mut copy = DeviceBuffer::<u64>::alloc(compute, LEN).unwrap();
    copy.copy_from(compute, &source).unwrap();

    source.hand_to(Lane::Transfer).unwrap();
    let address = DevicePtr::<u64>::pack(&source, transfer).unwrap();
    drop(source);
    let mut reused = DeviceBuffer::<u64>::alloc(transfer, LEN).unwrap();
    assert_eq!(DevicePtr::<u64>::pack(&reused, transfer).unwrap(), address);
    reused.copy_in(transfer, 0, &values(LEN, 8)).unwrap();
    assert_same(&read(&copy, &context), &first, "queued read");
}

/// A buffer dropped while `owner` has a read of it queued must be freed on
/// `owner`, after the read: freed on `other` instead, its bytes would go at
/// once to `other`'s next allocation, whose overwrite would change the
/// read's result. Each test calls this in a process, and so a pool, of its
/// own.
fn drop_frees_on_the_owning_lane(owner: Lane, other: Lane) {
    let context = context(&ContextOptions::default());
    let (owner_stream, other_stream) = (context.stream(owner), context.stream(other));
    let first = values(LEN, 15);
    let mut source = DeviceBuffer::<u64>::alloc(other_stream, LEN).unwrap();
    source.copy_in(other_stream, 0, &first).unwrap();
    source.hand_to(owner).unwrap();
    let _busy = occupy(&context, owner);
    let mut copy = DeviceBuffer::<u64>::alloc(owner_stream, LEN).unwrap();
    copy.copy_from(owner_stream, &source).unwrap();

    drop(source);
    let mut reused = DeviceBuffer::<u64>::alloc(other_stream, LEN).unwrap();
    reused.copy_in(other_stream, 0, &values(LEN, 16)).unwrap();
    assert_same(&read(&copy, &context), &first, "queued read");
}

#[test]
fn drop_frees_on_the_transfer_lane_when_it_owns_the_buffer() {
    drop_frees_on_the_owning_lane(Lane::Transfer, Lane::Compute);
}

#[test]
fn drop_frees_on_the_compute_lane_when_it_owns_the_buffer() {
    drop_frees_on_the_owning_lane(Lane::Compute, Lane::Transfer);
}

/// Each copy given a stream of a lane or context that does not own one of
/// its buffers fails as a fault and enqueues nothing.
#[test]
fn a_use_off_the_owning_lane_is_a_fault_and_enqueues_nothing() {
    let context = context(&ContextOptions::default());
    let other = Context::new(&device(), &ContextOptions::default()).unwrap();
    let (compute, transfer) = (
        context.stream(Lane::Compute),
        context.stream(Lane::Transfer),
    );
    let first = values(LEN, 9);
    let second = values(LEN, 10);
    let mut buffer = DeviceBuffer::<u64>::alloc(compute, LEN).unwrap();
    buffer.copy_in(compute, 0, &first).unwrap();
    let mut on_transfer = DeviceBuffer::<u64>::alloc(transfer, LEN).unwrap();
    on_transfer.copy_in(transfer, 0, &second).unwrap();
    let stage = NonZeroUsize::new(4096).unwrap();
    let mut staging = Staging::new(&context, stage).unwrap();
    let mut other_staging = Staging::new(&other, stage).unwrap();
    let tally = context.transfers();

    let wrong_lane = Violation::WrongLane {
        owner: Lane::Compute,
        lane: Lane::Transfer,
    };
    let mut host = vec![0; LEN];
    assert_eq!(violation(buffer.copy_in(transfer, 0, &second)), wrong_lane);
    assert_eq!(
        violation(buffer.copy_in_staged(transfer, 0, &second, &mut staging)),
        wrong_lane
    );
    assert_eq!(
        violation(buffer.copy_out(transfer, 0, &mut host)),
        wrong_lane
    );
    assert_eq!(
        violation(buffer.copy_from(compute, &on_transfer)),
        Violation::WrongLane {
            owner: Lane::Transfer,
            lane: Lane::Compute,
        }
    );
    assert_eq!(
        violation(buffer.copy_in(other.stream(Lane::Compute), 0, &second)),
        Violation::OtherContext
    );
    assert_eq!(
        violation(buffer.copy_in_staged(compute, 0, &second, &mut other_staging)),
        Violation::OtherContext
    );

    assert_eq!(context.transfers(), tally);
    assert_same(&read(&buffer, &context), &first, "buffer");
    assert_same(&host, &vec![0; LEN], "host destination");
}

/// Copies past a buffer's end, and device copies between buffers of
/// different lengths, fail as faults and enqueue nothing.
#[test]
fn copies_out_of_range_are_faults_and_enqueue_nothing() {
    let context = context(&ContextOptions::default());
    let stream = context.stream(Lane::Compute);
    let first = values(LEN, 11);
    let mut buffer = DeviceBuffer::<u64>::alloc(stream, LEN).unwrap();
    buffer.copy_in(stream, 0, &first).unwrap();
    let shorter = DeviceBuffer::<u64>::alloc(stream, LEN - 1).unwrap();
    let mut staging = Staging::new(&context, NonZeroUsize::new(4096).unwrap()).unwrap();
    let tail = values(2, 12);
    let mut host = [0; 2];

    let past_end = Violation::OutOfBounds {
        offset: (LEN - 1) * 8,
        len: 16,
        capacity: LEN * 8,
    };
    assert_eq!(violation(buffer.copy_in(stream, LEN - 1, &tail)), past_end);
    // Two stages, of which only the second runs past the end, so the
    // first would be copied if the range were checked stage by stage.
    assert_eq!(
        violation(buffer.copy_in_staged(stream, LEN - 600, &values(1000, 13), &mut staging)),
        Violation::OutOfBounds {
            offset: (LEN - 600) * 8,
            len: 8000,
            capacity: LEN * 8,
        }
    );
    assert_eq!(
        violation(buffer.copy_out(stream, LEN - 1, &mut host)),
        past_end
    );
    assert_eq!(
        violation(buffer.copy_in(stream, usize::MAX, &tail)),
        Violation::TooLarge {
            len: usize::MAX,
            element_bytes: 8,
        }
    );
    assert_eq!(
        violation(buffer.copy_from(stream, &shorter)),
        Violation::LengthMismatch {
            from: LEN - 1,
            to: LEN,
        }
    );
    assert_same(&read(&buffer, &context), &first, "buffer");
    assert_eq!(host, [0; 2], "host destination");
}

/// A buffer of no values holds no memory: copies of nothing at its start
/// succeed, even with poisoning on, and any other range is out of bounds.
/// Page-locked memory of no values is an empty slice.
#[test]
fn empty_buffers_hold_no_memory() {
    let context = context(&ContextOptions {
        debug_poison: true,
        ..ContextOptions::default()
    });
    let stream = context.stream(Lane::Compute);
    let mut empty = DeviceBuffer::<u64>::alloc(stream, 0).unwrap();
    let other = DeviceBuffer::<u64>::alloc(stream, 0).unwrap();
    let mut staging = Staging::new(&context, NonZeroUsize::new(4096).unwrap()).unwrap();
    empty.copy_in(stream, 0, &[]).unwrap();
    empty.copy_in_staged(stream, 0, &[], &mut staging).unwrap();
    empty.copy_out(stream, 0, &mut []).unwrap();
    empty.copy_from(stream, &other).unwrap();

    assert_eq!(
        violation(empty.copy_in(stream, 0, &[1])),
        Violation::OutOfBounds {
            offset: 0,
            len: 8,
            capacity: 0,
        }
    );
    let past_end = Violation::OutOfBounds {
        offset: 8,
        len: 0,
        capacity: 0,
    };
    assert_eq!(violation(empty.copy_out(stream, 1, &mut [])), past_end);
    assert_eq!(
        violation(empty.copy_in_staged(stream, 1, &[], &mut staging)),
        past_end
    );
    assert!(PinnedBuffer::<u64>::zeroed(&context, 0).unwrap().is_empty());
}

#[test]
fn debug_poison_fills_new_buffers() {
    let context = context(&ContextOptions {
        debug_poison: true,
        ..ContextOptions::default()
    });
    let stream = context.stream(Lane::Compute);
    let buffer = DeviceBuffer::<u8>::alloc(stream, 4099).unwrap();
    let mut host = vec![0; 4099];
    buffer.copy_out(stream, 0, &mut host).unwrap();
    assert!(host.iter().all(|&byte| byte == 0xA5));
}

/// The tally counts each completed host copy and its bytes, and no device
/// copy.
#[test]
fn transfers_count_completed_host_copies() {
    let context = context(&ContextOptions::default());
    let stream = context.stream(Lane::Transfer);
    assert_eq!(context.transfers(), TransferTally::default());
    let mut buffer = DeviceBuffer::<u64>::alloc(stream, 1000).unwrap();
    let mut copy = DeviceBuffer::<u64>::alloc(stream, 1000).unwrap();
    let mut staging = Staging::new(&context, NonZeroUsize::new(4096).unwrap()).unwrap();
    buffer.copy_in(stream, 0, &values(1000, 13)).unwrap();
    buffer
        .copy_in_staged(stream, 0, &values(700, 14), &mut staging)
        .unwrap();
    copy.copy_from(stream, &buffer).unwrap();
    copy.copy_out(stream, 0, &mut [0; 300]).unwrap();

    let tally = context.transfers();
    assert_eq!(tally.host_to_device.count, 2);
    assert_eq!(tally.host_to_device.bytes, 1700 * 8);
    assert_eq!(tally.device_to_host.count, 1);
    assert_eq!(tally.device_to_host.bytes, 300 * 8);
    assert!(!tally.host_to_device.wall.is_zero());
    assert!(!tally.device_to_host.wall.is_zero());
}

/// A fence keeps its context's driver state alive after the context drops,
/// and another thread can wait on it.
#[test]
fn a_fence_outlives_its_context_and_crosses_threads() {
    fn send_and_sync<T: Send + Sync>(value: T) -> T {
        value
    }
    let fence: Fence = {
        let context = context(&ContextOptions::default());
        let _busy = occupy(&context, Lane::Compute);
        send_and_sync(context.stream(Lane::Compute).record().unwrap())
    };
    thread::spawn(move || fence.wait()).join().unwrap().unwrap();
}
