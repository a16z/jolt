#![expect(clippy::unwrap_used, reason = "tests may panic on assertion failures")]

#[cfg(target_os = "macos")]
mod support;

use jolt_metal::runtime::Device;
use jolt_metal::{ErrorClass, MetalError};

#[cfg(not(target_os = "macos"))]
#[test]
fn device_is_unavailable_off_macos() {
    let error = Device::system_default().err().unwrap();
    assert!(matches!(error, MetalError::Unavailable { .. }), "{error}");
    assert_eq!(error.class(), ErrorClass::Unavailable);
}

#[cfg(target_os = "macos")]
mod gpu {
    use std::mem::MaybeUninit;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use jolt_metal::runtime::{
        host_name, Batch, Binding, BufferHeap, DeviceBuffer, Grid, LibrarySpec, Pipeline,
        ShaderLibrary, TimestampSampling,
    };
    use jolt_metal::CapacityLimit;

    use super::support::{gpu, SplitMix64};
    use super::*;

    const RUNTIME_METAL: &str = include_str!("shaders/runtime.metal");
    const VEC_ADD: &str = "jolt_test_vec_add";
    const FILL_BYTES: &str = "jolt_test_fill_bytes";

    fn runtime_library(device: &Device) -> ShaderLibrary {
        let spec = LibrarySpec::new()
            .source("runtime.metal", RUNTIME_METAL)
            .instantiate::<u32>(VEC_ADD)
            .instantiate::<u64>(VEC_ADD)
            .kernel(FILL_BYTES);
        ShaderLibrary::compile(device, &spec).unwrap()
    }

    fn setup_error(device: &Device, spec: &LibrarySpec) -> MetalError {
        let error = ShaderLibrary::compile(device, spec).err().unwrap();
        assert_eq!(error.class(), ErrorClass::Setup, "{error}");
        error
    }

    fn fault(result: Result<(), MetalError>) -> MetalError {
        let error = result.unwrap_err();
        assert_eq!(error.class(), ErrorClass::Fault, "{error}");
        error
    }

    fn group(pipeline: &Pipeline) -> usize {
        (pipeline.thread_execution_width() * 8).min(pipeline.max_total_threads_per_threadgroup())
    }

    /// `2^20 + 3` elements: not a multiple of any threadgroup size, so the
    /// partial last threadgroup is exercised.
    const LEN: usize = (1 << 20) + 3;

    #[test]
    fn boolean_specializations_preserve_distinct_entry_points() {
        let (_gpu, device) = gpu("boolean_specializations_preserve_distinct_entry_points");
        let spec = LibrarySpec::new()
            .source("runtime.metal", RUNTIME_METAL)
            .instantiate_with_bool::<u32>("jolt_test_bool", "double", false)
            .instantiate_with_bool::<u32>("jolt_test_bool", "increment", true);
        let library = ShaderLibrary::compile(&device, &spec).unwrap();
        let input = DeviceBuffer::from_slice(&device, &[3u32, 10, 20]).unwrap();
        for (name, expected) in [("double", [6u32, 20, 40]), ("increment", [4, 11, 21])] {
            let pipeline = library.pipeline(&host_name::<u32>(name)).unwrap();
            let mut output = DeviceBuffer::<u32>::zeroed(&device, expected.len()).unwrap();
            let mut batch = Batch::new(&device).unwrap();
            // SAFETY: both arguments contain three u32s; each lane accesses
            // only its own index in this three-thread dispatch.
            unsafe {
                batch.dispatch_unchecked(
                    pipeline,
                    &[Binding::buffer(&input), Binding::buffer(&output)],
                    Grid::linear(expected.len(), group(pipeline)),
                )
            }
            .unwrap();
            let _ = batch.commit_and_wait().unwrap();
            assert_eq!(output.read().unwrap(), expected);
        }
    }

    #[test]
    fn vec_add_matches_wrapping_add_for_every_instance() {
        let (_gpu, device) = gpu("vec_add_matches_wrapping_add_for_every_instance");
        assert!(device.limits().apple_family >= 7);
        let library = runtime_library(&device);

        let mut words = SplitMix64(0x6a6f_6c74_6d65_7461);
        let mut a: Vec<u64> = words.by_ref().take(LEN).collect();
        let b: Vec<u64> = words.by_ref().take(LEN).collect();
        a[0] = u64::MAX;
        a[1] = u64::from(u32::MAX);
        let a32: Vec<u32> = a.iter().map(|&x| x as u32).collect();
        let b32: Vec<u32> = b.iter().map(|&x| x as u32).collect();

        let pipeline64 = library.pipeline(&host_name::<u64>(VEC_ADD)).unwrap();
        let pipeline32 = library.pipeline(&host_name::<u32>(VEC_ADD)).unwrap();
        let mut a_dev = DeviceBuffer::<std::mem::MaybeUninit<u64>>::uninit(&device, LEN).unwrap();
        for (slot, value) in a_dev.write_uninit().unwrap().iter_mut().zip(&a) {
            let _ = slot.write(*value);
        }
        // SAFETY: the loop fills exactly LEN padding-free u64 elements.
        let a_dev = unsafe { a_dev.assume_init() }.unwrap();
        let b_dev = DeviceBuffer::from_slice(&device, &b).unwrap();
        let (a32_dev, b32_dev) = (
            DeviceBuffer::from_slice(&device, &a32).unwrap(),
            DeviceBuffer::from_slice(&device, &b32).unwrap(),
        );
        let mut out = DeviceBuffer::<MaybeUninit<u64>>::uninit_private(&device, LEN).unwrap();
        assert!(matches!(
            out.write_uninit(),
            Err(MetalError::InvalidReadback { .. })
        ));
        let mut out32 = DeviceBuffer::<u32>::zeroed(&device, LEN).unwrap();

        let timestamped =
            Batch::with_timestamps(&device, 2, TimestampSampling::EncoderBoundary).unwrap();
        let supported = timestamped.is_some();
        let mut batch = timestamped.unwrap_or_else(|| Batch::new(&device).unwrap());
        let bindings = [
            Binding::buffer(&a_dev),
            Binding::buffer(&b_dev),
            Binding::buffer(&out),
        ];
        // SAFETY: every lane accesses its same in-bounds index in LEN-element buffers.
        unsafe {
            batch.dispatch_unchecked(pipeline64, &bindings, Grid::linear(LEN, group(pipeline64)))
        }
        .unwrap();
        let bindings32 = [
            Binding::buffer(&a32_dev),
            Binding::buffer(&b32_dev),
            Binding::buffer(&out32),
        ];
        // SAFETY: every lane accesses its same in-bounds index in LEN-element buffers.
        unsafe {
            batch.dispatch_unchecked(
                pipeline32,
                &bindings32,
                Grid::linear(LEN, group(pipeline32)),
            )
        }
        .unwrap();
        let timings = batch.commit_and_wait_profiled().unwrap();
        assert_eq!(timings.dispatch_timestamps.is_some(), supported);
        if let Some(samples) = timings.dispatch_timestamps {
            assert_eq!(samples.len(), 2);
            assert_eq!(&*samples[0].pipeline, pipeline64.name());
            assert_eq!(&*samples[1].pipeline, pipeline32.name());
            assert!(samples[0].start <= samples[0].end);
            assert_ne!(samples[0].end, u64::MAX);
            assert_ne!(samples[1].end, u64::MAX);
            assert!(samples[1].start < samples[1].end);
        }
        // SAFETY: vec_add completed and wrote every logical u64 output once.
        let mut private_out = unsafe { out.assume_init() }.unwrap();
        assert!(matches!(
            private_out.read(),
            Err(MetalError::InvalidReadback { .. })
        ));
        let out = DeviceBuffer::<MaybeUninit<u64>>::uninit(&device, LEN).unwrap();
        let mut batch = Batch::new(&device).unwrap();
        let odd_bytes = DeviceBuffer::from_slice(&device, &[1u8]).unwrap();
        let odd_output = DeviceBuffer::<MaybeUninit<u8>>::uninit(&device, 1).unwrap();
        assert!(matches!(
            batch.copy_buffer(&odd_bytes, &odd_output),
            Err(MetalError::InvalidBatch { .. })
        ));
        let short = DeviceBuffer::<MaybeUninit<u64>>::uninit(&device, LEN - 1).unwrap();
        assert!(matches!(
            batch.copy_buffer(&private_out, &short),
            Err(MetalError::InvalidBatch { .. })
        ));
        batch.copy_buffer(&private_out, &out).unwrap();
        // SAFETY: all LEN lanes use the same initialized inputs and output as
        // above. This also exercises reopening compute after a tracked blit.
        unsafe {
            batch.dispatch_unchecked(
                pipeline32,
                &bindings32,
                Grid::linear(LEN, group(pipeline32)),
            )
        }
        .unwrap();
        let _ = batch.commit_and_wait().unwrap();
        // SAFETY: the successful full-prefix copy initialized every u64.
        let mut out = unsafe { out.assume_init() }.unwrap();

        let expected: Vec<u64> = a.iter().zip(&b).map(|(x, y)| x.wrapping_add(*y)).collect();
        let expected32: Vec<u32> = a32
            .iter()
            .zip(&b32)
            .map(|(x, y)| x.wrapping_add(*y))
            .collect();
        let actual = std::thread::spawn(move || out.read().unwrap().to_vec())
            .join()
            .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(out32.read().unwrap(), expected32);

        let capacity = private_out.allocation_bytes();
        for len in [LEN / 2, 0, LEN] {
            let mut pending = private_out.recycle_uninit(len).unwrap();
            assert_eq!(pending.len(), len);
            assert_eq!(pending.allocation_bytes(), capacity);
            assert!(matches!(
                pending.write_uninit(),
                Err(MetalError::InvalidReadback { .. })
            ));
            let (input, expected) = if len == LEN {
                (&b_dev, &b)
            } else {
                (&a_dev, &a)
            };
            let mut batch = Batch::new(&device).unwrap();
            // SAFETY: len never exceeds either input or the logical output;
            // vec_add writes each active element, including after regrowth.
            unsafe {
                batch.dispatch_unchecked(
                    pipeline64,
                    &[
                        Binding::buffer(input),
                        Binding::buffer(input),
                        Binding::buffer(&pending),
                    ],
                    Grid::linear(len, group(pipeline64)),
                )
            }
            .unwrap();
            let _ = batch.commit_and_wait().unwrap();
            // SAFETY: all logical elements were written; len zero is vacuous.
            private_out = unsafe { pending.assume_init() }.unwrap();
            let readback = DeviceBuffer::<MaybeUninit<u64>>::uninit(&device, len).unwrap();
            let mut batch = Batch::new(&device).unwrap();
            batch.copy_buffer(&private_out, &readback).unwrap();
            let _ = batch.commit_and_wait().unwrap();
            // SAFETY: the completed copy covers exactly the logical prefix.
            let mut readback = unsafe { readback.assume_init() }.unwrap();
            let expected: Vec<u64> = expected[..len].iter().map(|x| x.wrapping_add(*x)).collect();
            assert_eq!(readback.read().unwrap(), expected);
        }
        let too_large = capacity / std::mem::size_of::<u64>() + 1;
        assert!(matches!(
            private_out.recycle_uninit(too_large),
            Err(MetalError::InvalidReadback { .. })
        ));
    }

    #[test]
    fn a_view_adds_like_a_copy_whether_or_not_it_is_whole_pages() {
        let (_gpu, device) = gpu("a_view_adds_like_a_copy_whether_or_not_it_is_whole_pages");
        let library = runtime_library(&device);
        let pipeline = library.pipeline(&host_name::<u64>(VEC_ADD)).unwrap();
        const PAGE_WORDS: usize = (16 << 10) / 8;
        let words: Vec<u64> = SplitMix64(0x7669_6577).take(4 * PAGE_WORDS).collect();
        let to_page = (words.as_ptr() as usize).wrapping_neg() % (16 << 10) / 8;
        // Two whole pages, then the same length starting one word later.
        for first in [to_page, to_page + 1] {
            let a = &words[first..first + 2 * PAGE_WORDS];
            let b = DeviceBuffer::from_slice(&device, a).unwrap();
            let out = DeviceBuffer::<MaybeUninit<u64>>::uninit(&device, a.len()).unwrap();
            let add = |view: &DeviceBuffer<u64>| {
                let mut batch = Batch::new(&device).unwrap();
                let bindings = [
                    Binding::buffer(view),
                    Binding::buffer(&b),
                    Binding::buffer(&out),
                ];
                // SAFETY: every lane accesses its own in-bounds index.
                unsafe {
                    batch.dispatch_unchecked(
                        pipeline,
                        &bindings,
                        Grid::linear(a.len(), group(pipeline)),
                    )
                }
                .unwrap();
                let _ = batch.commit_and_wait().unwrap();
            };
            // SAFETY: vec_add reads its first two arguments and writes the third.
            unsafe { DeviceBuffer::with_view(&device, a, add) }.unwrap();
            // SAFETY: vec_add completed and wrote every output once.
            let mut out = unsafe { out.assume_init() }.unwrap();
            let expected: Vec<u64> = a.iter().map(|x| x.wrapping_add(*x)).collect();
            assert_eq!(out.read().unwrap(), expected, "first word {first}");
        }
    }

    #[test]
    fn heap_preserves_live_buffers_and_reclaims_different_sizes() {
        let (_gpu, device) = gpu("heap_preserves_live_buffers_and_reclaims_different_sizes");
        let library = runtime_library(&device);
        let pipeline = library.pipeline(FILL_BYTES).unwrap();
        let heap = Arc::new(BufferHeap::new(&device, 1 << 20).unwrap());
        let weak = Arc::downgrade(&heap);
        let mut previous: Option<(DeviceBuffer<u8>, u8)> = None;
        for (index, len) in [300_003, 100_001, 200_007, 400_009, 100_003]
            .into_iter()
            .enumerate()
        {
            let output =
                DeviceBuffer::<MaybeUninit<u8>>::uninit_in(&device, len, Some(&heap)).unwrap();
            assert!(output.heap().is_some());
            let value = 31 + index as u8;
            let mut batch = Batch::new(&device).unwrap();
            // SAFETY: fill_bytes writes every byte of the distinct output;
            // the preceding allocation remains live throughout this dispatch.
            unsafe {
                batch.dispatch_unchecked(
                    pipeline,
                    &[Binding::buffer(&output), Binding::value(&value)],
                    Grid::linear(len, group(pipeline)),
                )
            }
            .unwrap();
            let _ = batch.commit_and_wait().unwrap();
            if let Some((old, old_value)) = &mut previous {
                assert!(old.read().unwrap().iter().all(|byte| byte == old_value));
            }
            // SAFETY: the successful full-prefix fill initialized every u8.
            let mut output = unsafe { output.assume_init() }.unwrap();
            assert!(output.read().unwrap().iter().all(|byte| *byte == value));
            previous = Some((output, value));
        }
        let fallback =
            DeviceBuffer::<MaybeUninit<u8>>::uninit_in(&device, 2 << 20, Some(&heap)).unwrap();
        assert!(fallback.heap().is_none());
        let held =
            DeviceBuffer::<MaybeUninit<u8>>::uninit_in(&device, 700_000, Some(&heap)).unwrap();
        assert!(held.heap().is_some());
        let exhausted =
            DeviceBuffer::<MaybeUninit<u8>>::uninit_in(&device, 700_000, Some(&heap)).unwrap();
        assert!(exhausted.heap().is_none());
        drop(held);
        let reclaimed =
            DeviceBuffer::<MaybeUninit<u8>>::uninit_in(&device, 700_000, Some(&heap)).unwrap();
        assert!(reclaimed.heap().is_some());
        drop(reclaimed);
        drop(heap);
        assert!(weak.upgrade().is_some());
        let (buffer, _) = previous.take().unwrap();
        let len = buffer.len() / 2;
        let mut pending = buffer.recycle_uninit(len).unwrap();
        for byte in pending.write_uninit().unwrap() {
            let _ = byte.write(113);
        }
        // SAFETY: the exclusive host initialization filled the logical prefix.
        let mut initialized = unsafe { pending.assume_init() }.unwrap();
        assert!(initialized.read().unwrap().iter().all(|byte| *byte == 113));
        drop(initialized);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn dispatches_in_a_batch_run_in_order() {
        let (_gpu, device) = gpu("dispatches_in_a_batch_run_in_order");
        let library = runtime_library(&device);
        let pipeline = library.pipeline(&host_name::<u32>(VEC_ADD)).unwrap();
        let a: Vec<u32> = SplitMix64(7).take(LEN).map(|x| x as u32).collect();
        let a_dev = DeviceBuffer::from_slice(&device, &a).unwrap();
        let sum = DeviceBuffer::<u32>::zeroed(&device, LEN).unwrap();
        let mut triple = DeviceBuffer::<u32>::zeroed(&device, LEN).unwrap();

        let grid = Grid::linear(LEN, group(pipeline));
        let mut batch = Batch::new(&device).unwrap();
        let first = [
            Binding::buffer(&a_dev),
            Binding::buffer(&a_dev),
            Binding::buffer(&sum),
        ];
        // SAFETY: both dispatches access only their same in-bounds lane in
        // LEN-element buffers, and serial dispatch order synchronizes them.
        unsafe { batch.dispatch_unchecked(pipeline, &first, grid) }.unwrap();
        let second = [
            Binding::buffer(&sum),
            Binding::buffer(&a_dev),
            Binding::buffer(&triple),
        ];
        // SAFETY: justified with the preceding dispatch.
        unsafe { batch.dispatch_unchecked(pipeline, &second, grid) }.unwrap();
        let submitted = Instant::now();
        let gpu_time = batch.commit_and_wait().unwrap();
        let wall_time = submitted.elapsed();

        let expected: Vec<u32> = a.iter().map(|x| x.wrapping_mul(3)).collect();
        assert_eq!(triple.read().unwrap(), expected);
        // GPU time is measured inside the host's wait for the batch.
        assert!(
            Duration::ZERO < gpu_time && gpu_time <= wall_time,
            "gpu {gpu_time:?}, wall {wall_time:?}"
        );

        const DISPATCHES: usize = 264;
        // Reuse three scratch buffers across dependent four-stage waves.
        // SOURCE(w+1) must wait for DOT(w) to finish reading source scratch,
        // but has no data dependency on INVERSE(w) or COMBINE(w). These 66
        // four-stage waves permit independent work across encoders.
        let inverse = DeviceBuffer::<u32>::zeroed(&device, LEN).unwrap();
        let mut accumulated = DeviceBuffer::<u32>::zeroed(&device, LEN).unwrap();
        let Some(mut batch) =
            Batch::with_timestamps(&device, DISPATCHES, TimestampSampling::EncoderBoundary)
                .unwrap()
        else {
            return;
        };
        for _ in 0..DISPATCHES / 4 {
            // SOURCE = 2*a, DOT = 3*a, INVERSE = 4*a, COMBINE += INVERSE.
            // Dispatch indices modulo four identify these stages in errors.
            for (left, right, output) in [
                (&a_dev, &a_dev, &sum),
                (&sum, &a_dev, &triple),
                (&triple, &a_dev, &inverse),
                (&inverse, &accumulated, &accumulated),
            ] {
                let bindings = [
                    Binding::buffer(left),
                    Binding::buffer(right),
                    Binding::buffer(output),
                ];
                // SAFETY: all accesses use their same in-bounds lane. The
                // final stage reads/writes its own accumulated lane, with no
                // cross-lane aliasing. Tracked buffers enforce DAG edges.
                unsafe { batch.dispatch_unchecked(pipeline, &bindings, grid) }.unwrap();
            }
        }
        let timings = batch.commit_and_wait_profiled();
        let expected: Vec<u32> = a
            .iter()
            .map(|x| x.wrapping_mul(u32::try_from(DISPATCHES).unwrap()))
            .collect();
        assert_eq!(accumulated.read().unwrap(), expected);
        let samples = timings.unwrap().dispatch_timestamps.unwrap();
        assert_eq!(samples.len(), DISPATCHES);
        for sample in &samples {
            assert_eq!(&*sample.pipeline, pipeline.name());
            assert!(sample.start <= sample.end);
            assert_ne!(sample.end, u64::MAX);
        }
    }

    #[test]
    fn invalid_dispatches_are_faults_that_leave_the_batch_usable() {
        let (_gpu, device) = gpu("invalid_dispatches_are_faults_that_leave_the_batch_usable");
        let library = runtime_library(&device);
        let pipeline = library.pipeline(&host_name::<u32>(VEC_ADD)).unwrap();
        let max_group = pipeline.max_total_threads_per_threadgroup();
        let ones = DeviceBuffer::from_slice(&device, &[1u32; 64]).unwrap();
        let wide = DeviceBuffer::from_slice(&device, &[1u64; 64]).unwrap();
        let mut out = DeviceBuffer::<u32>::zeroed(&device, 64).unwrap();
        let grid = Grid::linear(64, 64);

        let mut batch = Batch::new(&device).unwrap();
        let rejected = [
            (
                vec![Binding::buffer(&ones), Binding::buffer(&out)],
                grid,
                "buffer arguments",
            ),
            (
                vec![
                    Binding::buffer(&ones),
                    Binding::buffer(&wide),
                    Binding::buffer(&out),
                ],
                grid,
                "expects 4-byte data",
            ),
            (
                vec![
                    Binding::buffer(&ones),
                    Binding::value(&1u32),
                    Binding::buffer(&out),
                ],
                Grid::linear(64, 0),
                "threadgroup size 0",
            ),
            (
                vec![
                    Binding::buffer(&ones),
                    Binding::buffer(&ones),
                    Binding::buffer(&out),
                ],
                Grid::linear(64, max_group + 1),
                "outside 1..=",
            ),
            (
                vec![
                    Binding::buffer(&ones),
                    Binding::buffer(&ones),
                    Binding::buffer(&out),
                ],
                Grid::linear(1 << 32, 64),
                "32-bit thread position",
            ),
        ];
        for (bindings, grid, reason) in &rejected {
            // SAFETY: none of these rejected calls reaches shader execution;
            // the valid-shape cases bind 64-element buffers for 64 lanes.
            let error = fault(unsafe { batch.dispatch_unchecked(pipeline, bindings, *grid) });
            assert!(
                matches!(&error, MetalError::InvalidDispatch { .. })
                    && error.to_string().contains(reason),
                "expected `{reason}`, got: {error}"
            );
        }
        let error = library.pipeline("jolt_test_vec_add").err().unwrap();
        assert!(matches!(error, MetalError::UnknownPipeline { .. }));
        assert_eq!(error.class(), ErrorClass::Fault);

        let valid = [
            Binding::buffer(&ones),
            Binding::buffer(&ones),
            Binding::buffer(&out),
        ];
        // SAFETY: every lane accesses its same in-bounds index in 64-element buffers.
        unsafe { batch.dispatch_unchecked(pipeline, &valid, grid) }.unwrap();
        let _ = batch.commit_and_wait().unwrap();
        assert_eq!(out.read().unwrap(), [2u32; 64]);
    }

    /// Invariant 6: an invalid bit pattern written by a kernel is caught on
    /// read-back, not handed to the caller.
    #[test]
    fn invalid_readback_is_a_fault() {
        let (_gpu, device) = gpu("invalid_readback_is_a_fault");
        let library = runtime_library(&device);
        let pipeline = library.pipeline(FILL_BYTES).unwrap();
        let mut flags = DeviceBuffer::<bool>::zeroed(&device, 100).unwrap();
        assert_eq!(flags.read().unwrap(), [false; 100]);

        for (value, valid) in [(1u8, true), (2u8, false)] {
            let mut batch = Batch::new(&device).unwrap();
            let bindings = [Binding::buffer(&flags), Binding::value(&value)];
            // SAFETY: every lane writes its same in-bounds byte in `flags`.
            unsafe { batch.dispatch_unchecked(pipeline, &bindings, Grid::linear(100, 32)) }
                .unwrap();
            let _ = batch.commit_and_wait().unwrap();
            match flags.read() {
                Ok(read) => assert!(valid && read == [true; 100]),
                Err(error) => {
                    assert!(!valid);
                    assert_eq!(error.class(), ErrorClass::Fault);
                    assert!(error.to_string().contains("element 0"), "{error}");
                }
            }
        }
    }

    #[test]
    fn library_failures_are_setup_errors() {
        let (_gpu, device) = gpu("library_failures_are_setup_errors");
        let with = |source: &str| LibrarySpec::new().source("case.metal", source);
        let header = "#include <metal_stdlib>\nusing namespace metal;\n";

        let error = setup_error(&device, &with("kernel void k( {").kernel("k"));
        assert!(
            matches!(error, MetalError::ShaderCompile { ref log } if log.contains("case.metal"))
        );

        let needs_wide = format!(
            "{header}template <typename T> kernel void wide(device T* out [[buffer(0)]]) {{ \
             static_assert(sizeof(T) == 8, \"needs a 64-bit type\"); out[0] = 0; }}"
        );
        let error = setup_error(&device, &with(&needs_wide).instantiate::<u32>("wide"));
        assert!(
            matches!(error, MetalError::ShaderCompile { ref log } if log.contains("needs a 64-bit type"))
        );
        let _ =
            ShaderLibrary::compile(&device, &with(&needs_wide).instantiate::<u64>("wide")).unwrap();

        let error = setup_error(&device, &with(RUNTIME_METAL).kernel("missing"));
        assert!(matches!(error, MetalError::Pipeline { .. }), "{error}");

        let gap = format!(
            "{header}kernel void gap(device uint* a [[buffer(0)]], device uint* b [[buffer(2)]]) \
             {{ a[0] = b[0]; }}"
        );
        let error = setup_error(&device, &with(&gap).kernel("gap"));
        assert!(error.to_string().contains("contiguous"), "{error}");

        let scratch = format!(
            "{header}kernel void scratch(device uint* out [[buffer(0)]], \
             threadgroup uint* tmp [[threadgroup(0)]]) {{ tmp[0] = 1; out[0] = tmp[0]; }}"
        );
        let error = setup_error(&device, &with(&scratch).kernel("scratch"));
        assert!(error.to_string().contains("not a buffer"), "{error}");
    }

    #[test]
    fn oversized_buffers_are_refused_before_allocation() {
        let (_gpu, device) = gpu("oversized_buffers_are_refused_before_allocation");
        let limits = device.limits();
        let cases = [
            (
                DeviceBuffer::<u32>::zeroed(&device, limits.max_buffer_length / 4 + 1).err(),
                CapacityLimit::MaxBufferLength,
            ),
            (
                DeviceBuffer::<u64>::zeroed(&device, usize::MAX).err(),
                CapacityLimit::AddressSpace,
            ),
        ];
        for (error, expected) in cases {
            let error = error.unwrap();
            assert_eq!(error.class(), ErrorClass::Capacity);
            assert!(
                matches!(error, MetalError::CapacityExceeded { limit, .. } if limit == expected),
                "{error}"
            );
        }
    }

    #[test]
    fn zero_sized_elements_are_rejected_at_construction() {
        let (_gpu, device) = gpu("zero_sized_elements_are_rejected_at_construction");
        for len in [0, 3] {
            let values = vec![(); len];
            for error in [
                DeviceBuffer::<()>::zeroed(&device, len).err().unwrap(),
                DeviceBuffer::from_slice(&device, &values).err().unwrap(),
            ] {
                assert!(matches!(error, MetalError::ZeroSizedElement));
                assert_eq!(error.class(), ErrorClass::Fault);
            }
        }
    }

    #[test]
    fn truncation_preserves_values_and_cannot_expose_retired_elements() {
        let (_gpu, device) = gpu("truncation_preserves_values_and_cannot_expose_retired_elements");
        let mut buffer = DeviceBuffer::from_slice(&device, &[3u32, 5, 7]).unwrap();
        let capacity = buffer.allocation_bytes();
        buffer.truncate(2).unwrap();
        assert_eq!(buffer.read().unwrap(), [3, 5]);
        buffer.truncate(3).unwrap();
        assert_eq!(buffer.read().unwrap(), [3, 5]);
        buffer.truncate(0).unwrap();
        assert_eq!(buffer.read().unwrap(), []);
        assert_eq!(buffer.allocation_bytes(), capacity);
    }

    #[test]
    fn empty_buffers_and_grids_are_no_ops() {
        let (_gpu, device) = gpu("empty_buffers_and_grids_are_no_ops");
        let library = runtime_library(&device);
        let pipeline = library.pipeline(&host_name::<u32>(VEC_ADD)).unwrap();
        let empty = DeviceBuffer::<u32>::from_slice(&device, &[]).unwrap();
        let mut out = DeviceBuffer::<u32>::zeroed(&device, 0).unwrap();
        assert!(out.is_empty());

        let mut batch = Batch::new(&device).unwrap();
        let bindings = [
            Binding::buffer(&empty),
            Binding::buffer(&empty),
            Binding::buffer(&out),
        ];
        // SAFETY: the zero-thread grid executes no memory access.
        unsafe { batch.dispatch_unchecked(pipeline, &bindings, Grid::linear(0, 1)) }.unwrap();
        let _ = batch.commit_and_wait().unwrap();
        assert_eq!(out.read().unwrap(), [0u32; 0]);
        // A batch dropped without committing runs nothing and must not raise.
        drop(Batch::new(&device).unwrap());
    }
}
