use std::mem::ManuallyDrop;

use jolt_cuda::{
    kernels, Context, ContextOptions, CudaError, DeviceBuffer, ErrorClass, Grid, Lane, Module,
    PinnedBuffer, Violation,
};

use super::support::device;
use crate::abi::{MappedWord, PublishParams, TestKernels};

const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/runtime.fatbin"));

#[test]
fn missing_symbol_fails_during_setup() {
    kernels! {
        pub struct Missing {
            /// Never launched.
            fn absent();
        }
    }
    let context = Context::new(&device(), &ContextOptions::default()).unwrap();
    // SAFETY: this is the nvcc test fatbin and the requested symbol is absent.
    let result = unsafe { Module::load::<Missing>(&context, IMAGE) };
    let error = result.err().unwrap();
    assert_eq!(error.class(), ErrorClass::Setup);
    assert!(matches!(error, CudaError::KernelLookup { name, .. } if name == "absent"));
}

#[test]
fn an_empty_image_is_unavailable() {
    let context = Context::new(&device(), &ContextOptions::default()).unwrap();
    // SAFETY: an empty image never reaches the driver.
    let result = unsafe { Module::load::<TestKernels>(&context, &[]) };
    let error = result.err().unwrap();
    assert_eq!(error.class(), ErrorClass::Unavailable);
    assert!(matches!(error, CudaError::NoDeviceCode));
}

#[test]
fn a_launch_on_another_context_is_a_fault() {
    let device = device();
    let context = Context::new(&device, &ContextOptions::default()).unwrap();
    let other = Context::new(&device, &ContextOptions::default()).unwrap();
    // SAFETY: nvcc checked the definitions against the generated test header.
    let kernels: TestKernels = unsafe { Module::load(&context, IMAGE) }.unwrap();
    // SAFETY: empty has no parameters or memory accesses.
    let launched = unsafe {
        kernels
            .empty
            .launch(other.stream(Lane::Compute), Grid::new(1, 1))
    };
    let error = launched.err().unwrap();
    assert_eq!(error.class(), ErrorClass::Fault);
    assert!(matches!(
        error,
        CudaError::Contract {
            violation: Violation::OtherContext,
            ..
        }
    ));
}

/// The driver unloads a module only after its queued and running kernels,
/// which `Module`'s drop relies on and NVIDIA does not document.
#[test]
fn unloading_waits_for_queued_kernels() {
    let context = Context::new(&device(), &ContextOptions::default()).unwrap();
    // SAFETY: nvcc checked the definitions against the generated test header.
    let kernels: TestKernels = unsafe { Module::load(&context, IMAGE) }.unwrap();
    let compute = context.stream(Lane::Compute);
    let mut input = DeviceBuffer::alloc(compute, 2).unwrap();
    input.copy_in(compute, 0, &[7, 42]).unwrap();
    // Leak on a failed wait: a kernel might still write to its word.
    let mut host = ManuallyDrop::new(PinnedBuffer::<u32>::zeroed(&context, 2).unwrap());
    let running = host.as_mut_ptr();
    // SAFETY: the buffer holds two words.
    let queued = unsafe { running.add(1) };
    let publish = |index: u32, delay: u32, word: *mut u32| {
        // SAFETY: one thread reads one of the two input words. cuMemHostAlloc
        // with flags 0 gives the same address on host and device under UVA.
        // The words stay allocated until the lane has been waited for, and
        // the host leaves them alone until the unload returns. Only if the
        // unload does not wait, which this test exists to catch, do the
        // volatile reads below overlap a kernel's write.
        unsafe {
            kernels.publish.launch(
                compute,
                Grid::new(1, 1),
                &input,
                MappedWord(word),
                PublishParams { index, delay },
            )
        }
    };
    publish(1, 250_000_000, running).unwrap();
    publish(0, 250_000_000, queued).unwrap();
    drop(kernels);
    // SAFETY: both words are allocated. A volatile read of an address
    // tolerates the write of a kernel the unload did not wait for.
    let published = unsafe { (running.read_volatile(), queued.read_volatile()) };
    compute.synchronize().unwrap();
    assert_eq!(published, (42, 7));
    drop(ManuallyDrop::into_inner(host));
}

#[test]
fn fence_wait_observes_a_mapped_write() {
    let context = Context::new(&device(), &ContextOptions::default()).unwrap();
    // SAFETY: nvcc checked the definitions against the generated test header.
    let kernels: TestKernels = unsafe { Module::load(&context, IMAGE) }.unwrap();
    let compute = context.stream(Lane::Compute);
    let transfer = context.stream(Lane::Transfer);
    let mut input = DeviceBuffer::alloc(transfer, 2).unwrap();
    input.copy_in(transfer, 0, &[0, 42]).unwrap();
    // Leak on a failed wait: the kernel might still write to the word.
    let mut host = ManuallyDrop::new(PinnedBuffer::zeroed(&context, 1).unwrap());
    let word = host.as_mut_ptr();
    let launch = |input: &DeviceBuffer<u32>| {
        // SAFETY: one thread reads the second of two words. cuMemHostAlloc
        // with flags 0 gives the same address on host and device under UVA.
        // No host access or free until the recorded event completes.
        unsafe {
            kernels.publish.launch(
                compute,
                Grid::new(1, 1),
                input,
                MappedWord(word),
                PublishParams {
                    index: 1,
                    delay: 5_000_000,
                },
            )
        }
    };
    assert!(matches!(
        launch(&input),
        Err(CudaError::Contract {
            violation: Violation::WrongLane { .. },
            ..
        })
    ));
    input.hand_to(Lane::Compute).unwrap();
    launch(&input).unwrap();
    compute.record().unwrap().wait().unwrap();
    assert_eq!(&*ManuallyDrop::into_inner(host), &[42]);
}
