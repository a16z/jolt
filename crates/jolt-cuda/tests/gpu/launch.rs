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
