use std::marker::PhantomData;

use jolt_kernels_derive::KernelSlots;

mod api {
    use super::PhantomData;

    pub trait WitnessPlane<F> {
        type Ref<'w>: Copy;
    }

    pub struct JoltPlane;

    impl WitnessPlane<u64> for JoltPlane {
        type Ref<'w> = u64;
    }

    pub type ProofSession = u64;
    pub type KernelError<F> = F;
    pub struct ProverInputs<'a, F, R>(pub F, pub PhantomData<&'a R>);

    pub trait SumcheckKernel<F, S> {
        type Relation;
    }

    pub type Kernel<F, S, R> = Box<dyn SumcheckKernel<F, S, Relation = R>>;

    pub trait PrepareKernel<F, R>
    where
        JoltPlane: WitnessPlane<F>,
    {
        fn prepare(
            &self,
            state: &mut ProofSession,
            witness: <JoltPlane as WitnessPlane<F>>::Ref<'_>,
            inputs: ProverInputs<'_, F, R>,
        ) -> Result<Kernel<F, ProofSession, R>, KernelError<F>>;
    }

    pub trait PrepareKernelWithPlane<F, R, P: WitnessPlane<F>, S> {
        fn prepare_with_plane(
            &self,
            state: &mut S,
            witness: P::Ref<'_>,
            inputs: ProverInputs<'_, F, R>,
        ) -> Result<Kernel<F, S, R>, KernelError<F>>;
    }
}

mod slots {
    pub use super::api::{PrepareKernel, PrepareKernelWithPlane};
}

use self::slots as reexported;
use api::{Kernel, PrepareKernel, PrepareKernelWithPlane, ProverInputs, WitnessPlane};

struct Relation;
struct Plane;
struct Slot;

impl WitnessPlane<u64> for Plane {
    type Ref<'w> = u8;
}

impl PrepareKernel<u64, Relation> for Slot {
    fn prepare(
        &self,
        state: &mut u64,
        witness: u64,
        inputs: ProverInputs<'_, u64, Relation>,
    ) -> Result<Kernel<u64, u64, Relation>, u64> {
        *state = witness;
        Err(inputs.0)
    }
}

impl PrepareKernelWithPlane<u64, Relation, Plane, u8> for Slot {
    fn prepare_with_plane(
        &self,
        state: &mut u8,
        witness: u8,
        inputs: ProverInputs<'_, u64, Relation>,
    ) -> Result<Kernel<u64, u8, Relation>, u64> {
        *state = witness;
        Err(inputs.0)
    }
}

#[derive(KernelSlots)]
#[kernel_slots(crate = "crate::api")]
struct Registry {
    default: Box<dyn reexported::PrepareKernel<u64, Relation>>,
    explicit: Box<dyn reexported::PrepareKernelWithPlane<u64, Relation, Plane, u8>>,
}

#[test]
fn qualified_slots_delegate_with_the_configured_kernel_api() {
    let registry = Registry {
        default: Box::new(Slot),
        explicit: Box::new(Slot),
    };
    let mut session = 0;
    let result = registry.prepare(&mut session, 3, ProverInputs(5, PhantomData));
    assert_eq!(session, 3);
    assert!(matches!(result, Err(5)));

    let mut state = 0;
    let result = registry.prepare_with_plane(&mut state, 7, ProverInputs(11, PhantomData));
    assert_eq!(state, 7);
    assert!(matches!(result, Err(11)));
}
