use jolt_cuda::{kernels, CudaField, DevicePtr, DevicePtrMut};

kernels! {
    pub struct RegistersKernels<F: CudaField> {
        /// One block of whole warps per low index. rows holds live complete rows,
        /// eq holds high weights, and out holds gridDim.x elements.
        fn registers_q(rows: DevicePtr<u8>, live: u64, eq: DevicePtr<F>, high: u32, gamma: F, gamma_sq: F, out: DevicePtrMut<F>);
        /// One block of whole warps per high index. rows holds live complete rows,
        /// eq holds width weights, and out holds three elements per block.
        fn registers_fold(rows: DevicePtr<u8>, live: u64, eq: DevicePtr<F>, width: u32, out: DevicePtrMut<F>);
    }
}
