use jolt_cuda::{kernels, CudaField, DevicePtr, DevicePtrMut};

kernels! {
    pub struct RegistersKernels<F: CudaField> {
        /// Cover tiles * 2^log_width partials. rows holds live complete rows,
        /// eq holds tiles * tile_rows weights, and log_width is below 32.
        fn registers_q(rows: DevicePtr<u8>, live: u64, eq: DevicePtr<F>, log_width: u32, tiles: u32, tile_rows: u32, gamma: F, gamma_sq: F, partials: DevicePtrMut<F>);
        /// Cover width columns. Reduce tiles * width partials into the first tile.
        fn registers_q_reduce(width: u32, tiles: u32, partials: DevicePtrMut<F>);
        /// One block of whole warps per high index. rows holds live complete rows,
        /// eq holds width weights, and out holds three elements per block.
        fn registers_fold(rows: DevicePtr<u8>, live: u64, eq: DevicePtr<F>, width: u32, out: DevicePtrMut<F>);
    }
}

kernels! {
    pub struct ShiftKernels<F: CudaField> {
        /// Cover tiles * 2^log_width indices with four partials each. Rows holds
        /// live complete rows, suffix holds four weights per high index, and
        /// there are tiles * tile_rows high indices. log_width is below 32.
        fn shift_q(rows: DevicePtr<u8>, live: u64, suffix: DevicePtr<F>, log_width: u32, tiles: u32, tile_rows: u32, gamma: F, gamma_sq: F, gamma_cu: F, gamma_fourth: F, partials: DevicePtrMut<F>);
        /// Cover width * 4 columns and reduce all tiles into the first tile.
        fn shift_q_reduce(width: u32, tiles: u32, partials: DevicePtrMut<F>);
        /// One block of whole warps per high index. Rows holds live complete
        /// rows, eq holds width weights, and out holds five elements per block.
        fn shift_fold(rows: DevicePtr<u8>, live: u64, eq: DevicePtr<F>, width: u32, out: DevicePtrMut<F>);
    }
}
