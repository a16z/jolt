use jolt_cuda::{kernels, CudaField, DevicePtr, DevicePtrMut};

kernels! {
    pub struct ClaimReductionKernels<F: CudaField> {
        /// Cover tiles * 2^log_width partials. rows holds live complete rows,
        /// eq holds tiles * tile_rows weights, and log_width is below 32.
        fn registers_q(rows: DevicePtr<u8>, live: u64, eq: DevicePtr<F>, log_width: u32, tiles: u32, tile_rows: u32, gamma: F, gamma_sq: F, partials: DevicePtrMut<F>);
        /// Cover width columns. Reduce tiles * width partials into the first tile.
        fn claim_q_reduce(width: u32, tiles: u32, partials: DevicePtrMut<F>);
        /// One block of whole warps per high index. rows holds live complete rows,
        /// eq holds width weights, and out holds three elements per block.
        fn registers_fold(rows: DevicePtr<u8>, live: u64, eq: DevicePtr<F>, width: u32, out: DevicePtrMut<F>);
        /// Cover tiles * 2^log_width partials. rows holds live complete rows,
        /// eq holds tiles * tile_rows weights, log_width is below 32 and
        /// tile_rows is below 2^31 (up to two scalar products per row).
        fn instruction_q(rows: DevicePtr<u8>, live: u64, eq: DevicePtr<F>, log_width: u32, tiles: u32, tile_rows: u32, gamma: F, gamma_sq: F, radix: F, partials: DevicePtrMut<F>);
        /// One block of whole warps per high index. rows holds live complete rows,
        /// eq holds width weights, width is below 2^31 (up to two scalar
        /// products per row), and out holds five elements per block.
        fn instruction_fold(rows: DevicePtr<u8>, live: u64, eq: DevicePtr<F>, width: u32, radix: F, out: DevicePtrMut<F>);
    }
}

kernels! {
    pub struct OuterKernels<F: CudaField> {
        /// One thread per local cycle. The row kernels read live complete
        /// rows plus a lookahead supplied by next_upc and next_bits.
        /// weights has two entries per input wire (including One) per form.
        fn outer_tables(rows: DevicePtr<u8>, live: u64, next_upc: u64, next_bits: u64, cycles: u32, weights: DevicePtr<F>, tables: DevicePtrMut<F>);
        /// One thread per cycle, one partial per extended node per block.
        /// eq holds five width-sized factors followed by cycles/width outer weights.
        fn outer_uniskip(rows: DevicePtr<u8>, live: u64, next_upc: u64, next_bits: u64, cycles: u32, eq: DevicePtr<F>, width: u32, out: DevicePtrMut<F>);
        /// One thread per cycle, one partial per opening per block.
        /// eq holds two width-sized factors followed by cycles/width outer weights.
        fn outer_openings(rows: DevicePtr<u8>, live: u64, next_upc: u64, next_bits: u64, cycles: u32, eq: DevicePtr<F>, width: u32, out: DevicePtrMut<F>);
        /// Read 4*pairs entries, or 8*pairs if binding to a distinct 4*pairs
        /// buffer. One block partial per endpoint. eq holds width + pairs/width elements.
        fn outer_round(tables: DevicePtr<F>, pairs: u32, bind: u32, r: F, bound: DevicePtrMut<F>, eq: DevicePtr<F>, width: u32, out: DevicePtrMut<F>);
        /// One block per column summing blocks partials from column-major storage.
        fn outer_reduce(partials: DevicePtr<F>, blocks: u32, out: DevicePtrMut<F>);
    }
}

kernels! {
    pub struct ProductKernels<F: CudaField> {
        /// One thread per cycle, with live complete rows and a successor bit.
        /// weights holds two five-element rows, eq holds width + cycles/width
        /// elements, and each block writes two partials.
        fn product_uniskip(rows: DevicePtr<u8>, live: u64, next_noop: u32, cycles: u32, weights: DevicePtr<F>, eq: DevicePtr<F>, width: u32, out: DevicePtrMut<F>);
        /// One thread per cycle, with live complete rows and a successor bit.
        /// weights holds five elements and tables holds two elements per cycle.
        fn product_tables(rows: DevicePtr<u8>, live: u64, next_noop: u32, cycles: u32, weights: DevicePtr<F>, tables: DevicePtrMut<F>);
        /// One block of whole warps per high index. Read live complete rows,
        /// one successor bit, and width weights with width below 2^31.
        /// Each block owns ten outputs.
        fn product_fold(rows: DevicePtr<u8>, live: u64, next_noop: u32, eq: DevicePtr<F>, width: u32, radix: F, out: DevicePtrMut<F>);
    }
}
