//! The Rust declarations that generate typed launchers and CUDA headers.

use std::marker::PhantomData;
use std::rc::Rc;

use bytemuck::NoUninit;

use crate::{CudaError, DeviceBuffer, Module, Stream};

#[doc(hidden)]
pub use crate::sys::Function;
#[doc(hidden)]
pub use paste::paste;

/// A one-dimensional grid of equally sized thread blocks.
#[derive(Clone, Copy)]
pub struct Grid {
    pub(crate) blocks: u32,
    pub(crate) threads: u32,
}

impl Grid {
    pub const fn new(blocks: u32, threads: u32) -> Self {
        Self { blocks, threads }
    }
}

/// A kernel parameter or buffer element. `Device` must have the exact
/// representation of the C++ type `CUDA_NAME` for a launch to be sound.
pub trait AbiType: Sized {
    type Device: NoUninit;
    const CUDA_NAME: &'static str;
    fn to_device(self) -> Self::Device;
}

macro_rules! scalars {
    ($($ty:ty => $name:literal),*) => {
        $(impl AbiType for $ty {
            type Device = Self;
            const CUDA_NAME: &'static str = $name;
            fn to_device(self) -> Self { self }
        })*
    };
}

scalars!(u8 => "uint8_t", u16 => "uint16_t", u32 => "uint32_t", u64 => "uint64_t");

/// A kernel parameter borrowing a buffer for reading on its owning lane.
pub struct DevicePtr<T>(PhantomData<T>);
/// A kernel parameter borrowing a buffer for writing on its owning lane.
pub struct DevicePtrMut<T>(PhantomData<T>);

#[doc(hidden)]
pub trait Argument {
    type Input<'a>;
    type Value: NoUninit;
    fn pack(input: Self::Input<'_>, stream: Stream<'_>) -> Result<Self::Value, CudaError>;
    fn declaration() -> String;
}

impl<T: AbiType> Argument for T {
    type Input<'a> = T;
    type Value = T::Device;

    fn pack(input: T, _: Stream<'_>) -> Result<Self::Value, CudaError> {
        Ok(input.to_device())
    }

    fn declaration() -> String {
        T::CUDA_NAME.to_owned()
    }
}

impl<T: AbiType> Argument for DevicePtr<T> {
    type Input<'a> = &'a DeviceBuffer<T::Device>;
    type Value = u64;

    fn pack(input: Self::Input<'_>, stream: Stream<'_>) -> Result<u64, CudaError> {
        input.address(stream)
    }

    fn declaration() -> String {
        format!("{} const*", T::CUDA_NAME)
    }
}

impl<T: AbiType> Argument for DevicePtrMut<T> {
    type Input<'a> = &'a mut DeviceBuffer<T::Device>;
    type Value = u64;

    fn pack(input: Self::Input<'_>, stream: Stream<'_>) -> Result<u64, CudaError> {
        input.address(stream)
    }

    fn declaration() -> String {
        format!("{}*", T::CUDA_NAME)
    }
}

/// One family of kernel entry points, implemented by the set that
/// [`kernels!`](crate::kernels) generates.
pub trait KernelSet: Sized {
    #[doc(hidden)]
    fn resolve(module: &Rc<Module>) -> Result<Self, CudaError>;
}

#[doc(hidden)]
pub fn prototype(symbol: &str, args: &[String]) -> String {
    format!(
        "extern \"C\" __global__ void {symbol}({});\n",
        args.join(", ")
    )
}

/// Declare the kernels loaded together by [`Module::load`]. Each declaration
/// generates a field with an unsafe `launch(stream, grid, ...)` method. The
/// field's type is the kernel's name in upper camel case, defined beside the
/// set, so that name must be free in the enclosing module. Each kernel needs
/// a doc comment: it states the kernel's bounds and synchronization
/// requirements and closes the launcher's `# Safety` section.
///
/// ```
/// use jolt_cuda::{kernels, DevicePtr, DevicePtrMut};
///
/// kernels! {
///     pub struct CopyKernels {
///         /// Launch one thread per element. Both buffers hold at least n words.
///         fn copy_words(src: DevicePtr<u32>, dst: DevicePtrMut<u32>, n: u32);
///     }
/// }
/// ```
///
/// A set generic over one parameter resolves the kernels of one
/// instantiation, whose symbols end in `__` and the parameter's `SUFFIX`.
///
/// ```
/// use jolt_cuda::{kernels, AbiType, DevicePtrMut};
///
/// pub trait Word: AbiType {
///     const SUFFIX: &'static str;
/// }
///
/// impl Word for u32 {
///     const SUFFIX: &'static str = "u32";
/// }
///
/// kernels! {
///     pub struct FillKernels<W: Word> {
///         /// Launch one thread per element. The buffer holds at least n values.
///         fn fill(dst: DevicePtrMut<W>, value: W, n: u32);
///     }
/// }
///
/// assert_eq!(
///     FillKernels::<u32>::prototypes(),
///     "extern \"C\" __global__ void fill__u32(uint32_t*, uint32_t, uint32_t);\n"
/// );
/// ```
#[macro_export]
macro_rules! kernels {
    (pub struct $set:ident $(<$field:ident: $bound:path>)? { $($body:tt)* }) => {
        $crate::kernels!(@set $set [$($field: $bound)?] [$($field: $bound)?] { $($body)* });
    };
    (@set $set:ident [$($field:ident: $bound:path)?] $params:tt {
        $($(#[doc = $doc:literal])+ fn $name:ident($($arg:ident: $ty:ty),* $(,)?);)+
    }) => {
        $crate::launch::paste! {
            pub struct $set $(<$field: $bound>)? {
                $(pub $name: $crate::kernels!(@ty [<$name:camel>] $params),)+
            }

            impl $(<$field: $bound>)? $set $(<$field>)? {
                fn symbol(name: &str) -> ::std::string::String {
                    $crate::kernels!(@symbol name $params)
                }

                pub fn prototypes() -> ::std::string::String {
                    let mut header = ::std::string::String::new();
                    $(header.push_str(&$crate::launch::prototype(
                        &Self::symbol(::std::stringify!($name)),
                        &[$(<$ty as $crate::launch::Argument>::declaration()),*],
                    ));)+
                    header
                }
            }

            impl $(<$field: $bound>)? $crate::launch::KernelSet for $set $(<$field>)? {
                fn resolve(
                    module: &::std::rc::Rc<$crate::Module>,
                ) -> ::std::result::Result<Self, $crate::CudaError> {
                    ::std::result::Result::Ok(Self {
                        $($name: [<$name:camel>] {
                            function: module
                                .function(&Self::symbol(::std::stringify!($name)))?,
                            marker: ::std::marker::PhantomData,
                        },)+
                    })
                }
            }

            $($crate::kernels!(@launcher [<$name:camel>] $params $(#[doc = $doc])+ ($($arg: $ty),*));)+
        }
    };
    (@ty $name:ident [$($field:ident: $bound:path)?]) => { $name $(<$field>)? };
    (@symbol $name:ident []) => { ::std::string::String::from($name) };
    (@symbol $name:ident [$field:ident: $bound:path]) => {
        ::std::format!("{}__{}", $name, <$field as $bound>::SUFFIX)
    };
    (@launcher $name:ident [$($field:ident: $bound:path)?]
        $(#[doc = $doc:literal])+ ($($arg:ident: $ty:ty),*)
    ) => {
        pub struct $name $(<$field: $bound>)? {
            function: $crate::launch::Function,
            marker: ::std::marker::PhantomData<fn() -> ($($field)?)>,
        }

        impl $(<$field: $bound>)? $name $(<$field>)? {
            /// # Safety
            ///
            /// The kernel may run after this call returns, in order on
            /// `stream`. It must access only the buffers passed here, within
            /// their bounds, and memory an argument names by address, which
            /// must stay valid and free of conflicting host access until the
            /// kernel completes. A driver error from this call may report
            /// earlier work on the stream, so the kernel may have been
            /// enqueued even then. The device representation each
            /// argument's `AbiType` gives must be that of its C++ type. The
            /// kernel's own contract:
            ///
            $(#[doc = $doc])+
            // `expect` would be unfulfilled for a kernel with few parameters.
            #[allow(clippy::too_many_arguments, reason = "one parameter per kernel argument")]
            pub unsafe fn launch(&self, stream: $crate::Stream<'_>, grid: $crate::Grid,
                $($arg: <$ty as $crate::launch::Argument>::Input<'_>),*
            ) -> ::std::result::Result<(), $crate::CudaError> {
                $(let mut $arg = <$ty as $crate::launch::Argument>::pack($arg, stream)?;)*
                let mut args = [$(::std::ptr::from_mut(&mut $arg).cast()),*];
                // SAFETY: each slot points to the argument's device representation
                // for the call. The caller establishes the kernel-specific contract.
                unsafe { self.function.launch(stream, grid, &mut args) }
            }
        }
    };
}

/// Define a C-layout value and its C++ declaration. The given byte size and
/// field offsets are checked by both compilers. Members must transfer as
/// themselves. Derive `bytemuck::Pod` and `Zeroable` on the struct.
#[macro_export]
macro_rules! device_abi {
    ($(#[$attr:meta])* pub struct $name:ident ($size:literal) {
        $($field:ident: $ty:ty = $offset:literal),+ $(,)?
    }) => {
        #[repr(C)]
        $(#[$attr])*
        pub struct $name { $(pub $field: $ty,)+ }

        const _: () = {
            ::std::assert!(::std::mem::size_of::<$name>() == $size);
            $(::std::assert!(::std::mem::offset_of!($name, $field) == $offset);)+
        };

        impl $crate::AbiType for $name {
            type Device = Self;
            const CUDA_NAME: &'static str = ::std::stringify!($name);
            fn to_device(self) -> Self { self }
        }

        impl $name {
            pub fn declaration() -> ::std::string::String {
                fn member<T: $crate::AbiType<Device = T>>() -> &'static str {
                    T::CUDA_NAME
                }
                let name = ::std::stringify!($name);
                let mut out = ::std::format!("struct {name} {{\n");
                $(out.push_str(&::std::format!(
                    "    {} {};\n", member::<$ty>(), ::std::stringify!($field)
                ));)+
                out.push_str(&::std::format!(
                    "}};\nstatic_assert(sizeof({name}) == {});\nstatic_assert(alignof({name}) == {});\n",
                    $size, ::std::mem::align_of::<Self>(),
                ));
                $(out.push_str(&::std::format!(
                    "static_assert(offsetof({name}, {}) == {});\n",
                    ::std::stringify!($field), $offset
                ));)+
                out
            }
        }
    };
}
