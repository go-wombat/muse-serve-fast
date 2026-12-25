#[cfg(feature = "metal")]
pub use mgx_metal as backend;
#[cfg(all(feature = "cuda", not(feature = "metal")))]
pub use mgx_cuda as backend;

pub mod gaad;
#[cfg(any(feature = "cuda", feature = "metal"))]
pub mod sampling;
#[cfg(any(feature = "cuda", feature = "metal"))]
pub mod eval_multi;
#[cfg(any(feature = "cuda", feature = "metal"))]
pub mod server;
#[cfg(any(feature = "cuda", feature = "metal"))]
pub mod suffix;
