//! W4A8 / W6A8 (comfy-kitchen grouped INT8 layout) converter, native Rust.
//! Output follows Comfy-Kitchen's safetensors layout. Actual inference support
//! also depends on the model architecture and the installed runtime backend.

pub mod codebook;
pub mod compatibility;
pub mod convert;
pub mod hadamard;
mod int8_source;
pub mod ldlq;
pub mod levels;
pub mod matrix;
pub mod nested_int8;
pub mod numeric;
pub mod output_calibration;
pub mod pack;
pub mod quantize;
pub mod st_writer;
pub mod stream;

pub use convert::{describe_plan, h3_default_layers, run, wan_default_layers, Request};
pub use convert::{describe_plan_with_policy, run_with_policy, Precision, PrecisionMap};
pub use quantize::Bits;
