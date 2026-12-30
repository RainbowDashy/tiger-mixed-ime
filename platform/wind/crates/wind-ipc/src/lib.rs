//! wind-ipc: IPC 二进制协议定义与编解码
//!
//! Modified 2026-12-14 for tiger-mixed-ime: enforce `#![forbid(unsafe_code)]`,
//! safe little-endian SHM header encoding, and TigerMixedIME resource names.

#![forbid(unsafe_code)]

pub mod codec;
pub mod protocol;

pub use codec::*;
pub use protocol::*;
