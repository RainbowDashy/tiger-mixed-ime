//! wind-scene：候选窗等浮层「纯数据 → View 树 → 像素」的平台无关部分。
//!
//! Modified 2026-12-14 for tiger-mixed-ime: enforce `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

pub mod candidate;
pub mod span_runs;
pub mod text;
pub mod view;
