//! 文本渲染后端

pub mod dwrite;
pub mod font_name;
pub mod font_resolve;

#[cfg(target_os = "macos")]
pub mod coretext;

#[cfg(all(target_os = "linux", feature = "linux-host"))]
pub mod linux;
