//! **wind-ui-types：协调器 ↔ 任意前端的表现层协议（纯数据）。**
//!
//! Modified 2026-12-14 for tiger-mixed-ime: enforce `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

pub mod candidate;
pub mod command;
pub mod event;
pub mod menu;
pub mod toast;
pub mod toolbar;

pub use candidate::*;
pub use command::*;
pub use event::*;
pub use menu::*;
pub use toast::*;
pub use toolbar::*;
