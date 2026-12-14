//! SHM 帧编码（平台无关纯逻辑）：64B SharedRenderHeader + BGRA 像素 + hit-rect 表。
//!
//! Modified 2026-12-14 for tiger-mixed-ime: eliminate `&mut [u8]` aliasing over
//! cross-process `MAP_SHARED` memory via raw-pointer writers, add checked overflow
//! validation (`width * 4`, `stride * height`, `bgra.len() >= data_size`), and
//! implement an in-place seqlock (`sequence = 0` in-flight marker + release publish).
//!
//! POSIX（macOS / Linux）与 Windows 写端共用；rect 表紧跟像素（C++ HostWindow.cpp
//! 校验 rectsOffset >= 64 且表尾 <= maxBufferSize）。
use std::sync::atomic::{AtomicU32, Ordering, fence};
use wind_ipc::protocol::{HostRenderHitRect, SharedRenderHeader};

pub struct FrameParams<'a> {
    pub sequence: u32,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub bgra: &'a [u8],
    pub rects: &'a [HostRenderHitRect],
    pub rendered_hover_index: i32,
    pub target_instance_id: u32,
    pub software_shadow: bool,
    /// 穿透装饰层（与 `bgra` 同尺寸）+ 是否排在主层下面。追加在矩形表之后（设计 §17.8）。
    pub pass: Option<(&'a [u8], bool)>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct FrameTooLarge;

/// 在帧头 `sequence` 字段（偏移 `@8`，小端 `u32`）上执行原子存储。
///
/// 真实 SHM 映射（`mmap` / `MapViewOfFile`）页对齐，`@8` 必为 4 字节对齐，直接走
/// `AtomicU32::from_ptr`；若单测传入未对齐栈切片则回退到 `write_unaligned` + `fence`。
#[inline]
unsafe fn store_sequence_le(base: *mut u8, seq: u32, order: Ordering) {
    let seq_ptr = unsafe { base.add(8) as *mut u32 };
    let raw = seq.to_le();
    if (seq_ptr as usize).is_multiple_of(std::mem::align_of::<AtomicU32>()) {
        unsafe { AtomicU32::from_ptr(seq_ptr) }.store(raw, order);
    } else {
        unsafe { std::ptr::write_unaligned(seq_ptr, raw) };
        fence(Ordering::SeqCst);
    }
}

/// 向原始共享内存指针写入一帧（不构造 `&mut [u8]`，避免跨进程并发读下的 Rust 别名 UB）。
///
/// # Safety
/// `base` 必须在 `[0, capacity)` 范围内对当前单写者有效且可写。
pub unsafe fn encode_frame_into_raw(
    base: *mut u8,
    capacity: usize,
    p: &FrameParams,
) -> Result<(), FrameTooLarge> {
    let stride_u32 = p.width.checked_mul(4).ok_or(FrameTooLarge)?;
    let data_size_u32 = stride_u32.checked_mul(p.height).ok_or(FrameTooLarge)?;
    let data_size = data_size_u32 as usize;
    if p.bgra.len() < data_size {
        return Err(FrameTooLarge);
    }
    let rects_bytes = p
        .rects
        .len()
        .checked_mul(HostRenderHitRect::SIZE)
        .ok_or(FrameTooLarge)?;
    // 穿透层与主层同尺寸；长度对不上（调用方错了）就不带它，不写半张。
    let pass = p.pass.filter(|(px, _)| px.len() == data_size);
    let pass_bytes = if pass.is_some() { data_size } else { 0 };
    let rects_off = SharedRenderHeader::SIZE
        .checked_add(data_size)
        .ok_or(FrameTooLarge)?;
    let pass_off = rects_off.checked_add(rects_bytes).ok_or(FrameTooLarge)?;
    let total = pass_off.checked_add(pass_bytes).ok_or(FrameTooLarge)?;
    if total > capacity || total > u32::MAX as usize {
        return Err(FrameTooLarge);
    }

    let published_seq = p.sequence.max(1);
    let mut hdr = SharedRenderHeader::new(
        p.x,
        p.y,
        p.width,
        p.height,
        stride_u32,
        data_size_u32,
    );
    hdr.sequence = published_seq;
    if p.software_shadow {
        hdr.flags |= SharedRenderHeader::FLAG_SOFTWARE_SHADOW;
    }
    hdr.rect_count = p.rects.len() as u32;
    hdr.rects_offset = if p.rects.is_empty() {
        0
    } else {
        rects_off as u32
    };
    hdr.rendered_hover_index = p.rendered_hover_index;
    hdr.target_instance_id = p.target_instance_id;
    if let Some((_, below)) = pass {
        hdr.flags |= SharedRenderHeader::FLAG_PASS_LAYER;
        if below {
            hdr.flags |= SharedRenderHeader::FLAG_PASS_BELOW;
        }
        hdr.pass_offset = pass_off as u32;
    }
    let hdr_bytes = hdr.to_bytes();

    // 1. 置 sequence = 0（写帧进行中标记），并立屏障阻止后续像素/头写入重排到前面。
    unsafe { store_sequence_le(base, 0, Ordering::Release) };
    fence(Ordering::SeqCst);

    // 2. 拷贝像素、hit-rect 表、可选穿透层，以及除 sequence (@8..12) 之外的帧头字节。
    unsafe {
        if data_size > 0 {
            std::ptr::copy_nonoverlapping(
                p.bgra.as_ptr(),
                base.add(SharedRenderHeader::SIZE),
                data_size,
            );
        }
        let mut off = rects_off;
        for r in p.rects {
            let rb = r.to_bytes();
            std::ptr::copy_nonoverlapping(rb.as_ptr(), base.add(off), HostRenderHitRect::SIZE);
            off += HostRenderHitRect::SIZE;
        }
        if let Some((px, _)) = pass
            && data_size > 0
        {
            std::ptr::copy_nonoverlapping(px.as_ptr(), base.add(pass_off), data_size);
        }
        std::ptr::copy_nonoverlapping(hdr_bytes.as_ptr(), base, 8);
        std::ptr::copy_nonoverlapping(
            hdr_bytes.as_ptr().add(12),
            base.add(12),
            SharedRenderHeader::SIZE - 12,
        );
    }

    // 3. Release 发布最终 sequence (>= 1)：读端 acquire 读到非零且首尾一致即保证整帧可见。
    unsafe { store_sequence_le(base, published_seq, Ordering::Release) };
    Ok(())
}

/// 向原始共享内存指针写入一帧隐藏头（flags=0，不可见）。
///
/// # Safety
/// `base` 必须在 `[0, capacity)` 范围内有效且可写。
pub unsafe fn encode_hidden_into_raw(
    base: *mut u8,
    capacity: usize,
    sequence: u32,
    target_instance_id: u32,
) {
    assert!(
        capacity >= SharedRenderHeader::SIZE,
        "encode_hidden_into: dst 小于 SharedRenderHeader::SIZE"
    );
    let published_seq = sequence.max(1);
    let mut hdr = SharedRenderHeader::new(0, 0, 0, 0, 0, 0);
    hdr.flags = 0;
    hdr.sequence = published_seq;
    hdr.target_instance_id = target_instance_id;
    let hdr_bytes = hdr.to_bytes();

    unsafe { store_sequence_le(base, 0, Ordering::Release) };
    fence(Ordering::SeqCst);
    unsafe {
        std::ptr::copy_nonoverlapping(hdr_bytes.as_ptr(), base, 8);
        std::ptr::copy_nonoverlapping(
            hdr_bytes.as_ptr().add(12),
            base.add(12),
            SharedRenderHeader::SIZE - 12,
        );
        store_sequence_le(base, published_seq, Ordering::Release);
    }
}

pub fn encode_frame_into(dst: &mut [u8], p: &FrameParams) -> Result<(), FrameTooLarge> {
    // SAFETY: `dst` 为独占进程内缓冲切片（仅供单测或非共享缓冲使用）。
    unsafe { encode_frame_into_raw(dst.as_mut_ptr(), dst.len(), p) }
}

pub fn encode_hidden_into(dst: &mut [u8], sequence: u32, target_instance_id: u32) {
    assert!(
        dst.len() >= SharedRenderHeader::SIZE,
        "encode_hidden_into: dst 小于 SharedRenderHeader::SIZE"
    );
    // SAFETY: 长度已断言 >= 64，`dst` 可写。
    unsafe { encode_hidden_into_raw(dst.as_mut_ptr(), dst.len(), sequence, target_instance_id) };
}

#[cfg(test)]
#[path = "shared_render_frame_tests.rs"]
mod tests;
