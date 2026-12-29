//! POSIX 共享内存 hostrender 写端（macOS / Linux）
//!
//! Modified 2026-12-14 for tiger-mixed-ime: add raw pointer accessors (`as_mut_ptr`,
//! `as_ptr`, `capacity`) and write frames via `encode_frame_into_raw` /
//! `encode_hidden_into_raw` without constructing `&mut [u8]` over `MAP_SHARED` memory.
//!
//! 与 Go `internal/bridge/host_render_darwin.go` 对齐：64 字节 SharedRenderHeader
//! + 紧跟 BGRA 像素，sequence 单调递增（跳过 0 写中哨兵）。
use std::io;
use std::os::unix::ffi::OsStrExt;
use wind_ipc::protocol::SharedRenderHeader;

use crate::shared_render_frame::{FrameParams, encode_frame_into_raw, encode_hidden_into_raw};

pub struct PosixSharedMemory {
    fd: libc::c_int,
    ptr: *mut libc::c_void,
    size: usize,
    name: std::ffi::CString,
    owner: bool, // true=create 者，Drop 时 shm_unlink
    sequence: u32,
}

unsafe impl Send for PosixSharedMemory {}

fn cname(name: &str) -> std::ffi::CString {
    std::ffi::CString::new(std::ffi::OsStr::new(name).as_bytes()).unwrap()
}

#[inline]
fn next_nonzero_seq(cur: u32) -> u32 {
    match cur.wrapping_add(1) {
        0 => 1,
        s => s,
    }
}

impl PosixSharedMemory {
    pub fn create(name: &str, size: usize) -> io::Result<Self> {
        Self::open_inner(name, size, true)
    }
    pub fn open_readonly(name: &str, size: usize) -> io::Result<Self> {
        Self::open_inner(name, size, false)
    }

    fn open_inner(name: &str, size: usize, create: bool) -> io::Result<Self> {
        let cn = cname(name);
        let (oflag, prot) = if create {
            // O_EXCL：确保拿到全新对象。macOS 上 POSIX shm 对象只能 ftruncate 一次——
            // 若上次进程非干净退出残留了同名对象，复用它再 ftruncate 会 EINVAL(os 22)。
            // 故 create 前先 shm_unlink 清残留，再以 O_EXCL 独占创建。
            (
                libc::O_CREAT | libc::O_RDWR | libc::O_EXCL,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        } else {
            (libc::O_RDONLY, libc::PROT_READ)
        };
        if create {
            // 忽略错误：不存在时 ENOENT 正常。
            unsafe { libc::shm_unlink(cn.as_ptr()) };
        }
        let fd = unsafe { libc::shm_open(cn.as_ptr(), oflag, 0o600) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        if create && unsafe { libc::ftruncate(fd, size as libc::off_t) } != 0 {
            let e = io::Error::last_os_error();
            unsafe {
                libc::close(fd);
            }
            return Err(e);
        }
        let ptr = unsafe { libc::mmap(std::ptr::null_mut(), size, prot, libc::MAP_SHARED, fd, 0) };
        if ptr == libc::MAP_FAILED {
            let e = io::Error::last_os_error();
            unsafe {
                libc::close(fd);
            }
            return Err(e);
        }
        Ok(Self {
            fd,
            ptr,
            size,
            name: cn,
            owner: create,
            sequence: 0,
        })
    }

    /// 映射区首地址原始可变指针（避免在跨进程 `MAP_SHARED` 内存上构造 `&mut [u8]`）。
    #[inline]
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr as *mut u8
    }

    /// 映射区首地址原始只读指针。
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr as *const u8
    }

    /// 映射区字节容量。
    #[inline]
    pub fn capacity(&self) -> usize {
        self.size
    }

    /// Write a frame into POSIX SHM, returning `Ok(new_seq)` on success or `Err` if the frame
    /// overflows the SHM capacity (leaving `self.sequence` unchanged so callers never advertise
    /// stale pixels as newly rendered).
    pub fn try_write_frame(
        &mut self,
        x: i32,
        y: i32,
        width: u32,
        height: u32,
        bgra: &[u8],
    ) -> Result<u32, String> {
        let next_seq = next_nonzero_seq(self.sequence);
        // SAFETY: `self.ptr` 来自 `PROT_READ | PROT_WRITE` 的 `mmap`，容量为 `self.size`，
        // 且写端由 `&mut self` 保证单写者串行。
        let res = unsafe {
            encode_frame_into_raw(
                self.as_mut_ptr(),
                self.capacity(),
                &FrameParams {
                    sequence: next_seq,
                    x,
                    y,
                    width,
                    height,
                    bgra,
                    rects: &[],
                    rendered_hover_index: -1,
                    target_instance_id: 0,
                    software_shadow: false,
                    pass: None,
                },
            )
        };
        res.map(|()| {
            self.sequence = next_seq;
            self.sequence
        })
        .map_err(|_| {
            format!(
                "POSIX SHM frame {}x{} ({} bytes) exceeds capacity {} bytes",
                width,
                height,
                bgra.len(),
                self.capacity()
            )
        })
    }

    pub fn write_frame(&mut self, x: i32, y: i32, width: u32, height: u32, bgra: &[u8]) -> u32 {
        self.try_write_frame(x, y, width, height, bgra)
            .unwrap_or(self.sequence)
    }

    /// 写一帧"隐藏"header：flags=0（不可见），sequence 递增，不写像素。
    /// 与 Go host_render_darwin.go 的 hide 路径对齐（候选窗隐藏时通知 .app 撤帧）。
    pub fn write_hidden(&mut self) -> u32 {
        let next_seq = next_nonzero_seq(self.sequence);
        // SAFETY: 同 `write_frame`。
        unsafe {
            encode_hidden_into_raw(self.as_mut_ptr(), self.capacity(), next_seq, 0);
        }
        self.sequence = next_seq;
        self.sequence
    }

    pub fn read_header(&self) -> SharedRenderHeader {
        unsafe { std::ptr::read_unaligned(self.as_ptr() as *const SharedRenderHeader) }
    }

    pub fn pixels(&self) -> &[u8] {
        let hdr = self.read_header();
        let n = (hdr.data_size as usize).min(self.size.saturating_sub(SharedRenderHeader::SIZE));
        unsafe { std::slice::from_raw_parts(self.as_ptr().add(SharedRenderHeader::SIZE), n) }
    }
}

impl Drop for PosixSharedMemory {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr, self.size);
            libc::close(self.fd);
            if self.owner {
                libc::shm_unlink(self.name.as_ptr());
            }
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use wind_ipc::protocol::SharedRenderHeader;

    #[test]
    fn write_then_read_back_header_and_pixels() {
        let name = format!("/wind_shm_test_{}", std::process::id());
        let w = 2u32;
        let h = 2u32;
        let stride = w * 4;
        let bgra: Vec<u8> = (0..(stride * h) as usize)
            .map(|i| (i % 256) as u8)
            .collect();
        let mut shm =
            PosixSharedMemory::create(&name, SharedRenderHeader::SIZE + bgra.len()).unwrap();
        assert_eq!(shm.capacity(), SharedRenderHeader::SIZE + bgra.len());
        assert!(!shm.as_mut_ptr().is_null());
        let seq = shm.write_frame(10, 20, w, h, &bgra);
        assert_eq!(seq, 1);

        // 另开只读映射读回
        let ro =
            PosixSharedMemory::open_readonly(&name, SharedRenderHeader::SIZE + bgra.len()).unwrap();
        let hdr = ro.read_header();
        assert_eq!({ hdr.magic }, 0x57494E44);
        assert_eq!({ hdr.sequence }, 1);
        assert_eq!({ hdr.width }, w);
        assert_eq!({ hdr.height }, h);
        assert_eq!({ hdr.stride }, stride);
        assert_eq!({ hdr.x }, 10);
        assert_eq!(ro.pixels(), &bgra[..]);
    }

    #[test]
    fn create_succeeds_over_stale_object_and_at_4mb() {
        // 复现并回归 macOS EINVAL：手动留一个已 ftruncate 的同名残留对象，
        // 再 create 同名 4MB —— 修复后应先 shm_unlink 清残留、O_EXCL 重建而成功。
        let name = format!("/wind_shm_stale_{}", std::process::id());
        let cn = std::ffi::CString::new(name.clone()).unwrap();
        unsafe {
            libc::shm_unlink(cn.as_ptr());
            let fd = libc::shm_open(cn.as_ptr(), libc::O_CREAT | libc::O_RDWR, 0o600);
            assert!(fd >= 0, "预置残留对象失败");
            assert_eq!(libc::ftruncate(fd, 4096), 0);
            libc::close(fd); // 不 unlink，故意留残留
        }
        // 4MB（与 forwarder 的 MAX_SHARED_RENDER_SIZE 同量级），复用残留名
        let mut shm = PosixSharedMemory::create(&name, 4 * 1024 * 1024)
            .expect("create over stale object at 4MB should succeed");
        let seq = shm.write_frame(1, 2, 2, 2, &[7u8; 16]);
        assert_eq!(seq, 1);
        assert_eq!({ shm.read_header().magic }, 0x57494E44);
    }

    #[test]
    fn write_hidden_clears_visible_flag_and_bumps_seq() {
        let name = format!("/wind_shm_hide_{}", std::process::id());
        let mut shm = PosixSharedMemory::create(&name, SharedRenderHeader::SIZE + 64).unwrap();
        let s1 = shm.write_frame(1, 2, 2, 2, &[0u8; 16]);
        let s2 = shm.write_hidden();
        assert_eq!(s2, s1 + 1);
        let hdr = shm.read_header();
        assert_eq!({ hdr.flags } & SharedRenderHeader::FLAG_VISIBLE, 0);
        assert_eq!({ hdr.sequence }, s2);
    }

    #[test]
    fn try_write_frame_rejects_oversized_frame_without_advancing_sequence() {
        let name = format!("/wind_shm_oversize_{}", std::process::id());
        // 4 MiB SHM buffer: 2048x512 BGRA = 4 MiB pixels, which exceeds capacity once header is added.
        let cap = 4 * 1024 * 1024;
        let mut shm = PosixSharedMemory::create(&name, cap).unwrap();
        let seq1 = shm.try_write_frame(1, 2, 2, 2, &[1u8; 16]).unwrap();
        assert_eq!(seq1, 1);

        let oversized = vec![0u8; 2048 * 512 * 4];
        let err = shm.try_write_frame(0, 0, 2048, 512, &oversized);
        assert!(err.is_err(), "2048x512 BGRA + header must fail on 4 MiB SHM");
        assert_eq!(
            { shm.read_header().sequence },
            seq1,
            "failed write must leave header sequence untouched"
        );
    }
}
