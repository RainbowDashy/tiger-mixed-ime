//! Minimal, isolated read-only `mmap` backing buffer so all core logic crates
//! can remain `#![forbid(unsafe_code)]`.

#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
use std::ops::Deref;
use std::path::Path;

#[cfg(not(target_arch = "wasm32"))]
use memmap2::Mmap;

/// Immutable byte buffer backed either by an OS read-only memory map or an owned `Vec<u8>`.
#[derive(Debug)]
pub enum MmapBytes {
    #[cfg(not(target_arch = "wasm32"))]
    Mapped(Mmap),
    Owned(Vec<u8>),
}

impl MmapBytes {
    /// Opens an immutable file read-only and maps it into virtual memory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open_mmap(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("Failed opening {} for mmap: {e}", path.display()))?;
        // SAFETY: `file` is opened read-only for an immutable binary asset (e.g. TGRLM06 / TGRNN03 / .tigerdict).
        // Callers validate headers, magic bytes, and bounds before indexing.
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| format!("Failed mmap'ing {}: {e}", path.display()))?;
        Ok(Self::Mapped(mmap))
    }

    #[cfg(target_arch = "wasm32")]
    pub fn open_mmap(path: &Path) -> Result<Self, String> {
        Err(format!(
            "OS mmap is unavailable on wasm32 (attempted {})",
            path.display()
        ))
    }

    /// Wraps an in-memory owned byte vector.
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        Self::Owned(bytes)
    }

    /// Returns true if backed by an OS memory map rather than a heap `Vec<u8>`.
    pub fn is_mapped(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            matches!(self, Self::Mapped(_))
        }
        #[cfg(target_arch = "wasm32")]
        {
            false
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Mapped(m) => m.as_ref(),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

impl AsRef<[u8]> for MmapBytes {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl Deref for MmapBytes {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}
