//! Minimal, isolated read-only `mmap` backing buffer so all core logic crates
//! can remain `#![forbid(unsafe_code)]`.

use std::fs::File;
use std::ops::Deref;
use std::path::Path;

use memmap2::Mmap;

/// Immutable byte buffer backed either by an OS read-only memory map or an owned `Vec<u8>`.
#[derive(Debug)]
pub enum MmapBytes {
    Mapped(Mmap),
    Owned(Vec<u8>),
}

impl MmapBytes {
    /// Opens an immutable file read-only and maps it into virtual memory.
    pub fn open_mmap(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("Failed opening {} for mmap: {e}", path.display()))?;
        // SAFETY: `file` is opened read-only for an immutable binary asset (e.g. TCSKNM03 / .tigerdict).
        // Callers validate headers, magic bytes, and bounds before indexing.
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| format!("Failed mmap'ing {}: {e}", path.display()))?;
        Ok(Self::Mapped(mmap))
    }

    /// Wraps an in-memory owned byte vector.
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        Self::Owned(bytes)
    }

    /// Returns true if backed by an OS memory map rather than a heap `Vec<u8>`.
    pub fn is_mapped(&self) -> bool {
        matches!(self, Self::Mapped(_))
    }

    pub fn as_slice(&self) -> &[u8] {
        match self {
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
