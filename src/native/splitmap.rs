//! One contiguous, read-only view over the shards of a split GGUF model (`name-00001-of-0000N.gguf`), with NO copy.
//!
//! The whole engine reads tensor bytes as `&gguf.mmap[offset..]` with an absolute offset. To keep every one of those readers
//! working for a split model, the shards are mapped one after the other into ONE reserved range of address space: shard k
//! starts at `bases[k]` (a multiple of 64 KiB), and a tensor of shard k has the absolute offset `bases[k] + data_start_k +
//! offset_in_shard`. Between two shards there can be a gap of less than 64 KiB (the tail of the last page of a shard, plus
//! the alignment): it is reserved but NOT readable, and no tensor lies in it (`gguf_split` checks that every tensor sits
//! inside its own shard file before the map is built).
//!
//! Linux, Android and macOS (64-bit): an anonymous `PROT_NONE` reservation, then each file mapped over it with `MAP_FIXED`.
//! Windows: a `VirtualAlloc` reservation that is released, then each file view mapped at its address with `MapViewOfFileEx`
//! (another thread could take the address in between, so a clash retries with a new reservation). Any other system, or a
//! 32-bit one: `map` says it cannot, and the caller reports `err_split_native` (the model then runs in llama.cpp).

use std::fs::File;

/// Shards start at multiples of this (the Windows allocation granularity; a multiple of every page size in use, 4/16/64 KiB).
pub const GRAN: usize = 1 << 16;

/// Pure layout: the start of each shard in the virtual range and the total length of the range (up to the end of the last
/// shard's bytes). Every start is a multiple of `GRAN`; the shards do not overlap and are in order.
pub fn layout(lens: &[usize]) -> Option<(Vec<usize>, usize)> {
    let mut bases = Vec::with_capacity(lens.len());
    let mut next = 0usize;
    let mut end = 0usize;
    for &l in lens {
        bases.push(next);
        end = next.checked_add(l)?;
        next = end.checked_add(GRAN - 1)? / GRAN * GRAN;
    }
    Some((bases, end))
}

pub struct SplitMap {
    base: *const u8,
    /// length of the readable-or-gap range: up to the last byte of the last shard
    len: usize,
    #[allow(dead_code)] // read by `Drop`
    reserved: usize,
    #[cfg(windows)]
    views: Vec<(usize, isize)>, // (offset in the range, mapping handle)
}

// SAFETY: the range is read-only for the whole life of the value and only freed in `Drop`.
unsafe impl Send for SplitMap {}
unsafe impl Sync for SplitMap {}

impl std::ops::Deref for SplitMap {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: `base..base+len` is the reserved range; the bytes of every shard are mapped read-only, the gaps between shards are
        // never read (no tensor lies there, see the module comment).
        unsafe { std::slice::from_raw_parts(self.base, self.len) }
    }
}

#[cfg(all(unix, any(target_os = "linux", target_os = "android", target_os = "macos"), target_pointer_width = "64"))]
mod sys {
    use super::*;
    use std::os::unix::io::AsRawFd;

    extern "C" {
        fn mmap(addr: *mut core::ffi::c_void, len: usize, prot: core::ffi::c_int, flags: core::ffi::c_int, fd: core::ffi::c_int, off: i64) -> *mut core::ffi::c_void;
        fn munmap(addr: *mut core::ffi::c_void, len: usize) -> core::ffi::c_int;
    }
    const PROT_NONE: core::ffi::c_int = 0;
    const PROT_READ: core::ffi::c_int = 1;
    const MAP_PRIVATE: core::ffi::c_int = 2;
    const MAP_FIXED: core::ffi::c_int = 0x10;
    #[cfg(target_os = "macos")]
    const MAP_ANON: core::ffi::c_int = 0x1000;
    #[cfg(not(target_os = "macos"))]
    const MAP_ANON: core::ffi::c_int = 0x20;

    pub fn map(files: &[(File, usize)], bases: &[usize], len: usize) -> Result<SplitMap, String> {
        let reserved = len.div_ceil(GRAN) * GRAN;
        // SAFETY: an anonymous PROT_NONE reservation; nothing is read from it.
        let p = unsafe { mmap(std::ptr::null_mut(), reserved.max(GRAN), PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0) };
        if p as isize == -1 {
            return Err(format!("could not reserve {reserved} bytes of address space: {}", std::io::Error::last_os_error()));
        }
        let base = p as *mut u8;
        let sm = SplitMap { base, len, reserved: reserved.max(GRAN) };
        for ((f, flen), &b) in files.iter().zip(bases) {
            // SAFETY: the target range lies inside our reservation; MAP_FIXED replaces only the PROT_NONE pages of it.
            let q = unsafe { mmap(base.add(b) as *mut core::ffi::c_void, *flen, PROT_READ, MAP_PRIVATE | MAP_FIXED, f.as_raw_fd(), 0) };
            if q as isize == -1 {
                return Err(format!("could not map a shard: {}", std::io::Error::last_os_error())); // `sm` drops: the whole range is released
            }
        }
        Ok(sm)
    }

    impl Drop for SplitMap {
        fn drop(&mut self) {
            // SAFETY: unmaps exactly the range reserved in `map` (the file mappings inside it go with it).
            unsafe { munmap(self.base as *mut core::ffi::c_void, self.reserved) };
        }
    }
}

#[cfg(windows)]
mod sys {
    use super::*;
    use std::os::windows::io::AsRawHandle;

    extern "system" {
        fn CreateFileMappingW(file: isize, attrs: *mut core::ffi::c_void, protect: u32, hi: u32, lo: u32, name: *const u16) -> isize;
        fn MapViewOfFileEx(map: isize, access: u32, off_hi: u32, off_lo: u32, bytes: usize, base: *mut core::ffi::c_void) -> *mut core::ffi::c_void;
        fn UnmapViewOfFile(base: *const core::ffi::c_void) -> i32;
        fn CloseHandle(h: isize) -> i32;
        fn VirtualAlloc(addr: *mut core::ffi::c_void, size: usize, kind: u32, protect: u32) -> *mut core::ffi::c_void;
        fn VirtualFree(addr: *mut core::ffi::c_void, size: usize, kind: u32) -> i32;
    }
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_NOACCESS: u32 = 1;
    const PAGE_READONLY: u32 = 2;
    const FILE_MAP_READ: u32 = 4;

    pub fn map(files: &[(File, usize)], bases: &[usize], len: usize) -> Result<SplitMap, String> {
        let reserved = len.div_ceil(GRAN) * GRAN;
        // one mapping object per shard (it keeps the file open; the `File` itself is not needed afterwards)
        let mut maps: Vec<isize> = Vec::with_capacity(files.len());
        let close_all = |maps: &[isize]| maps.iter().for_each(|h| unsafe { CloseHandle(*h); });
        for (f, _) in files {
            // SAFETY: a read-only mapping object over an open file; size 0 = the whole file.
            let h = unsafe { CreateFileMappingW(f.as_raw_handle() as isize, std::ptr::null_mut(), PAGE_READONLY, 0, 0, std::ptr::null()) };
            if h == 0 {
                close_all(&maps);
                return Err(format!("could not create a file mapping: {}", std::io::Error::last_os_error()));
            }
            maps.push(h);
        }
        let mut last = String::new();
        for _try in 0..16 {
            // SAFETY: reserve to find a free range, release it at once, then map the views into it.
            let p = unsafe { VirtualAlloc(std::ptr::null_mut(), reserved.max(GRAN), MEM_RESERVE, PAGE_NOACCESS) };
            if p.is_null() {
                last = format!("could not reserve {reserved} bytes of address space: {}", std::io::Error::last_os_error());
                break;
            }
            unsafe { VirtualFree(p, 0, MEM_RELEASE) };
            let base = p as *mut u8;
            let mut done: Vec<usize> = Vec::new();
            let mut ok = true;
            for (i, &b) in bases.iter().enumerate() {
                // SAFETY: the address range was just released, so it is free unless another thread took it (then the call fails).
                let v = unsafe { MapViewOfFileEx(maps[i], FILE_MAP_READ, 0, 0, 0, base.add(b) as *mut core::ffi::c_void) };
                if v.is_null() {
                    last = format!("could not map a shard: {}", std::io::Error::last_os_error());
                    ok = false;
                    break;
                }
                done.push(b);
            }
            if ok {
                let views = bases.iter().copied().zip(maps.iter().copied()).collect();
                return Ok(SplitMap { base, len, reserved, views });
            }
            for b in done {
                unsafe { UnmapViewOfFile(base.add(b) as *const core::ffi::c_void) };
            }
        }
        close_all(&maps);
        Err(last)
    }

    impl Drop for SplitMap {
        fn drop(&mut self) {
            for &(off, h) in &self.views {
                // SAFETY: the views and handles created in `map`, each released once.
                unsafe {
                    UnmapViewOfFile(self.base.add(off) as *const core::ffi::c_void);
                    CloseHandle(h);
                }
            }
        }
    }
}

#[cfg(not(any(windows, all(unix, any(target_os = "linux", target_os = "android", target_os = "macos"), target_pointer_width = "64"))))]
mod sys {
    use super::*;
    pub fn map(_files: &[(File, usize)], _bases: &[usize], _len: usize) -> Result<SplitMap, String> {
        Err("this system cannot map a split model as one range".into())
    }
    impl Drop for SplitMap {
        fn drop(&mut self) {}
    }
}

/// True when `map` can work on this build (the others report `err_split_native` and the model runs in llama.cpp).
pub const SUPPORTED: bool = cfg!(any(windows, all(unix, any(target_os = "linux", target_os = "android", target_os = "macos"), target_pointer_width = "64")));

/// Maps `files` (each with its length) one after the other; `bases`/`len` come from `layout` on the same lengths.
pub fn map(files: &[(File, usize)], bases: &[usize], len: usize) -> Result<SplitMap, String> {
    sys::map(files, bases, len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_is_aligned_ordered_and_not_overlapping() {
        let (b, len) = layout(&[100, GRAN, GRAN + 1, 5]).unwrap();
        assert_eq!(b, vec![0, GRAN, 2 * GRAN, 4 * GRAN]);
        assert_eq!(len, 4 * GRAN + 5);
        assert!(b.iter().all(|x| x % GRAN == 0));
        assert_eq!(layout(&[usize::MAX, 8]), None, "overflow is refused");
        assert_eq!(layout(&[]), Some((vec![], 0)));
    }

    #[test]
    fn shards_read_as_one_range_without_copy() {
        if !SUPPORTED {
            return;
        }
        let dir = std::env::temp_dir().join(format!("buriti-splitmap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let contents: Vec<Vec<u8>> = vec![(0..100u32).map(|i| i as u8).collect(), (0..GRAN as u32 + 7).map(|i| (i * 7) as u8).collect(), vec![9u8; 5000]];
        let mut files = Vec::new();
        for (i, c) in contents.iter().enumerate() {
            let p = dir.join(format!("s{i}.bin"));
            std::fs::write(&p, c).unwrap();
            files.push((File::open(&p).unwrap(), c.len()));
        }
        let lens: Vec<usize> = contents.iter().map(Vec::len).collect();
        let (bases, len) = layout(&lens).unwrap();
        let m = map(&files, &bases, len).unwrap();
        assert_eq!(m.len(), len);
        for (c, &b) in contents.iter().zip(&bases) {
            assert!(&m[b..b + c.len()] == &c[..], "shard at {b} differs");
        }
        drop(m);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
