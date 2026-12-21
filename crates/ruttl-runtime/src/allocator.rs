use std::alloc::{alloc, dealloc, Layout};
use std::ptr::NonNull;

const DEFAULT_PAGE_BYTES: usize = 64 * 1024;
const CACHE_LINE_ALIGN: usize = 64;
const MIN_ALLOC_ALIGN: usize = 8;

#[inline(always)]
fn round_up_to_cache_line(size: usize) -> usize {
    let mask = CACHE_LINE_ALIGN - 1;
    size.max(CACHE_LINE_ALIGN)
        .checked_add(mask)
        .map(|v| v & !mask)
        .expect("arena page capacity overflow")
}

#[inline(always)]
fn align_padding(addr: usize, align: usize) -> usize {
    let rem = addr & (align - 1);
    if rem == 0 {
        0
    } else {
        align - rem
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ArenaStats {
    pub pages_allocated: usize,
    pub bytes_allocated: usize,
    pub alloc_count: usize,
}

struct ArenaPage {
    ptr: NonNull<u8>,
    layout: Layout,
}

impl ArenaPage {
    fn new(capacity: usize) -> Self {
        let cap = round_up_to_cache_line(capacity);
        let layout = Layout::from_size_align(cap, CACHE_LINE_ALIGN)
            .expect("valid cache-line aligned layout");
        // SAFETY: `layout` has non-zero size and power-of-two alignment.
        let raw = unsafe { alloc(layout) };
        let ptr = NonNull::new(raw).expect("arena page allocation failed");
        Self { ptr, layout }
    }

    #[inline(always)]
    fn start(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    #[inline(always)]
    fn end(&self) -> *mut u8 {
        // SAFETY: `self.layout.size()` is the exact allocated byte length of `self.ptr`.
        unsafe { self.ptr.as_ptr().add(self.layout.size()) }
    }

    #[inline(always)]
    fn capacity(&self) -> usize {
        self.layout.size()
    }
}

impl Drop for ArenaPage {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `self.layout` via `std::alloc::alloc`.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// Mimalloc-inspired page-segmented bump arena for fast, cache-line-aligned allocations.
pub struct BumpArena {
    // Cached cursor pointers into `pages[current_page]`.
    // Invariant: `ptr` is 8-byte aligned and `pages[current_page].start() <= ptr <= end == pages[current_page].end()`.
    ptr: *mut u8,
    end: *mut u8,
    pages: Vec<ArenaPage>,
    current_page: usize,
    page_size: usize,
    bytes_allocated: usize,
    alloc_count: usize,
}

impl BumpArena {
    pub fn new() -> Self {
        Self::with_page_size(DEFAULT_PAGE_BYTES)
    }

    pub fn with_page_size(page_size: usize) -> Self {
        let first = ArenaPage::new(page_size);
        let ptr = first.start();
        let end = first.end();
        let page_size = first.capacity();
        Self {
            ptr,
            end,
            pages: vec![first],
            current_page: 0,
            page_size,
            bytes_allocated: 0,
            alloc_count: 0,
        }
    }

    /// Allocates a mutable slice of `len` copies of `init` in the arena.
    #[inline(always)]
    pub fn alloc_slice_fill<T: Copy>(&mut self, len: usize, init: T) -> &mut [T] {
        if len == 0 {
            return &mut [];
        }
        if std::mem::size_of::<T>() == 0 {
            // SAFETY: `T` is zero-sized, so `NonNull::dangling()` is valid and aligned for any `len`.
            return unsafe { std::slice::from_raw_parts_mut(NonNull::dangling().as_ptr(), len) };
        }
        let ptr = self.alloc_typed::<T>(len);
        // SAFETY: `ptr` is valid for writes of `len` elements of `T` and properly aligned.
        unsafe {
            let uninit =
                std::slice::from_raw_parts_mut(ptr.cast::<std::mem::MaybeUninit<T>>(), len);
            uninit.fill(std::mem::MaybeUninit::new(init));
            std::slice::from_raw_parts_mut(ptr, len)
        }
    }

    /// Copies an existing slice into the arena and returns a mutable reference to it.
    #[inline(always)]
    pub fn alloc_slice_copy<T: Copy>(&mut self, src: &[T]) -> &mut [T] {
        let len = src.len();
        if len == 0 {
            return &mut [];
        }
        if std::mem::size_of::<T>() == 0 {
            // SAFETY: `T` is zero-sized, so `NonNull::dangling()` is valid and aligned for any `len`.
            return unsafe { std::slice::from_raw_parts_mut(NonNull::dangling().as_ptr(), len) };
        }
        let ptr = self.alloc_typed::<T>(len);
        // SAFETY: `ptr` is non-overlapping with `src`, aligned for `T`, and sized for `len` elements.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, len);
            std::slice::from_raw_parts_mut(ptr, len)
        }
    }

    #[inline(always)]
    fn alloc_typed<T>(&mut self, len: usize) -> *mut T {
        let elem_size = std::mem::size_of::<T>();
        let align = std::mem::align_of::<T>();
        // Avoid divide-by-zero when monomorphized for ZSTs (handled before calling).
        let divisor = if elem_size == 0 { 1 } else { elem_size };

        if align <= MIN_ALLOC_ALIGN {
            let avail = (self.end as usize) - (self.ptr as usize);
            if len <= avail / divisor {
                let bytes = len * elem_size;
                let advance = if elem_size.is_multiple_of(MIN_ALLOC_ALIGN) {
                    bytes
                } else {
                    (bytes + (MIN_ALLOC_ALIGN - 1)) & !(MIN_ALLOC_ALIGN - 1)
                };
                let p = self.ptr;
                // SAFETY: `avail` is a multiple of 8 and `bytes <= avail`, so `advance <= avail`.
                // Advancing via `ptr::add` stays within the active page and preserves provenance.
                self.ptr = unsafe { p.add(advance) };
                self.bytes_allocated += bytes;
                self.alloc_count += 1;
                return p.cast::<T>();
            }
            self.alloc_slow(len, elem_size, MIN_ALLOC_ALIGN).cast::<T>()
        } else {
            let cur = self.ptr as usize;
            let end = self.end as usize;
            let pad = align_padding(cur, align);
            let avail = end - cur;
            if pad <= avail && len <= (avail - pad) / divisor {
                let bytes = len * elem_size;
                let total = pad + bytes;
                let advance = if elem_size.is_multiple_of(MIN_ALLOC_ALIGN) {
                    total
                } else {
                    (total + (MIN_ALLOC_ALIGN - 1)) & !(MIN_ALLOC_ALIGN - 1)
                };
                // SAFETY: `pad <= advance <= avail`, so both `p` and `self.ptr` stay within
                // the active page bounds and preserve provenance.
                let p = unsafe { self.ptr.add(pad) };
                // SAFETY: `advance <= avail` keeps `self.ptr` within `[start, end]` and 8-byte aligned.
                self.ptr = unsafe { self.ptr.add(advance) };
                self.bytes_allocated += bytes;
                self.alloc_count += 1;
                return p.cast::<T>();
            }
            self.alloc_slow(len, elem_size, align).cast::<T>()
        }
    }

    #[cold]
    #[inline(never)]
    fn alloc_slow(&mut self, len: usize, elem_size: usize, align: usize) -> *mut u8 {
        let size = elem_size
            .checked_mul(len)
            .expect("allocation size overflow");
        let rounded_size = size
            .checked_add(MIN_ALLOC_ALIGN - 1)
            .map(|v| v & !(MIN_ALLOC_ALIGN - 1))
            .expect("allocation size overflow");

        // Try reusing an existing page if reset() was called previously.
        while self.current_page + 1 < self.pages.len() {
            self.current_page += 1;
            let page = &self.pages[self.current_page];
            let start = page.start();
            let end = page.end();
            let pad = align_padding(start as usize, align);
            let cap = page.capacity();
            if let Some(total) = pad.checked_add(rounded_size) {
                if total <= cap {
                    // SAFETY: `pad <= total <= cap`, so both pointers remain within `page`.
                    let p = unsafe { start.add(pad) };
                    // SAFETY: `total` is 8-byte aligned and `total <= cap`.
                    self.ptr = unsafe { start.add(total) };
                    self.end = end;
                    self.bytes_allocated += size;
                    self.alloc_count += 1;
                    return p;
                }
            }
        }

        let required = rounded_size
            .checked_add(align)
            .expect("allocation size overflow");
        let new_cap = self.page_size.max(required);
        let page = ArenaPage::new(new_cap);
        let start = page.start();
        let end = page.end();
        let pad = align_padding(start as usize, align);
        let total = pad + rounded_size;
        debug_assert!(total <= page.capacity());
        // SAFETY: `page.capacity() >= rounded_size + align` and `pad < align`, so `pad <= total <= page.capacity()`.
        let p = unsafe { start.add(pad) };
        // SAFETY: `total` is 8-byte aligned and `total <= page.capacity()`.
        self.ptr = unsafe { start.add(total) };
        self.end = end;
        self.pages.push(page);
        self.current_page = self.pages.len() - 1;
        self.bytes_allocated += size;
        self.alloc_count += 1;
        p
    }

    /// Resets the arena in O(1) without returning memory to the OS.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.current_page = 0;
        let first = &self.pages[0];
        self.ptr = first.start();
        self.end = first.end();
        self.bytes_allocated = 0;
        self.alloc_count = 0;
    }

    pub fn stats(&self) -> ArenaStats {
        ArenaStats {
            pages_allocated: self.pages.len(),
            bytes_allocated: self.bytes_allocated,
            alloc_count: self.alloc_count,
        }
    }
}

impl Default for BumpArena {
    fn default() -> Self {
        Self::new()
    }
}

/// Fixed-slot free-list slab pool for O(1) allocation and reuse of uniform objects.
pub struct SlabPool<T> {
    slots: Vec<Option<T>>,
    free_list: Vec<usize>,
}

impl<T> SlabPool<T> {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            slots: Vec::with_capacity(cap),
            free_list: Vec::new(),
        }
    }

    pub fn insert(&mut self, value: T) -> usize {
        if let Some(idx) = self.free_list.pop() {
            self.slots[idx] = Some(value);
            idx
        } else {
            let idx = self.slots.len();
            self.slots.push(Some(value));
            idx
        }
    }

    pub fn get(&self, handle: usize) -> Option<&T> {
        self.slots.get(handle).and_then(|s| s.as_ref())
    }

    pub fn get_mut(&mut self, handle: usize) -> Option<&mut T> {
        self.slots.get_mut(handle).and_then(|s| s.as_mut())
    }

    pub fn remove(&mut self, handle: usize) -> Option<T> {
        if let Some(slot) = self.slots.get_mut(handle) {
            if let Some(val) = slot.take() {
                self.free_list.push(handle);
                return Some(val);
            }
        }
        None
    }

    pub fn len(&self) -> usize {
        self.slots.len() - self.free_list.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
