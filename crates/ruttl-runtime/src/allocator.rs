use std::alloc::{alloc, dealloc, Layout};
use std::ptr::NonNull;

const DEFAULT_PAGE_BYTES: usize = 64 * 1024;
const CACHE_LINE_ALIGN: usize = 64;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ArenaStats {
    pub pages_allocated: usize,
    pub bytes_allocated: usize,
    pub alloc_count: usize,
}

struct ArenaPage {
    ptr: NonNull<u8>,
    layout: Layout,
    offset: usize,
}

impl ArenaPage {
    fn new(capacity: usize, align: usize) -> Self {
        let page_align = align.max(CACHE_LINE_ALIGN);
        let cap = capacity.max(page_align);
        let layout =
            Layout::from_size_align(cap, page_align).expect("valid aligned arena page layout");
        // SAFETY: `layout` has non-zero size and power-of-two alignment.
        let raw = unsafe { alloc(layout) };
        let ptr = NonNull::new(raw).expect("arena page allocation failed");
        Self {
            ptr,
            layout,
            offset: 0,
        }
    }

    fn alloc_aligned(&mut self, size: usize, align: usize) -> Option<NonNull<u8>> {
        // SAFETY: `self.offset <= self.layout.size()`, so `current` stays within or at the end of the page.
        let current = unsafe { self.ptr.as_ptr().add(self.offset) };
        let padding = current.align_offset(align);
        if padding == usize::MAX {
            return None;
        }
        let aligned_offset = self.offset.checked_add(padding)?;
        let end = aligned_offset.checked_add(size)?;
        if end > self.layout.size() {
            return None;
        }
        self.offset = end;
        // SAFETY: `aligned_offset <= self.layout.size()` within the allocated page.
        let ptr = unsafe { self.ptr.as_ptr().add(aligned_offset) };
        NonNull::new(ptr)
    }

    fn reset(&mut self) {
        self.offset = 0;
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
        let first = ArenaPage::new(page_size, CACHE_LINE_ALIGN);
        Self {
            pages: vec![first],
            current_page: 0,
            page_size: page_size.max(CACHE_LINE_ALIGN),
            bytes_allocated: 0,
            alloc_count: 0,
        }
    }

    /// Allocates a mutable slice of `len` copies of `init` in the arena.
    pub fn alloc_slice_fill<T: Copy>(&mut self, len: usize, init: T) -> &mut [T] {
        if len == 0 || std::mem::size_of::<T>() == 0 {
            // SAFETY: For empty slices and zero-sized types, `NonNull::dangling()` is non-null,
            // properly aligned for `T`, and valid for `len` elements without reading/writing memory.
            return unsafe {
                std::slice::from_raw_parts_mut(NonNull::<T>::dangling().as_ptr(), len)
            };
        }
        let layout = Layout::array::<T>(len).expect("allocation size overflow");
        let align = layout.align().max(8);
        let ptr = self.alloc_raw(layout.size(), align).cast::<T>();
        let raw = ptr.as_ptr();
        // SAFETY: `raw` is valid, aligned for `T`, and has capacity for `len` elements.
        // Every element is initialized before constructing `&mut [T]`.
        unsafe {
            for i in 0..len {
                raw.add(i).write(init);
            }
            std::slice::from_raw_parts_mut(raw, len)
        }
    }

    /// Copies an existing slice into the arena and returns a mutable reference to it.
    pub fn alloc_slice_copy<T: Copy>(&mut self, src: &[T]) -> &mut [T] {
        let len = src.len();
        if len == 0 || std::mem::size_of::<T>() == 0 {
            // SAFETY: For empty slices and zero-sized types, `NonNull::dangling()` is non-null,
            // properly aligned for `T`, and valid for `len` elements without reading/writing memory.
            return unsafe {
                std::slice::from_raw_parts_mut(NonNull::<T>::dangling().as_ptr(), len)
            };
        }
        let layout = Layout::array::<T>(len).expect("allocation size overflow");
        let align = layout.align().max(8);
        let ptr = self.alloc_raw(layout.size(), align).cast::<T>();
        // SAFETY: `ptr` is properly aligned for `T`, non-overlapping with `src`, and sized for `len` elements.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), ptr.as_ptr(), len);
            std::slice::from_raw_parts_mut(ptr.as_ptr(), len)
        }
    }

    fn alloc_raw(&mut self, size: usize, align: usize) -> NonNull<u8> {
        if let Some(ptr) = self.pages[self.current_page].alloc_aligned(size, align) {
            self.bytes_allocated += size;
            self.alloc_count += 1;
            return ptr;
        }
        // Try reusing an existing page if reset() was called previously.
        while self.current_page + 1 < self.pages.len() {
            self.current_page += 1;
            if let Some(ptr) = self.pages[self.current_page].alloc_aligned(size, align) {
                self.bytes_allocated += size;
                self.alloc_count += 1;
                return ptr;
            }
        }
        let page_align = align.max(CACHE_LINE_ALIGN);
        let new_cap = self.page_size.max(size);
        let mut page = ArenaPage::new(new_cap, page_align);
        let ptr = page
            .alloc_aligned(size, align)
            .expect("fresh page must satisfy allocation");
        self.pages.push(page);
        self.current_page = self.pages.len() - 1;
        self.bytes_allocated += size;
        self.alloc_count += 1;
        ptr
    }

    /// Resets all pages in O(pages) without returning memory to the OS.
    pub fn reset(&mut self) {
        for page in &mut self.pages {
            page.reset();
        }
        self.current_page = 0;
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU8;

    #[repr(align(256))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Align256 {
        value: u64,
    }

    #[repr(align(256))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Align256Zst;

    #[test]
    fn over_aligned_allocations_are_aligned_for_fill_and_copy() {
        let mut arena = BumpArena::with_page_size(256);

        // Misalign the current offset inside the first page before over-aligned requests.
        let prefix = arena.alloc_slice_fill(3, 0xABu8);
        assert_eq!(prefix, &[0xAB, 0xAB, 0xAB]);

        let filled = arena.alloc_slice_fill(4, Align256 { value: 77 });
        assert_eq!(filled.as_ptr() as usize % 256, 0);
        assert_eq!(filled.len(), 4);
        assert!(filled.iter().all(|v| v.value == 77));

        let src = [
            Align256 { value: 1 },
            Align256 { value: 2 },
            Align256 { value: 3 },
        ];
        let copied = arena.alloc_slice_copy(&src);
        assert_eq!(copied.as_ptr() as usize % 256, 0);
        assert_eq!(copied, &src);

        let pages_before_reset = arena.stats().pages_allocated;
        arena.reset();
        assert_eq!(arena.stats().bytes_allocated, 0);
        assert_eq!(arena.stats().alloc_count, 0);

        let reused = arena.alloc_slice_fill(2, Align256 { value: 99 });
        assert_eq!(reused.as_ptr() as usize % 256, 0);
        assert!(reused.iter().all(|v| v.value == 99));
        assert_eq!(arena.stats().pages_allocated, pages_before_reset);
    }

    #[test]
    fn over_aligned_zst_and_empty_slices_do_not_touch_arena_bytes() {
        let mut arena = BumpArena::with_page_size(128);

        let empty_aligned: &mut [Align256] = arena.alloc_slice_fill(0, Align256 { value: 1 });
        assert!(empty_aligned.is_empty());
        assert_eq!(empty_aligned.as_ptr() as usize % 256, 0);

        let empty_copy: &mut [Align256] = arena.alloc_slice_copy(&[]);
        assert!(empty_copy.is_empty());
        assert_eq!(empty_copy.as_ptr() as usize % 256, 0);

        let zst_fill = arena.alloc_slice_fill(16, Align256Zst);
        assert_eq!(zst_fill.len(), 16);
        assert_eq!(zst_fill.as_ptr() as usize % 256, 0);

        let zst_src = [Align256Zst; 8];
        let zst_copy = arena.alloc_slice_copy(&zst_src);
        assert_eq!(zst_copy.len(), 8);
        assert_eq!(zst_copy.as_ptr() as usize % 256, 0);

        assert_eq!(arena.stats().bytes_allocated, 0);
        assert_eq!(arena.stats().alloc_count, 0);
    }

    #[test]
    fn strict_validity_types_initialize_before_slice_creation() {
        let mut arena = BumpArena::with_page_size(128);

        // Poison the page with invalid bit patterns for `bool` (0xFF) and `NonZeroU8` (0x00).
        let _ = arena.alloc_slice_fill(64, 0xFFu8);
        arena.reset();
        let bools = arena.alloc_slice_fill(64, true);
        assert!(bools.iter().all(|&b| b));

        arena.reset();
        let _ = arena.alloc_slice_fill(64, 0x00u8);
        arena.reset();
        let nz = NonZeroU8::new(42).expect("non-zero");
        let nonzeros = arena.alloc_slice_fill(64, nz);
        assert!(nonzeros.iter().all(|&v| v == nz));

        let nz_src = [
            NonZeroU8::new(1).expect("non-zero"),
            NonZeroU8::new(2).expect("non-zero"),
            NonZeroU8::new(3).expect("non-zero"),
        ];
        let nz_copy = arena.alloc_slice_copy(&nz_src);
        assert_eq!(nz_copy, &nz_src);
    }

    #[test]
    #[should_panic(expected = "allocation size overflow")]
    fn alloc_slice_fill_panics_on_layout_overflow() {
        let mut arena = BumpArena::with_page_size(128);
        let _ = arena.alloc_slice_fill(usize::MAX, 1u64);
    }
}
