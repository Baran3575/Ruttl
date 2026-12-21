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
    fn new(capacity: usize) -> Self {
        let cap = capacity.max(CACHE_LINE_ALIGN);
        let layout = Layout::from_size_align(cap, CACHE_LINE_ALIGN)
            .expect("valid cache-line aligned layout");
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
        let aligned_offset = (self.offset + align - 1) & !(align - 1);
        let end = aligned_offset.checked_add(size)?;
        if end > self.layout.size() {
            return None;
        }
        self.offset = end;
        // SAFETY: `aligned_offset < self.layout.size()` within the allocated page.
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
        let first = ArenaPage::new(page_size);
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
        if len == 0 {
            return &mut [];
        }
        let size = std::mem::size_of::<T>()
            .checked_mul(len)
            .expect("allocation size overflow");
        let align = std::mem::align_of::<T>().max(8);
        let ptr = self.alloc_raw(size, align).cast::<T>();
        // SAFETY: `ptr` is valid, aligned for `T`, and has capacity for `len` elements.
        let slice = unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr(), len) };
        slice.fill(init);
        slice
    }

    /// Copies an existing slice into the arena and returns a mutable reference to it.
    pub fn alloc_slice_copy<T: Copy>(&mut self, src: &[T]) -> &mut [T] {
        if src.is_empty() {
            return &mut [];
        }
        let size = std::mem::size_of_val(src);
        let align = std::mem::align_of::<T>().max(8);
        let ptr = self.alloc_raw(size, align).cast::<T>();
        // SAFETY: `ptr` is non-overlapping with `src` and sized for `src.len()` elements.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), ptr.as_ptr(), src.len());
            std::slice::from_raw_parts_mut(ptr.as_ptr(), src.len())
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
        let new_cap = self.page_size.max(size + align);
        let mut page = ArenaPage::new(new_cap);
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
