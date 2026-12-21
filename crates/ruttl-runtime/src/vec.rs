/// Zero-cost index token representing a verified in-bounds index `0 <= idx < len`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifiedIndex(usize);

impl VerifiedIndex {
    /// Creates a `VerifiedIndex` assuming the caller / Ruttl verifier has statically
    /// proven `index < target_slice.len()`.
    ///
    /// # Safety
    /// The caller must guarantee `index` is strictly less than the length of the
    /// collection it will index into.
    #[inline(always)]
    pub const unsafe fn assume_in_bounds(index: usize) -> Self {
        Self(index)
    }

    #[inline(always)]
    pub const fn raw(self) -> usize {
        self.0
    }
}

/// Contract-backed vector supporting both safe checked access and zero-cost
/// verifier-proven unchecked indexing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuttlVec<T> {
    inner: Vec<T>,
}

impl<T> RuttlVec<T> {
    pub fn new() -> Self {
        Self { inner: Vec::new() }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            inner: Vec::with_capacity(cap),
        }
    }

    pub fn from_vec(inner: Vec<T>) -> Self {
        Self { inner }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[inline(always)]
    pub fn push(&mut self, value: T) {
        self.inner.push(value);
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[T] {
        &self.inner
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.inner
    }

    /// Dynamically checks `index < self.len()` once and returns a `VerifiedIndex`.
    #[inline(always)]
    pub fn prove_index(&self, index: usize) -> Option<VerifiedIndex> {
        if index < self.inner.len() {
            Some(VerifiedIndex(index))
        } else {
            None
        }
    }

    /// Zero-overhead element read using a `VerifiedIndex`.
    ///
    /// # Safety
    /// `idx` must have been proven in bounds for `self` (either via `prove_index`
    /// or by the Ruttl static verifier).
    #[inline(always)]
    pub unsafe fn get_verified(&self, idx: VerifiedIndex) -> &T {
        debug_assert!(idx.0 < self.inner.len());
        // SAFETY: Caller guarantees `idx.0 < self.inner.len()`.
        unsafe { self.inner.get_unchecked(idx.0) }
    }

    /// Zero-overhead mutable element access using a `VerifiedIndex`.
    ///
    /// # Safety
    /// `idx` must have been proven in bounds for `self`.
    #[inline(always)]
    pub unsafe fn get_mut_verified(&mut self, idx: VerifiedIndex) -> &mut T {
        debug_assert!(idx.0 < self.inner.len());
        // SAFETY: Caller guarantees `idx.0 < self.inner.len()`.
        unsafe { self.inner.get_unchecked_mut(idx.0) }
    }
}

impl<T> Default for RuttlVec<T> {
    fn default() -> Self {
        Self::new()
    }
}
