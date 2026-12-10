//! When buffers that are reused from frame to frame give their capacity back.
//!
//! Frames reuse their buffers so a steady UI allocates nothing, but a buffer then keeps the
//! largest size it ever reached: a large view shown once, or a huge paste, would hold its memory
//! for the life of the application. [`ShrinkPolicy`] gives it back once use has stayed low for a
//! while, and never while a UI stays the same size.

/// How many uses in a row must stay at or below a quarter of a buffer's capacity before it
/// shrinks. Uses are frames for most buffers.
pub(crate) const SHRINK_AFTER_USES: u32 = 120;

/// Decides when a reused buffer gives capacity back: after [`SHRINK_AFTER_USES`] uses in a row
/// that each needed at most a quarter of its capacity, to twice the most any of them needed.
///
/// A buffer whose use stays within a factor of four of its capacity never shrinks, so a steady
/// UI never reallocates; after a spike, a buffer comes back to about twice what the UI uses.
/// Recording a use is a comparison and a counter, meant to run once per frame for each buffer.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ShrinkPolicy {
    low_uses: u32,
    peak: usize,
}

impl ShrinkPolicy {
    pub(crate) const fn new() -> Self {
        Self {
            low_uses: 0,
            peak: 0,
        }
    }

    /// Records a use that needed `used` of `capacity`, both in the same unit. Returns the
    /// capacity to shrink to when the buffer should shrink now. Buffers at or below
    /// `min_capacity` never shrink, nor below it.
    #[inline]
    pub(crate) fn record(
        &mut self,
        used: usize,
        capacity: usize,
        min_capacity: usize,
    ) -> Option<usize> {
        if capacity <= min_capacity || used.saturating_mul(4) > capacity {
            self.low_uses = 0;
            self.peak = 0;
            return None;
        }
        self.peak = self.peak.max(used);
        self.low_uses += 1;
        if self.low_uses < SHRINK_AFTER_USES {
            return None;
        }
        let target = self.peak.saturating_mul(2).max(min_capacity);
        *self = Self::default();
        Some(target)
    }

    /// Clears `vec` after a use that filled it to its current length, and shrinks its capacity
    /// when the policy says so. Vectors of at most `MIN_SHRINK_BYTES` never shrink.
    #[inline]
    pub(crate) fn clear_vec<T>(&mut self, vec: &mut Vec<T>) {
        let used = vec.len();
        vec.clear();
        if let Some(target) = self.record(used, vec.capacity(), min_capacity::<T>()) {
            vec.shrink_to(target);
        }
    }
}

/// Buffers that hold at most this many bytes are not worth shrinking.
pub(crate) const MIN_SHRINK_BYTES: usize = 64 * 1024;

/// The capacity, in elements of `T`, below which a vector is not worth shrinking.
#[inline]
pub(crate) const fn min_capacity<T>() -> usize {
    MIN_SHRINK_BYTES
        / if size_of::<T>() == 0 {
            1
        } else {
            size_of::<T>()
        }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steady_use_never_shrinks() {
        let mut policy = ShrinkPolicy::default();
        for _ in 0..10 * SHRINK_AFTER_USES {
            // A quarter and a bit: close to the threshold, but above it.
            assert_eq!(policy.record(260, 1000, 0), None);
        }
    }

    #[test]
    fn low_use_shrinks_after_enough_uses_to_twice_the_peak() {
        let mut policy = ShrinkPolicy::default();
        for use_index in 0..SHRINK_AFTER_USES - 1 {
            let used = if use_index == 10 { 200 } else { 100 };
            assert_eq!(policy.record(used, 1000, 0), None);
        }
        assert_eq!(policy.record(100, 1000, 0), Some(400));
    }

    #[test]
    fn a_busy_use_restarts_the_count() {
        let mut policy = ShrinkPolicy::default();
        for _ in 0..SHRINK_AFTER_USES - 1 {
            assert_eq!(policy.record(10, 1000, 0), None);
        }
        assert_eq!(policy.record(900, 1000, 0), None);
        for _ in 0..SHRINK_AFTER_USES - 1 {
            assert_eq!(policy.record(10, 1000, 0), None);
        }
        assert_eq!(policy.record(10, 1000, 0), Some(20));
    }

    #[test]
    fn small_buffers_never_shrink() {
        let mut policy = ShrinkPolicy::default();
        for _ in 0..2 * SHRINK_AFTER_USES {
            assert_eq!(policy.record(0, 64, 64), None);
        }
        for _ in 0..SHRINK_AFTER_USES - 1 {
            assert_eq!(policy.record(0, 1000, 64), None);
        }
        assert_eq!(policy.record(0, 1000, 64), Some(64));
    }

    #[test]
    fn clear_vec_shrinks_a_vector_after_a_spike() {
        let mut policy = ShrinkPolicy::default();
        let mut vec = vec![0u64; 100_000];
        policy.clear_vec(&mut vec);
        let spike_capacity = vec.capacity();
        for _ in 0..SHRINK_AFTER_USES {
            vec.resize(1_000, 0);
            policy.clear_vec(&mut vec);
        }
        assert!(vec.is_empty());
        assert!(vec.capacity() < spike_capacity / 4);
        assert!(vec.capacity() >= min_capacity::<u64>());
        // The shrunk vector holds a steady use without shrinking or growing again.
        let steady_capacity = vec.capacity();
        for _ in 0..2 * SHRINK_AFTER_USES {
            vec.resize(1_000, 0);
            policy.clear_vec(&mut vec);
            assert_eq!(vec.capacity(), steady_capacity);
        }
    }
}
