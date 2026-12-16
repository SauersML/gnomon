//! How much memory a run may plan with, and what it says about it.

/// The share of the memory that a run plans with, in tenths.
const SHARE: u64 = 7;

#[derive(Debug, Clone, Copy)]
pub struct MemoryBudget {
    max_ram_bytes: usize,
    resident_bytes: usize,
}

impl Default for MemoryBudget {
    fn default() -> Self {
        let (total, available, siblings) = crate::memory::memory_share("gnomon");
        let max_ram_bytes = share_of(available, total, siblings);
        // Free pages the allocator kept from preparation are not held: return them first, so the
        // reading counts what this process holds, not what its allocator happened to keep.
        crate::memory::release_free_heap();
        let resident_bytes = usize::try_from(crate::memory::resident_bytes()).unwrap_or(usize::MAX);
        Self { max_ram_bytes, resident_bytes }
    }
}

impl MemoryBudget {
    /// A budget of `max_ram_bytes` read while this process held `resident_bytes`, as a test
    /// states the memory a run plans against.
    #[cfg(test)]
    pub(crate) fn of(max_ram_bytes: usize, resident_bytes: usize) -> Self {
        Self { max_ram_bytes, resident_bytes }
    }

    #[inline]
    pub fn max_ram_bytes(self) -> usize {
        self.max_ram_bytes
    }

    /// What this process held when the budget was read, which the budget itself does not charge.
    #[inline]
    pub fn resident_bytes(self) -> usize {
        self.resident_bytes
    }
}

/// The share of the memory that is free, or of the part of all memory that falls to each of the
/// `siblings` that run at once, whichever is smaller. Siblings that start together each see memory
/// free that the others will take, and their parts of the whole don't change as they do.
fn share_of(available: u64, total: u64, siblings: u64) -> usize {
    let share = |bytes: u64| bytes.saturating_mul(SHARE) / 10;
    usize::try_from(share(available).min(share(total) / siblings.max(1))).unwrap_or(usize::MAX).max(1)
}

/// The stack a thread scoring starts may touch: std's default for a spawned thread, 2 MiB, or
/// `RUST_MIN_STACK` when it is set. Its pages count toward the peak like any other.
pub(crate) fn thread_stack_bytes() -> usize {
    std::env::var("RUST_MIN_STACK")
        .ok()
        .and_then(|bytes| bytes.parse().ok())
        .unwrap_or(2 << 20)
}

pub fn format_bytes(bytes: usize) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    const TIB: f64 = GIB * 1024.0;
    let b = bytes as f64;
    if b >= TIB {
        format!("{:.2} TiB", b / TIB)
    } else if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.2} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.2} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use super::share_of;

    #[test]
    fn zero_free_memory_never_grants_an_emergency_allocation() {
        assert_eq!(share_of(0, 512 << 30, 1), 1);
        assert_eq!(share_of(512 << 30, 0, 1), 1);
        assert_eq!(share_of(1000, 10000, 2), 700);
        assert_eq!(share_of(9000, 10000, 10), 700);
    }
}
