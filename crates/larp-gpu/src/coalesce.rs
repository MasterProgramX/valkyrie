//! Vertical Slice #4 (Pilar 2): safe inter-phase command-list submission
//! coalescing.
//!
//! RAGE splits a frame across dozens of small `enqueue_lists` (`0x002A42D0`)
//! submissions from `gctx_kick_q`, `gctx_end_phase_submit`, and `0x0248480B`.
//! Each title `ID3D12CommandQueue::ExecuteCommandLists` call normally triggers
//! a full `Host::submit` + `ExecuteCommandLists` + `Signal` round-trip.
//!
//! This module coalesces contiguous, dependency-free submissions on the **same
//! queue** into a single `Host::execute_late` batch while enforcing a strict
//! synchronization lock:
//!
//! - **Immediate flush boundaries (never deferred across):**
//!   1. Fence `Signal` / `Signal2X` (`queue::signal`, `fence::signal`)
//!   2. Fence `Wait` (`queue::wait`, blocking `fence::set_event_on_completion`)
//!   3. `Present` (`queue::present`)
//!   4. Queue switches (`Direct` vs `Compute` vs `Copy`, or different title queue)
//!   5. CPU readbacks, open buffer-object write locks, or `Step::Run` (`backs`,
//!      `readbacks`, `open_uses`, `Step::Run`)
//!   6. GPU queries, timestamps, and bottom-of-pipe writes (`writes`,
//!      `ends_at_write`)
//!   7. Critical setup/pipeline sync barriers (`repeat().syncs`)
//!   8. Memory value waits (`cut_list`, unmet `Held::Value`, `late_met`)
//!   9. Explicit host settles (`host::settle_now`, `host::settle_for_fence`)
//!   10. Queue destruction (`queue::release`)
//!   11. Bounded batch caps (`MAX_COALESCED_LISTS`, `MAX_COALESCED_BATCHES`)
//!
//! Controlled by `LARP_RE_SLICE4=1` (default ON; disable with `=0`/`false`/`off`/`no`)
//! and subordinate granular switch `LARP_SUBMIT_COALESCE=0|1`.
//! Zero modifications to descriptor tables (`t252`/`t253`), pipeline states,
//! or shaders.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Maximum host command lists combined into a single coalesced submission.
/// Kept well below `LATE_MOST` (256) to preserve GPU pipeline headroom.
pub(crate) const MAX_COALESCED_LISTS: usize = 24;

/// Maximum consecutive title submissions combined into a single coalesced
/// `ExecuteCommandLists` call.
pub(crate) const MAX_COALESCED_BATCHES: usize = 8;

/// Parses the Vertical Slice #4 master switch (`LARP_RE_SLICE4`) together with
/// its granular switch (`LARP_SUBMIT_COALESCE`). Both default to enabled (`1`).
pub(crate) fn parse_re_slice4_switch(master: Option<&str>, specific: Option<&str>) -> bool {
    let on = |v: Option<&str>| {
        !matches!(
            v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
            Some("0" | "false" | "off" | "no")
        )
    };
    on(master) && on(specific)
}

/// Whether Vertical Slice #4 submission coalescing is enabled
/// (`LARP_RE_SLICE4` + `LARP_SUBMIT_COALESCE`, default on).
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = parse_re_slice4_switch(
            std::env::var("LARP_RE_SLICE4").ok().as_deref(),
            std::env::var("LARP_SUBMIT_COALESCE").ok().as_deref(),
        );
        tracing::info!(
            enabled = on,
            max_lists = MAX_COALESCED_LISTS,
            max_batches = MAX_COALESCED_BATCHES,
            "LARP_RE_SLICE4: safe inter-phase command-list submission coalescing"
        );
        on
    })
}

/// Parses `LARP_RE_ASYNC_READBACK` (Slice #11 Exp. 4: allow continuous 2-frame-lagged
/// GPU->CPU readbacks like water/wind queries to coalesce across contiguous same-queue
/// submissions until the next fence Signal/Wait/Present/QueryOrWrite/SyncBarrier).
/// Default ON (`true`); set `0`/`false`/`off`/`no` to flush immediately on any readback.
pub(crate) fn parse_async_readback(env: Option<&str>) -> bool {
    !matches!(
        env.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

pub(crate) fn async_readback_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_async_readback(std::env::var("LARP_RE_ASYNC_READBACK").ok().as_deref());
        tracing::info!(
            enabled = on,
            "LARP_RE_ASYNC_READBACK: async GPU->CPU readback coalescing (unblocks LARP_RE_SLICE4)"
        );
        on
    })
}

/// Synchronization traits of a title submission, inspected from its `HostList`s
/// before deciding whether it can be buffered or must flush immediately.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SubmissionTraits {
    /// Bottom-of-pipe writes, GPU/system timestamps, or query answers
    /// (`deferred.writes` non-empty or `ends_at_write`).
    pub has_writes_or_queries: bool,
    /// CPU readbacks (`deferred.backs` / `deferred.readbacks`), open write
    /// locks (`deferred.open_uses`), or title-memory CPU callbacks (`Step::Run`).
    pub has_readback: bool,
    /// Critical setup/pipeline sync (`repeat().syncs`) that orders behind all
    /// prior work on the other host queue (`WHY_SETUP`).
    pub has_sync_barrier: bool,
}

impl SubmissionTraits {
    /// Combines traits across all lists in a submission.
    #[inline]
    pub(crate) fn merge(self, other: Self) -> Self {
        Self {
            has_writes_or_queries: self.has_writes_or_queries || other.has_writes_or_queries,
            has_readback: self.has_readback || other.has_readback,
            has_sync_barrier: self.has_sync_barrier || other.has_sync_barrier,
        }
    }

    /// Extracts combined traits from a slice of detached host lists.
    pub(crate) fn of_detached(lists: &[crate::list::Detached]) -> Self {
        lists
            .iter()
            .fold(Self::default(), |acc, d| acc.merge(d.host().submission_traits()))
    }
}

/// Why a coalesced batch was flushed to `Host::execute_late`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum FlushReason {
    Signal = 0,
    Wait = 1,
    Present = 2,
    QueueSwitch = 3,
    Readback = 4,
    QueryOrWrite = 5,
    SyncBarrier = 6,
    ValueWait = 7,
    Settle = 8,
    BatchLimit = 9,
    QueueRelease = 10,
    Disabled = 11,
}

impl FlushReason {
    const COUNT: usize = 12;
}

/// Diagnostic counters (since last frame-rate report).
static ORIG_SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
static FUSED_SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
static HELD_MERGED: AtomicU64 = AtomicU64::new(0);
static FLUSHES: [AtomicU64; FlushReason::COUNT] = [const { AtomicU64::new(0) }; FlushReason::COUNT];

/// Records a batch of `merged` original `Held::Run` submissions coalesced into
/// one `Host::execute_late` inside `queue::release_held`.
pub(crate) fn record_held_submission(orig_count: u64) {
    if orig_count == 0 {
        return;
    }
    ORIG_SUBMISSIONS.fetch_add(orig_count, Ordering::Relaxed);
    FUSED_SUBMISSIONS.fetch_add(1, Ordering::Relaxed);
    if orig_count > 1 {
        HELD_MERGED.fetch_add(orig_count - 1, Ordering::Relaxed);
    }
}

/// Diagnostics report line printed per frame interval alongside `queues::line`.
pub(crate) fn line(frames: f64) {
    let orig = ORIG_SUBMISSIONS.swap(0, Ordering::Relaxed);
    let fused = FUSED_SUBMISSIONS.swap(0, Ordering::Relaxed);
    let held = HELD_MERGED.swap(0, Ordering::Relaxed);
    let flushes = FLUSHES.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if orig == 0 && fused == 0 {
        return;
    }
    let saved = orig.saturating_sub(fused);
    let orig_f = orig as f64 / frames;
    let fused_f = fused as f64 / frames;
    let saved_f = saved as f64 / frames;
    let held_f = held as f64 / frames;
    let pct = if orig > 0 { (saved as f64 * 100.0) / orig as f64 } else { 0.0 };
    tracing::debug!(
        "  submit coalescing (LARP_RE_SLICE4={}): {:.1} orig -> {:.1} ExecuteCommandLists/frame \
         ({:.1} saved, {:.1}%; {:.1} from held-part merges); flushes: signal {}, wait {}, present {}, \
         queue_switch {}, readback {}, query/write {}, sync_barrier {}, value_wait {}, settle {}, \
         batch_limit {}",
        if enabled() { 1 } else { 0 },
        orig_f,
        fused_f,
        saved_f,
        pct,
        held_f,
        flushes[FlushReason::Signal as usize],
        flushes[FlushReason::Wait as usize],
        flushes[FlushReason::Present as usize],
        flushes[FlushReason::QueueSwitch as usize],
        flushes[FlushReason::Readback as usize],
        flushes[FlushReason::QueryOrWrite as usize],
        flushes[FlushReason::SyncBarrier as usize],
        flushes[FlushReason::ValueWait as usize],
        flushes[FlushReason::Settle as usize],
        flushes[FlushReason::BatchLimit as usize],
    );
}

/// A ready-to-submit batch emitted by [`Coalescer`].
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ReadyBatch<L> {
    pub queue_ptr: usize,
    pub title_kind: u32,
    pub host_queue: usize,
    pub lists: Vec<L>,
    pub order: Vec<usize>,
    pub after: [u64; 2],
    pub orig_submissions: u64,
    pub reason: FlushReason,
}

/// Pending buffered submission awaiting either a contiguous same-queue merge or
/// a synchronization flush boundary.
struct Pending<L> {
    queue_ptr: usize,
    title_kind: u32,
    host_queue: usize,
    lists: Vec<L>,
    order: Vec<usize>,
    after: [u64; 2],
    orig_submissions: u64,
}

/// Generic, deterministic command-list submission coalescer.
///
/// Generic over the list item type `L` (`crate::list::Detached` in production,
/// lightweight tokens in unit tests) so every synchronization boundary can be
/// unit-tested without a live D3D12 device.
pub(crate) struct Coalescer<L> {
    pending: Option<Pending<L>>,
    max_lists: usize,
    max_batches: usize,
    pub(crate) orig_submissions: u64,
    pub(crate) fused_submissions: u64,
    pub(crate) flushes: [u64; FlushReason::COUNT],
}

impl<L> Coalescer<L> {
    pub(crate) const fn new(max_lists: usize, max_batches: usize) -> Self {
        Self {
            pending: None,
            max_lists,
            max_batches,
            orig_submissions: 0,
            fused_submissions: 0,
            flushes: [0; FlushReason::COUNT],
        }
    }

    /// Whether a buffered submission is currently pending.
    #[cfg(test)]
    pub(crate) fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    /// Number of `ExecuteCommandLists` calls saved so far.
    #[cfg(test)]
    pub(crate) fn saved(&self) -> u64 {
        self.orig_submissions.saturating_sub(self.fused_submissions)
    }

    /// Flushes any pending submission for `reason`.
    pub(crate) fn flush(&mut self, reason: FlushReason) -> Option<ReadyBatch<L>> {
        let p = self.pending.take()?;
        self.fused_submissions += 1;
        self.flushes[reason as usize] += 1;
        Some(ReadyBatch {
            queue_ptr: p.queue_ptr,
            title_kind: p.title_kind,
            host_queue: p.host_queue,
            lists: p.lists,
            order: p.order,
            after: p.after,
            orig_submissions: p.orig_submissions,
            reason,
        })
    }

    /// Pushes an incoming submission and returns 0, 1, or 2 ready batches that
    /// must be executed immediately (in order).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push(
        &mut self,
        coalesce_on: bool,
        queue_ptr: usize,
        title_kind: u32,
        host_queue: usize,
        lists: Vec<L>,
        order: Vec<usize>,
        after: [u64; 2],
        traits: SubmissionTraits,
    ) -> Vec<ReadyBatch<L>> {
        let mut ready = Vec::new();
        if order.is_empty() {
            return ready;
        }
        self.orig_submissions += 1;

        if !coalesce_on {
            if let Some(prev) = self.flush(FlushReason::Disabled) {
                ready.push(prev);
            }
            self.fused_submissions += 1;
            self.flushes[FlushReason::Disabled as usize] += 1;
            ready.push(ReadyBatch {
                queue_ptr,
                title_kind,
                host_queue,
                lists,
                order,
                after,
                orig_submissions: 1,
                reason: FlushReason::Disabled,
            });
            return ready;
        }

        // Check whether existing pending batch must flush BEFORE accepting incoming.
        if let Some(p) = &self.pending {
            if p.queue_ptr != queue_ptr || p.host_queue != host_queue || p.title_kind != title_kind {
                if let Some(prev) = self.flush(FlushReason::QueueSwitch) {
                    ready.push(prev);
                }
            } else if traits.has_sync_barrier {
                // `repeat().syncs` forces the entire submission behind the other
                // queue (`WHY_SETUP`); flush prior work first so it is not stalled.
                if let Some(prev) = self.flush(FlushReason::SyncBarrier) {
                    ready.push(prev);
                }
            } else if p.lists.len() + lists.len() > self.max_lists
                || p.orig_submissions >= self.max_batches as u64
            {
                if let Some(prev) = self.flush(FlushReason::BatchLimit) {
                    ready.push(prev);
                }
            }
        }

        // Merge into pending if still present (same queue, no sync barrier, fits cap).
        if let Some(p) = &mut self.pending {
            let base = p.lists.len();
            p.lists.extend(lists);
            p.order.extend(order.into_iter().map(|i| i + base));
            p.after = [p.after[0].max(after[0]), p.after[1].max(after[1])];
            p.orig_submissions += 1;

            // End-of-submission hazards flush the merged batch immediately so the
            // title never observes a stalled readback/query/bottom-of-pipe write.
            if traits.has_readback {
                if let Some(batch) = self.flush(FlushReason::Readback) {
                    ready.push(batch);
                }
            } else if traits.has_writes_or_queries {
                if let Some(batch) = self.flush(FlushReason::QueryOrWrite) {
                    ready.push(batch);
                }
            } else if p.lists.len() >= self.max_lists || p.orig_submissions >= self.max_batches as u64 {
                if let Some(batch) = self.flush(FlushReason::BatchLimit) {
                    ready.push(batch);
                }
            }
            return ready;
        }

        // No pending batch: either emit immediately if hazardous/full, or buffer.
        let immediate_reason = if traits.has_sync_barrier {
            Some(FlushReason::SyncBarrier)
        } else if traits.has_readback {
            Some(FlushReason::Readback)
        } else if traits.has_writes_or_queries {
            Some(FlushReason::QueryOrWrite)
        } else if lists.len() >= self.max_lists {
            Some(FlushReason::BatchLimit)
        } else {
            None
        };

        if let Some(reason) = immediate_reason {
            self.fused_submissions += 1;
            self.flushes[reason as usize] += 1;
            ready.push(ReadyBatch {
                queue_ptr,
                title_kind,
                host_queue,
                lists,
                order,
                after,
                orig_submissions: 1,
                reason,
            });
        } else {
            self.pending = Some(Pending {
                queue_ptr,
                title_kind,
                host_queue,
                lists,
                order,
                after,
                orig_submissions: 1,
            });
        }

        ready
    }
}

/// Wrapper asserting `Send` for `Coalescer<Detached>`: D3D12 COM command lists
/// and resources inside `Detached` are free-threaded and already cross threads
/// via `host::Line` (`unsafe impl Send for Line`) and `queue::Held`.
struct SendCoalescer(Coalescer<crate::list::Detached>);
// SAFETY: all COM pointers in `Detached` are free-threaded D3D12 objects,
// serialized exclusively under `GLOBAL`.
unsafe impl Send for SendCoalescer {}

/// Global production coalescer.
///
/// Lock hierarchy (strictly acyclic):
/// `queue::RELEASING` -> `Queue::held` -> `GLOBAL` -> `Host::submitted` -> `host::LINE`.
/// Holding `GLOBAL` across `host.execute_late` guarantees that any concurrent
/// `flush(Signal | Wait | Present | Settle)` cannot overtake a flushing batch
/// before it joins `host::LINE`.
static GLOBAL: Mutex<SendCoalescer> =
    Mutex::new(SendCoalescer(Coalescer::new(MAX_COALESCED_LISTS, MAX_COALESCED_BATCHES)));

fn dispatch_ready(host: &crate::host::Host, batch: ReadyBatch<crate::list::Detached>) {
    ORIG_SUBMISSIONS.fetch_add(batch.orig_submissions, Ordering::Relaxed);
    FUSED_SUBMISSIONS.fetch_add(1, Ordering::Relaxed);
    FLUSHES[batch.reason as usize].fetch_add(1, Ordering::Relaxed);
    host.execute_late(batch.lists, batch.order, batch.host_queue, batch.after);
}

/// Submits a detached, wait-free batch through the Vertical Slice #4 coalescer.
/// Safe contiguous submissions on the same queue are merged; any synchronization
/// hazard flushes immediately.
pub(crate) fn submit_or_buffer(
    host: &crate::host::Host,
    queue_ptr: usize,
    title_kind: u32,
    host_queue: usize,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    after: [u64; 2],
) {
    if order.is_empty() {
        crate::list::recycle(lists, &order);
        return;
    }
    let on = enabled();
    if !on {
        // Fast path when LARP_RE_SLICE4=0: flush any leftover (if any) and run 1:1.
        flush(FlushReason::Disabled);
        ORIG_SUBMISSIONS.fetch_add(1, Ordering::Relaxed);
        FUSED_SUBMISSIONS.fetch_add(1, Ordering::Relaxed);
        host.execute_late(lists, order, host_queue, after);
        return;
    }
    let traits = SubmissionTraits::of_detached(&lists);
    let mut coalescer = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let ready = coalescer.0.push(true, queue_ptr, title_kind, host_queue, lists, order, after, traits);
    for batch in ready {
        dispatch_ready(host, batch);
    }
}

/// Flushes any pending coalesced submission immediately before a synchronization
/// boundary (`Signal`, `Wait`, `Present`, `QueueSwitch`, `Settle`, `ValueWait`,
/// `QueueRelease`).
pub(crate) fn flush(reason: FlushReason) {
    let mut coalescer = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(batch) = coalescer.0.flush(reason) else {
        return;
    };
    if let Some(host) = crate::host::host() {
        dispatch_ready(host, batch);
    } else {
        crate::list::recycle(batch.lists, &batch.order);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const Q_DIRECT: usize = 0x1000;
    const Q_COMPUTE: usize = 0x2000;
    const Q_COPY: usize = 0x3000;

    const KIND_DIRECT: u32 = 0;
    const KIND_COMPUTE: u32 = 2;
    const KIND_COPY: u32 = 3;

    const HOST_GFX: usize = crate::queues::GRAPHICS;
    const HOST_CMP: usize = crate::queues::COMPUTE;

    #[test]
    fn parse_switch_defaults_and_overrides() {
        assert!(parse_re_slice4_switch(None, None));
        assert!(parse_re_slice4_switch(Some("1"), None));
        assert!(parse_re_slice4_switch(Some("true"), Some("on")));
        assert!(!parse_re_slice4_switch(Some("0"), None));
        assert!(!parse_re_slice4_switch(Some("false"), Some("1")));
        assert!(!parse_re_slice4_switch(Some("off"), Some("1")));
        assert!(!parse_re_slice4_switch(Some("no"), Some("1")));
        assert!(!parse_re_slice4_switch(Some("1"), Some("0")));
        assert!(!parse_re_slice4_switch(None, Some("off")));
    }

    #[test]
    fn coalesces_contiguous_same_queue_lists_and_preserves_order() {
        let mut c = Coalescer::<u32>::new(24, 8);
        let plain = SubmissionTraits::default();

        // 3 consecutive phase kicks on the same Direct queue: buffered, 0 ExecuteCommandLists yet.
        assert!(c.push(true, Q_DIRECT, KIND_DIRECT, HOST_GFX, vec![10, 11], vec![0, 1], [0, 0], plain).is_empty());
        assert!(c.push(true, Q_DIRECT, KIND_DIRECT, HOST_GFX, vec![20], vec![0], [5, 0], plain).is_empty());
        assert!(c.push(true, Q_DIRECT, KIND_DIRECT, HOST_GFX, vec![30, 31], vec![1, 0], [0, 9], plain).is_empty());
        assert!(c.has_pending());

        // Present flushes all 3 submissions as ONE ExecuteCommandLists batch.
        let batch = c.flush(FlushReason::Present).expect("pending batch must flush on Present");
        assert!(!c.has_pending());
        assert_eq!(batch.lists, vec![10, 11, 20, 30, 31]);
        assert_eq!(batch.order, vec![0, 1, 2, 4, 3]);
        assert_eq!(batch.after, [5, 9]);
        assert_eq!(batch.orig_submissions, 3);
        assert_eq!(batch.reason, FlushReason::Present);
        assert_eq!(c.orig_submissions, 3);
        assert_eq!(c.fused_submissions, 1);
        assert_eq!(c.saved(), 2);
    }

    #[test]
    fn mandatory_flush_on_signal_wait_and_present() {
        let mut c = Coalescer::<u32>::new(24, 8);
        let plain = SubmissionTraits::default();

        // Signal boundary
        assert!(c.push(true, Q_DIRECT, KIND_DIRECT, HOST_GFX, vec![1], vec![0], [0, 0], plain).is_empty());
        let b1 = c.flush(FlushReason::Signal).expect("Signal must flush");
        assert_eq!(b1.lists, vec![1]);
        assert_eq!(b1.reason, FlushReason::Signal);

        // Wait boundary
        assert!(c.push(true, Q_DIRECT, KIND_DIRECT, HOST_GFX, vec![2], vec![0], [0, 0], plain).is_empty());
        let b2 = c.flush(FlushReason::Wait).expect("Wait must flush");
        assert_eq!(b2.lists, vec![2]);
        assert_eq!(b2.reason, FlushReason::Wait);

        // Present boundary
        assert!(c.push(true, Q_DIRECT, KIND_DIRECT, HOST_GFX, vec![3], vec![0], [0, 0], plain).is_empty());
        let b3 = c.flush(FlushReason::Present).expect("Present must flush");
        assert_eq!(b3.lists, vec![3]);
        assert_eq!(b3.reason, FlushReason::Present);

        assert_eq!(c.flushes[FlushReason::Signal as usize], 1);
        assert_eq!(c.flushes[FlushReason::Wait as usize], 1);
        assert_eq!(c.flushes[FlushReason::Present as usize], 1);
    }

    #[test]
    fn mandatory_flush_on_queue_switch_direct_compute_copy() {
        let mut c = Coalescer::<u32>::new(24, 8);
        let plain = SubmissionTraits::default();

        // Direct buffered
        assert!(c.push(true, Q_DIRECT, KIND_DIRECT, HOST_GFX, vec![1], vec![0], [0, 0], plain).is_empty());

        // Switching to Compute flushes Direct immediately and buffers Compute
        let r1 = c.push(true, Q_COMPUTE, KIND_COMPUTE, HOST_CMP, vec![2], vec![0], [0, 0], plain);
        assert_eq!(r1.len(), 1);
        assert_eq!(r1[0].host_queue, HOST_GFX);
        assert_eq!(r1[0].lists, vec![1]);
        assert_eq!(r1[0].reason, FlushReason::QueueSwitch);

        // Switching to Copy flushes Compute immediately and buffers Copy
        let r2 = c.push(true, Q_COPY, KIND_COPY, HOST_GFX, vec![3], vec![0], [0, 0], plain);
        assert_eq!(r2.len(), 1);
        assert_eq!(r2[0].host_queue, HOST_CMP);
        assert_eq!(r2[0].lists, vec![2]);
        assert_eq!(r2[0].reason, FlushReason::QueueSwitch);

        // Switching back to Direct flushes Copy immediately
        let r3 = c.push(true, Q_DIRECT, KIND_DIRECT, HOST_GFX, vec![4], vec![0], [0, 0], plain);
        assert_eq!(r3.len(), 1);
        assert_eq!(r3[0].title_kind, KIND_COPY);
        assert_eq!(r3[0].lists, vec![3]);
        assert_eq!(r3[0].reason, FlushReason::QueueSwitch);
    }

    #[test]
    fn mandatory_flush_on_readback_and_query_or_write() {
        let mut c = Coalescer::<u32>::new(24, 8);
        let plain = SubmissionTraits::default();
        let readback = SubmissionTraits { has_readback: true, ..Default::default() };
        let query = SubmissionTraits { has_writes_or_queries: true, ..Default::default() };

        // Plain list followed by readback list on same queue -> merges and flushes immediately!
        assert!(c.push(true, Q_DIRECT, KIND_DIRECT, HOST_GFX, vec![1], vec![0], [0, 0], plain).is_empty());
        let r1 = c.push(true, Q_DIRECT, KIND_DIRECT, HOST_GFX, vec![2], vec![0], [0, 0], readback);
        assert_eq!(r1.len(), 1);
        assert_eq!(r1[0].lists, vec![1, 2]);
        assert_eq!(r1[0].reason, FlushReason::Readback);
        assert!(!c.has_pending());

        // Standalone query/timestamp/BOP-write list is NEVER deferred
        let r2 = c.push(true, Q_DIRECT, KIND_DIRECT, HOST_GFX, vec![3], vec![0], [0, 0], query);
        assert_eq!(r2.len(), 1);
        assert_eq!(r2[0].lists, vec![3]);
        assert_eq!(r2[0].reason, FlushReason::QueryOrWrite);
        assert!(!c.has_pending());
    }

    #[test]
    fn mandatory_flush_before_sync_barrier() {
        let mut c = Coalescer::<u32>::new(24, 8);
        let plain = SubmissionTraits::default();
        let sync = SubmissionTraits { has_sync_barrier: true, ..Default::default() };

        // Plain list buffered, then a setup sync list arrives -> prior work flushes SEPARATELY first,
        // then sync list executes immediately without stalling prior work.
        assert!(c.push(true, Q_DIRECT, KIND_DIRECT, HOST_GFX, vec![1], vec![0], [0, 0], plain).is_empty());
        let ready = c.push(true, Q_DIRECT, KIND_DIRECT, HOST_GFX, vec![2], vec![0], [0, 0], sync);
        assert_eq!(ready.len(), 2);
        assert_eq!(ready[0].lists, vec![1]);
        assert_eq!(ready[0].reason, FlushReason::SyncBarrier);
        assert_eq!(ready[1].lists, vec![2]);
        assert_eq!(ready[1].reason, FlushReason::SyncBarrier);
        assert!(!c.has_pending());
    }

    #[test]
    fn respects_batch_limits_and_disabled_bypass() {
        let mut c = Coalescer::<u32>::new(3, 2);
        let plain = SubmissionTraits::default();

        // 2 batches hit max_batches=2 -> flushes immediately
        assert!(c.push(true, Q_DIRECT, KIND_DIRECT, HOST_GFX, vec![1], vec![0], [0, 0], plain).is_empty());
        let r1 = c.push(true, Q_DIRECT, KIND_DIRECT, HOST_GFX, vec![2], vec![0], [0, 0], plain);
        assert_eq!(r1.len(), 1);
        assert_eq!(r1[0].lists, vec![1, 2]);
        assert_eq!(r1[0].reason, FlushReason::BatchLimit);
        assert!(!c.has_pending());

        // Disabled mode (LARP_RE_SLICE4=0) never buffers
        let r2 = c.push(false, Q_DIRECT, KIND_DIRECT, HOST_GFX, vec![3], vec![0], [0, 0], plain);
        assert_eq!(r2.len(), 1);
        assert_eq!(r2[0].lists, vec![3]);
        assert_eq!(r2[0].reason, FlushReason::Disabled);
        assert!(!c.has_pending());
    }

    #[test]
    fn async_readback_switch_defaults_and_rollback() {
        assert!(parse_async_readback(None));
        assert!(parse_async_readback(Some("1")));
        assert!(parse_async_readback(Some("true")));
        assert!(!parse_async_readback(Some("0")));
        assert!(!parse_async_readback(Some("false")));
        assert!(!parse_async_readback(Some("off")));
        assert!(!parse_async_readback(Some("no")));
    }
}
