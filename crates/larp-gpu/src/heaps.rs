//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), and a list's indirect arguments. Host copies of
//! title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too.
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released, but for one spare of each kind kept
//! empty for the next buffers: made and let go every frame, they would
//! otherwise make and release a heap at the boundary, also while the card's
//! use is past the layer's target, where it stays on a small card. So
//! memory the reserved buffers give back is the card's again, but for one
//! heap. A heap's number stays its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **The lock.** `POOLS` protects the table of heaps and their free pieces.
//! The driver call that makes a heap is made with no lock held; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// A heap's size, and the largest buffer cut from one (larger ones are
/// committed, as before).
const HEAP: u64 = 128 << 20;
/// Smaller slab heap sizes when `LARP_VRAM_OPT=1` is active, preventing
/// persistent buffers from pinning 128 MiB heaps open and trapping hundreds
/// of MB of free VRAM in `heaps' free space`.
const SMALL_HEAP: u64 = 16 << 20;
const SMALL_ALLOC_MAX: u64 = 512 << 10;
const MEDIUM_HEAP: u64 = 32 << 20;
const MEDIUM_ALLOC_MAX: u64 = 4 << 20;
const LARGE_HEAP_OPT: u64 = 64 << 20;
const MOST: u64 = 32 << 20;
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;

/// Size class for heap segregation under `LARP_VRAM_OPT=1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeapClass {
    Small,
    Medium,
    Large,
}

#[inline]
fn heap_class_for(len: u64, vram_opt: bool) -> (HeapClass, u64) {
    if !vram_opt {
        (HeapClass::Large, HEAP)
    } else if len <= SMALL_ALLOC_MAX {
        (HeapClass::Small, SMALL_HEAP)
    } else if len <= MEDIUM_ALLOC_MAX {
        (HeapClass::Medium, MEDIUM_HEAP)
    } else {
        (HeapClass::Large, LARGE_HEAP_OPT)
    }
}

/// Where a buffer's memory is and how it is reached.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
}

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        if self == Kind::Card { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc }
    }
}

/// Pure offset/length free-range tracker for a single heap with immediate
/// bidirectional coalescing and optional best-fit selection (`LARP_VRAM_OPT=1`).
#[derive(Debug, Clone)]
struct FreeList {
    free: BTreeMap<u64, u64>,
    free_bytes: u64,
    capacity: u64,
}

impl FreeList {
    fn new(capacity: u64) -> Self {
        let mut free = BTreeMap::new();
        if capacity > 0 {
            free.insert(0, capacity);
        }
        Self { free, free_bytes: capacity, capacity }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.free_bytes == self.capacity
    }

    /// Finds a candidate `(offset, range_len)` for `len` bytes without mutating.
    fn find(&self, len: u64, best_fit: bool) -> Option<(u64, u64)> {
        if self.free_bytes < len {
            return None;
        }
        if !best_fit {
            return self.free.iter().find(|&(_, &n)| n >= len).map(|(&at, &n)| (at, n));
        }
        let mut best: Option<(u64, u64)> = None;
        for (&at, &n) in &self.free {
            if n < len {
                continue;
            }
            if n == len {
                return Some((at, n));
            }
            if best.is_none_or(|(_, bn)| n < bn) {
                best = Some((at, n));
            }
        }
        best
    }

    /// Cuts `len` bytes from a previously found `(at, n)` range.
    fn cut(&mut self, at: u64, n: u64, len: u64) {
        self.free.remove(&at);
        if n > len {
            self.free.insert(at + len, n - len);
        }
        self.free_bytes -= len;
    }

    /// Returns `[at, at + len)` and immediately coalesces with adjacent free neighbors.
    fn give_back(&mut self, mut at: u64, mut len: u64) {
        self.free_bytes += len;
        if let Some((&before, &n)) = self.free.range(..at).next_back()
            && before + n == at
        {
            self.free.remove(&before);
            at = before;
            len += n;
        }
        if let Some(&n) = self.free.get(&(at + len)) {
            self.free.remove(&(at + len));
            len += n;
        }
        self.free.insert(at, len);
    }
}

/// Whether an empty heap should be released immediately (no spare kept when
/// `vram_opt && is_card && under_pressure`, otherwise keep 1 spare).
#[inline]
fn should_release_empty_heap(
    is_empty: bool,
    other_empty_exists: bool,
    vram_opt: bool,
    is_card: bool,
    under_pressure: bool,
) -> bool {
    is_empty && (other_empty_exists || (vram_opt && is_card && under_pressure))
}

struct Heap {
    heap: ID3D12Heap,
    class: HeapClass,
    ranges: FreeList,
}

impl Heap {
    fn empty(&self) -> bool {
        self.ranges.is_empty()
    }
}

#[derive(Default)]
struct Pool {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap>>,
    /// Said once: no more heaps of this kind can be made.
    refused: bool,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

static POOLS: Mutex<[Pool; 4]> = Mutex::new([
    Pool { heaps: Vec::new(), refused: false },
    Pool { heaps: Vec::new(), refused: false },
    Pool { heaps: Vec::new(), refused: false },
    Pool { heaps: Vec::new(), refused: false },
]);

/// Buffers placed, buffers given back, pieces lost (a buffer that took no
/// private data), heaps released.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn pools() -> std::sync::MutexGuard<'static, [Pool; 4]> {
    POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A piece of `len` bytes of a heap of `kind`: the heap, its number and the
/// offset. Taken from the fullest heap with a free piece that long (module
/// comment, "Heaps go back"), first fit within it; a heap is made when none
/// has room.
///
/// `POOLS` protects the table only: the heap is made with no lock held, so
/// that a creation (a driver call of 128 MiB) never holds up the buffers the
/// host gives back ([`put_back`]) or another take that finds room. The made
/// heap is then installed under the lock, in a free number looked for again
/// (one may have been released meanwhile), with its first piece cut from it.
/// A heap is in `POOLS` only once installed, so nothing cuts from it or
/// releases it before. Two takes short of room at once make a heap each; one
/// that empties goes by the rule for empty heaps, as any other.
#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let vram_opt = crate::cardmem::vram_opt_enabled();
    let (class, heap_size) = heap_class_for(len, vram_opt);
    {
        let mut pools = pools();
        let pool = &mut pools[kind as usize];
        // Pack into the fullest existing heap of the matching size class (best-fit
        // within it, lowest heap index breaking ties so persistent allocs stay
        // concentrated in low-index heaps instead of pinning many 128 MiB heaps).
        let fullest = pool
            .heaps
            .iter()
            .enumerate()
            .filter_map(|(i, h)| {
                let h = h.as_ref()?;
                if h.class != class {
                    return None;
                }
                let (at, n) = h.ranges.find(len, vram_opt)?;
                Some((h.ranges.free_bytes, n, i, at))
            })
            .min_by_key(|&(free, n, i, _)| (free, n, i));
        if let Some((_, n, i, at)) = fullest
            && let Some(h) = pool.heaps[i].as_mut()
        {
            h.ranges.cut(at, n, len);
            return Some((h.heap.clone(), i, at));
        }
        if pool.refused {
            return None;
        }
    }
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: heap_size,
        Properties: match kind {
            Kind::Card => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.ok().and(heap) else {
        let mut pools = pools();
        let pool = &mut pools[kind as usize];
        if !pool.refused {
            pool.refused = true;
            tracing::warn!(kind = kind as usize, "no heap for placed buffers: buffers of this kind are committed from now on");
        }
        return None;
    };
    crate::made::at("heap of placed buffers", heap_size);
    crate::hostmem::heap_of_pieces(kind.place(), heap_size);
    crate::host::name(&heap, || "a heap of placed buffers".into());
    let mut ranges = FreeList::new(heap_size);
    ranges.cut(0, heap_size, len);
    let made = Heap { heap: heap.clone(), class, ranges };
    let mut pools = pools();
    let pool = &mut pools[kind as usize];
    let number = match pool.heaps.iter().position(Option::is_none) {
        Some(i) => {
            pool.heaps[i] = Some(made);
            i
        }
        None => {
            pool.heaps.push(Some(made));
            pool.heaps.len() - 1
        }
    };
    Some((heap, number, 0))
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: usize, heap: usize, at: u64, len: u64) {
    put_back(kind, heap, at, len);
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

/// A piece free again: joined with the free pieces beside it. A heap it
/// leaves empty is released unless it is its kind's spare (module comment,
/// "Heaps go back").
fn put_back(kind: usize, heap: usize, at: u64, len: u64) {
    let vram_opt = crate::cardmem::vram_opt_enabled();
    let is_card = kind == Kind::Card as usize;
    let under_pressure = vram_opt && is_card && crate::cardmem::under_vram_pressure();
    let released = {
        let mut pools = pools();
        let pool = &mut pools[kind];
        let Some(Some(h)) = pool.heaps.get_mut(heap) else { return };
        let class = h.class;
        h.ranges.give_back(at, len);
        let is_empty = h.empty();
        let other_empty = is_empty
            && pool
                .heaps
                .iter()
                .enumerate()
                .any(|(i, h)| i != heap && h.as_ref().is_some_and(|x| x.class == class && x.empty()));
        if should_release_empty_heap(is_empty, other_empty, vram_opt, is_card, under_pressure) {
            pool.heaps[heap].take()
        } else {
            None
        }
    };
    // Dropped outside the lock: the host's release of the heap.
    if let Some(h) = released {
        let freed_bytes = h.ranges.capacity;
        let place = if is_card { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc };
        crate::hostmem::heap_of_pieces_gone(place, freed_bytes);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        drop(h);
    }
}

/// Releases all completely empty `Kind::Card` heaps (0 active allocations;
/// pieces are only returned after GPU fences retire and D3D12 destroys the
/// buffers) when VRAM is under budget pressure. Returns bytes released.
pub(crate) fn trim_empty_heaps(under_pressure: bool) -> u64 {
    if !under_pressure || !crate::cardmem::vram_opt_enabled() {
        return 0;
    }
    let mut released: Vec<Heap> = Vec::new();
    {
        let mut pools = pools();
        let card = &mut pools[Kind::Card as usize];
        for slot in &mut card.heaps {
            if slot.as_ref().is_some_and(Heap::empty)
                && let Some(h) = slot.take()
            {
                released.push(h);
            }
        }
    }
    let count = released.len() as u64;
    let freed_bytes: u64 = released.iter().map(|h| h.ranges.capacity).sum();
    if count > 0 {
        crate::hostmem::heap_of_pieces_gone(crate::hostmem::Place::Card, freed_bytes);
        COUNT[3].fetch_add(count, Ordering::Relaxed);
        drop(released);
    }
    freed_bytes
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            give(piece.kind as usize, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let len = size.max(1).next_multiple_of(STEP);
    if len > MOST {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        give(kind as usize, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = kind as usize,
                "a buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return None;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // The piece is given back when `unknown` goes, right here: keep it
        // out of the heap instead, so that nothing else is placed in it
        // while this buffer lives.
        std::mem::forget(unknown);
        COUNT[2].fetch_add(1, Ordering::Relaxed);
    }
    // Counted while taken; a lost piece stays counted, as it stays taken.
    crate::hostmem::piece(pool, kind.place(), len);
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    Some(buffer)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`). Counted in its pool (`crate::hostmem`) while it is
/// held, and given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        put_back(self.kind as usize, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) || len > MOST {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps = pools().iter().map(|p| p.heaps.iter().flatten().count() as u64).sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        COUNT[2].load(Ordering::Relaxed),
        heaps,
        COUNT[3].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn best_fit_packs_small_holes_and_preserves_large_contiguous_span() {
        let mut fl = FreeList::new(16 << 20);
        // Carve: [0..4M] (A), [4M..4.5M] (B), [4.5M..5M] (C), [5M..5.25M] (D), [5.25M..6M] (E), [6M..16M] free
        let a = fl.find(4 << 20, true).unwrap();
        fl.cut(a.0, a.1, 4 << 20);
        let b = fl.find(512 << 10, true).unwrap();
        fl.cut(b.0, b.1, 512 << 10);
        let c = fl.find(512 << 10, true).unwrap();
        fl.cut(c.0, c.1, 512 << 10);
        let d = fl.find(256 << 10, true).unwrap();
        fl.cut(d.0, d.1, 256 << 10);
        let e = fl.find(768 << 10, true).unwrap();
        fl.cut(e.0, e.1, 768 << 10);
        // Free A (4M) and D (256K): free spans are [0..4M], [5M..5.25M], [6M..16M]
        fl.give_back(a.0, 4 << 20);
        fl.give_back(d.0, 256 << 10);

        // First-fit picks 0 (fragmenting the 4M span); best-fit picks D's 256K exact hole!
        let ff = fl.find(256 << 10, false).unwrap();
        let bf = fl.find(256 << 10, true).unwrap();
        assert_eq!(ff.0, 0);
        assert_eq!(bf, (d.0, 256 << 10));
    }

    #[test]
    fn free_coalesces_adjacent_left_and_right_back_to_empty() {
        let mut fl = FreeList::new(HEAP);
        let p0 = fl.find(1 << 20, true).unwrap();
        fl.cut(p0.0, p0.1, 1 << 20);
        let p1 = fl.find(2 << 20, true).unwrap();
        fl.cut(p1.0, p1.1, 2 << 20);
        let p2 = fl.find(1 << 20, true).unwrap();
        fl.cut(p2.0, p2.1, 1 << 20);
        assert!(!fl.is_empty());

        // Free p0 and p2 first (non-adjacent), then p1 in the middle -> 3-way merge + tail merge.
        fl.give_back(p0.0, 1 << 20);
        fl.give_back(p2.0, 1 << 20);
        assert_eq!(fl.free.len(), 2); // [0..1M] and [3M..128M]
        fl.give_back(p1.0, 2 << 20);
        assert!(fl.is_empty());
        assert_eq!(fl.free.len(), 1);
        assert_eq!(fl.free.get(&0), Some(&HEAP));
    }

    #[test]
    fn empty_heap_release_policy_releases_spare_only_under_pressure() {
        // Normal headroom: keep single spare empty heap, release only if another empty exists.
        assert!(!should_release_empty_heap(true, false, true, true, false));
        assert!(should_release_empty_heap(true, true, true, true, false));
        // Under VRAM pressure with LARP_VRAM_OPT=1: release even the last spare Card heap!
        assert!(should_release_empty_heap(true, false, true, true, true));
        // With LARP_VRAM_OPT=0: keep spare even under pressure.
        assert!(!should_release_empty_heap(true, false, false, true, true));
        // Non-empty heap is never released.
        assert!(!should_release_empty_heap(false, true, true, true, true));
    }

    #[test]
    fn size_segregation_releases_large_heaps_while_small_allocs_live() {
        // Pure simulation of our segregated pool: interleaving small persistent
        // allocations (64..256 KiB) with large transient allocations (32 MiB)
        // must keep all small allocations in 16 MiB small heaps so that freeing
        // the large allocations empties 100% of the 128 MiB large heaps.
        let mut heaps: Vec<Option<(HeapClass, FreeList)>> = Vec::new();
        let alloc = |heaps: &mut Vec<Option<(HeapClass, FreeList)>>, len: u64, vram_opt: bool| -> (usize, u64) {
            let (class, cap) = heap_class_for(len, vram_opt);
            let pick = heaps
                .iter()
                .enumerate()
                .filter_map(|(i, slot)| {
                    let (c, fl) = slot.as_ref()?;
                    if *c != class {
                        return None;
                    }
                    let (at, n) = fl.find(len, vram_opt)?;
                    Some((fl.free_bytes, n, i, at))
                })
                .min_by_key(|&(free, n, i, _)| (free, n, i));
            if let Some((_, n, i, at)) = pick {
                heaps[i].as_mut().unwrap().1.cut(at, n, len);
                return (i, at);
            }
            let mut fl = FreeList::new(cap);
            fl.cut(0, cap, len);
            heaps.push(Some((class, fl)));
            (heaps.len() - 1, 0)
        };

        let mut large_handles = Vec::new();
        for _ in 0..8 {
            // 1 persistent small alloc (128 KiB) + 1 transient large alloc (32 MiB)
            let _small = alloc(&mut heaps, 128 << 10, true);
            large_handles.push(alloc(&mut heaps, 32 << 20, true));
        }

        // Free all 8 transient 32 MiB large allocations; keep all 8 small ones alive.
        for (idx, at) in large_handles {
            heaps[idx].as_mut().unwrap().1.give_back(at, 32 << 20);
        }

        // Trim empty heaps under pressure: ALL 128 MiB large heaps must be empty & released!
        let mut freed_large_bytes = 0u64;
        let mut live_large_heaps = 0usize;
        let mut live_small_heaps = 0usize;
        for slot in &mut heaps {
            if let Some((class, fl)) = slot.as_ref() {
                if fl.is_empty() {
                    if *class == HeapClass::Large {
                        freed_large_bytes += fl.capacity;
                    }
                    *slot = None;
                } else if *class == HeapClass::Large {
                    live_large_heaps += 1;
                } else {
                    live_small_heaps += 1;
                }
            }
        }
        assert_eq!(live_large_heaps, 0);
        assert_eq!(freed_large_bytes, 4 * LARGE_HEAP_OPT); // 256 MiB reclaimed immediately!
        assert_eq!(live_small_heaps, 1); // all 8 small allocs packed into a single 16 MiB slab!
    }

    #[test]
    fn three_tier_size_classes_reduce_heap_slack() {
        assert_eq!(heap_class_for(256 << 10, true), (HeapClass::Small, SMALL_HEAP));
        assert_eq!(heap_class_for(2 << 20, true), (HeapClass::Medium, MEDIUM_HEAP));
        assert_eq!(heap_class_for(16 << 20, true), (HeapClass::Large, LARGE_HEAP_OPT));
        assert_eq!(heap_class_for(2 << 20, false), (HeapClass::Large, HEAP));
    }
}
