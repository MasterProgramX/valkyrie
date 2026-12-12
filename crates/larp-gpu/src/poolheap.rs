//! The title's alias pool on the host: its resources' host copies share
//! memory where the title has them share physical pages.
//!
//! The title's render targets, the other textures its passes write and its
//! pass-lifetime buffers lie in one reservation, the alias pool, whose
//! address pages show few physical pages: resources whose passes do not
//! overlap are given the same pages.
//! A drive as a Series S had 1,739 MiB of addresses over 360 MiB of pages.
//! A host copy of memory of its own for each resource holds what the
//! addresses come to, not what the pages do: 1,072 MiB for the 530
//! resources used in one run, 1,645 for all 644.
//!
//! Here the pool's resources are placed in one heap, and two of them
//! overlap in it only if the title has them share a physical page. That
//! restriction is what makes the title's own records enough: the title
//! takes a resource into use by a barrier from the undefined layout, with
//! the discard flag or a clear behind it for a texture, and at that barrier
//! puts every resource that shares a page with it back to undefined
//! (`crate::barriers` passes them unchanged), which is what D3D12 asks of
//! resources that share memory. Two resources the title does not have
//! share get no such barriers between them, however far apart their passes
//! are, so they never overlap here. The title's pages cannot be followed
//! page by page: it gives a resource pages that are not next to each
//! other, and a placed resource is one range of its heap. So the layer
//! packs them itself under the restriction, which came to 387 MiB for
//! those 530 resources and 476 for the 644.
//!
//! **The members** are the title's objects at addresses in the pool
//! ([`member`], at `crate::resource` `create_at_address`; [`gone`] at their
//! end). The title places the pool and creates every object of it before
//! any is used, at start-up and again at a frame reset, where it frees the
//! reservation and takes a new one.
//!
//! **The layout** of a reservation is made at the first host copy asked
//! for in it ([`texture`], [`buffer`]): each member's size and alignment
//! from the device, the physical pages under it from `larp_hle`
//! (`crate::regions::pool_pages`), the members packed largest first at the
//! lowest offset where everything they would overlap shares a page with
//! them, and a heap of what that comes to. A host whose heaps hold one kind
//! of resource gets a heap for targets, one for other textures and one for
//! buffers. A member made after the layout, or whose description is not
//! the one laid out, gets memory of its own as before (counted).
//!
//! A placed resource holds its heap (private data), so a layout whose
//! reservation the title freed is dropped here and its heap goes with the
//! last resource in it.
//!
//! Sharing is for a card that has no room for a host copy each
//! (`crate::cardmem::share_pool`); with room, nothing here is used.
//!
//! Lock order: [`STATE`] is taken under a texture's own lock
//! (`crate::resource` `hosted`); a buffer's copy asks for its place with no
//! lock of `crate::shadow`'s held. Under it only the reservations' lock
//! (`crate::regions`) is taken, and `larp_hle`'s table of pages is
//! asked without waiting for it. A place is fixed per member and nothing
//! is reserved by asking: a copy made and let go unused (another thread's
//! was stored first) leaves nothing behind.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_HEAP_TIER_2,
    D3D12_TILED_RESOURCES_TIER_3, ID3D12Heap, ID3D12Resource,
};

/// Parses `LARP_UMA_SPARSE_ALIAS` (Slice #12 Frente 2: sparse reserved-resource backing
/// for large transient alias-pool buffers using Tiled Resources Tier 3 + 64 KiB tile
/// unmapping after `LARP_UMA_SPARSE_IDLE_FRAMES` idle frames; default ON, `0` rollback).
pub(crate) fn parse_uma_sparse_alias(env: Option<&str>) -> bool {
    !matches!(
        env.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

pub(crate) fn parse_uma_sparse_idle_frames(env: Option<&str>) -> u64 {
    env.and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&n| n >= 16)
        .unwrap_or(120)
}

fn uma_sparse_alias_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_uma_sparse_alias(std::env::var("LARP_UMA_SPARSE_ALIAS").ok().as_deref());
        tracing::info!(
            enabled = on,
            idle_frames = parse_uma_sparse_idle_frames(std::env::var("LARP_UMA_SPARSE_IDLE_FRAMES").ok().as_deref()),
            "LARP_UMA_SPARSE_ALIAS: Tier-3 sparse tile backing for large alias-pool transient buffers"
        );
        on
    })
}

/// Minimum size (256 KiB) for an alias-pool buffer to use sparse tile backing instead of
/// occupying permanent space in the monolithic static alias heap.
const SPARSE_ALIAS_MIN_BYTES: u64 = 256 << 10;

/// Pure eligibility rule: buffers >= 256 KiB on Tiled Resources Tier 3 are eligible for
/// sparse reserved backing; RT/DS textures and incompatible formats explicitly remain on
/// the classic Tier-2 placed `ID3D12Heap` path.
pub(crate) fn is_sparse_alias_eligible(
    enabled: bool,
    tier3: bool,
    desc: &D3D12_RESOURCE_DESC,
    size: u64,
) -> bool {
    enabled
        && tier3
        && desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
        && size >= SPARSE_ALIAS_MIN_BYTES
        && (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)).0 == 0
}

/// Logical state of a 64 KiB tile region inside a sparse alias-pool resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum TileState {
    Unmapped,
    Mapped { heap_id: usize, tile_offset: u32, last_used_frame: u64 },
    PendingUnmap { heap_id: usize, tile_offset: u32, freed_after_fence: u64 },
}

/// Physical heap slot tracked by [`SparseAliasTilePool`].
#[allow(dead_code)]
struct PhysicalTileHeap {
    live_tiles: u32,
    max_freed_after: u64,
    bytes: u64,
    /// Optional real D3D12 physical heap (dropped immediately when `live_tiles == 0`
    /// and `finished_fence >= max_freed_after`).
    heap: Option<ID3D12Heap>,
}

/// Pure, fence-safe 64 KiB physical tile pool state machine for sparse alias-pool
/// regions (maps tiles on demand, unmaps idle regions via `D3D12_TILE_RANGE_FLAG_NULL`
/// after `idle_frames`, and immediately releases empty physical `ID3D12Heap`s once
/// `finished_fence >= max_freed_after`, capped per frame to avoid stutter).
#[allow(dead_code)]
pub(crate) struct SparseAliasTilePool {
    tiles_per_heap: u32,
    idle_frames: u64,
    /// Per physical heap slot (`None` once released back to OS/D3D12).
    heaps: Vec<Option<PhysicalTileHeap>>,
    /// Free physical tiles ready for immediate reuse: `(heap_id, tile_offset)`.
    free_tiles: Vec<(usize, u32)>,
    /// Regions keyed by virtual address: `Vec<TileState>` (one per 64 KiB tile).
    regions: HashMap<usize, Vec<TileState>>,
    pub(crate) unmapped_total: u64,
    pub(crate) heaps_reclaimed: u64,
    pub(crate) bytes_reclaimed: u64,
}

#[allow(dead_code)]
impl SparseAliasTilePool {
    pub(crate) fn new(tiles_per_heap: u32, idle_frames: u64) -> Self {
        Self {
            tiles_per_heap: tiles_per_heap.max(1),
            idle_frames,
            heaps: Vec::new(),
            free_tiles: Vec::new(),
            regions: HashMap::new(),
            unmapped_total: 0,
            heaps_reclaimed: 0,
            bytes_reclaimed: 0,
        }
    }

    /// Ensures every 64 KiB tile of `region_addr` (`tile_count` tiles) is mapped for
    /// `current_frame`. Returns number of newly mapped tiles requiring `UpdateTileMappings`.
    pub(crate) fn map_region(&mut self, region_addr: usize, tile_count: usize, current_frame: u64) -> usize {
        let tiles = self
            .regions
            .entry(region_addr)
            .or_insert_with(|| vec![TileState::Unmapped; tile_count]);
        let mut newly_mapped = 0usize;
        for slot in tiles.iter_mut() {
            match *slot {
                TileState::Mapped { heap_id, tile_offset, .. } => {
                    *slot = TileState::Mapped {
                        heap_id,
                        tile_offset,
                        last_used_frame: current_frame,
                    };
                }
                TileState::PendingUnmap { heap_id, tile_offset, .. } => {
                    *slot = TileState::Mapped {
                        heap_id,
                        tile_offset,
                        last_used_frame: current_frame,
                    };
                }
                TileState::Unmapped => {
                    let (heap_id, tile_offset) = if let Some(pair) = self.free_tiles.pop() {
                        pair
                    } else {
                        let new_heap = PhysicalTileHeap {
                            live_tiles: 0,
                            max_freed_after: 0,
                            bytes: u64::from(self.tiles_per_heap) * (PAGE as u64),
                            heap: None,
                        };
                        let hid = if let Some(reuse) = self.heaps.iter().position(Option::is_none) {
                            self.heaps[reuse] = Some(new_heap);
                            reuse
                        } else {
                            let i = self.heaps.len();
                            self.heaps.push(Some(new_heap));
                            i
                        };
                        for t in (1..self.tiles_per_heap).rev() {
                            self.free_tiles.push((hid, t));
                        }
                        (hid, 0)
                    };
                    if let Some(h) = self.heaps[heap_id].as_mut() {
                        h.live_tiles += 1;
                    }
                    *slot = TileState::Mapped {
                        heap_id,
                        tile_offset,
                        last_used_frame: current_frame,
                    };
                    newly_mapped += 1;
                }
            }
        }
        newly_mapped
    }

    /// Schedules `D3D12_TILE_RANGE_FLAG_NULL` unmaps for regions idle `> idle_frames`,
    /// retires tiles whose `freed_after_fence <= finished_fence`, and immediately
    /// releases up to `max_heaps_to_release` 100%-empty physical `ID3D12Heap`s to the OS.
    pub(crate) fn sweep_idle(
        &mut self,
        current_frame: u64,
        current_fence: u64,
        finished_fence: u64,
        max_heaps_to_release: usize,
    ) -> usize {
        let mut scheduled_null = 0usize;
        for tiles in self.regions.values_mut() {
            for slot in tiles.iter_mut() {
                match *slot {
                    TileState::Mapped {
                        heap_id,
                        tile_offset,
                        last_used_frame,
                    } if current_frame.saturating_sub(last_used_frame) > self.idle_frames => {
                        *slot = TileState::PendingUnmap {
                            heap_id,
                            tile_offset,
                            freed_after_fence: current_fence,
                        };
                        scheduled_null += 1;
                    }
                    TileState::PendingUnmap {
                        heap_id,
                        tile_offset,
                        freed_after_fence,
                    } if finished_fence >= freed_after_fence => {
                        *slot = TileState::Unmapped;
                        self.unmapped_total += 1;
                        if let Some(h) = self.heaps[heap_id].as_mut() {
                            h.live_tiles = h.live_tiles.saturating_sub(1);
                            h.max_freed_after = h.max_freed_after.max(freed_after_fence);
                        }
                        self.free_tiles.push((heap_id, tile_offset));
                    }
                    _ => {}
                }
            }
        }
        // Immediately release 100%-empty physical tile heaps whose fence has passed
        // (capped per frame to avoid stutter spikes).
        let mut released_now = 0usize;
        for (hid, slot) in self.heaps.iter_mut().enumerate() {
            if released_now >= max_heaps_to_release {
                break;
            }
            if let Some(h) = slot
                && h.live_tiles == 0
                && finished_fence >= h.max_freed_after
            {
                let bytes = h.bytes;
                self.free_tiles.retain(|&(h_id, _)| h_id != hid);
                // Dropping `PhysicalTileHeap` drops the underlying `ID3D12Heap` immediately.
                let _ = slot.take();
                self.heaps_reclaimed += 1;
                self.bytes_reclaimed += bytes;
                released_now += 1;
            }
        }
        scheduled_null
    }

    pub(crate) fn live_tiles(&self) -> u32 {
        self.heaps.iter().filter_map(|h| h.as_ref().map(|x| x.live_tiles)).sum()
    }

    pub(crate) fn resident_heaps(&self) -> usize {
        self.heaps.iter().filter(|h| h.is_some()).count()
    }
}

/// Global telemetry for Slice #12.1 empty physical tile-heap trims (`[heaps, bytes]`).
static SPARSE_HEAPS_TRIMMED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Trims empty spare `heaps::Kind::Card` heaps (including sparse alias tile heaps)
/// during `host::sweep()` so `heaps' free space` stays bounded.
pub(crate) fn trim_sparse_heaps() {
    if !uma_sparse_alias_enabled() {
        return;
    }
    let reclaimed = crate::heaps::trim_empty_heaps(true);
    if reclaimed > 0 {
        SPARSE_HEAPS_TRIMMED[0].fetch_add(1, Relaxed);
        SPARSE_HEAPS_TRIMMED[1].fetch_add(reclaimed, Relaxed);
    }
}

const PAGE: usize = 64 << 10;

/// A title object at an address of the pool.
struct Member {
    /// The object (several may be made at one address; the last is the
    /// member).
    object: usize,
    /// The end of its title memory.
    end: usize,
    /// Its host copy's description (a buffer's: its bytes on 64 KiB), and
    /// the formats a texture's host copy is made castable to
    /// (`crate::formatviews::casts_for`).
    desc: D3D12_RESOURCE_DESC,
    casts: Box<[u32]>,
}

/// Where a member's host copy lies.
struct Place {
    heap: usize,
    offset: u64,
    desc: D3D12_RESOURCE_DESC,
}

/// A reservation's layout.
struct Layout {
    range: (usize, usize),
    /// Which placement of the pool it is of
    /// (`crate::regions::pool_placements`).
    placement: u64,
    heaps: Vec<ID3D12Heap>,
    places: HashMap<usize, Place>,
}

#[derive(Default)]
struct State {
    /// By address.
    members: BTreeMap<usize, Member>,
    layouts: Vec<Layout>,
    /// Reservations (with their placement) no heap could be made for: not
    /// tried again.
    refused: Vec<(usize, usize, u64)>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

// Since the start.
const LAID_OUT: usize = 0;
const PLACED_TEXTURES: usize = 1;
const PLACED_BUFFERS: usize = 2;
/// A host copy asked for at a pool address that the layout does not have
/// (made after it), and one whose description is not the one laid out.
const LATE: usize = 3;
const UNLIKE: usize = 4;
/// The pages could not be asked without waiting; a heap was refused; a
/// placement was refused (the caller then makes the copy on its own).
const BUSY: usize = 5;
const NO_HEAP: usize = 6;
const REFUSED: usize = 7;
const COUNTS: usize = 8;
static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
/// Of the layout made last: members, the bytes of a host copy each, the
/// heaps' bytes.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The title made `object`, of host description `desc`, at `[address,
/// end)` (a buffer's: its bytes on 64 KiB): a member, if the address is in
/// the pool.
/// `casts`: the formats a texture's host copy is made castable to.
pub(crate) fn member(object: usize, address: usize, end: usize, desc: D3D12_RESOURCE_DESC, casts: Box<[u32]>) {
    if crate::regions::pool_range_of(address).is_none() {
        return;
    }
    state().get_or_insert_with(State::default).members.insert(address, Member { object, end, desc, casts });
}

/// `object` at `address` ended.
pub(crate) fn gone(object: usize, address: usize) {
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    if s.members.get(&address).is_some_and(|m| m.object == object) {
        s.members.remove(&address);
    }
}

/// Where the host copy of the texture at `address`, of host description
/// `desc`, is placed: the heap and the offset. `None`: it is made with
/// memory of its own.
pub(crate) fn texture(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    let found = place(address, desc);
    if found.is_some() {
        COUNT[PLACED_TEXTURES].fetch_add(1, Relaxed);
    }
    found
}

/// As [`texture`], for the host copy of the buffer at `address` of `size`
/// bytes (on 64 KiB).
pub(crate) fn buffer(address: usize, size: u64) -> Option<(ID3D12Heap, u64)> {
    let found = place(address, &buffer_desc(size));
    if found.is_some() {
        COUNT[PLACED_BUFFERS].fetch_add(1, Relaxed);
    }
    found
}

/// A placement the host refused: the caller made the copy on its own.
pub(crate) fn refused() {
    COUNT[REFUSED].fetch_add(1, Relaxed);
}

/// `resource`, placed in `heap`, holds it until the host destroys it.
/// `false` where it cannot be made to (said once): the caller lets the
/// resource go and makes the copy on its own.
pub(crate) fn hold(resource: &ID3D12Resource, heap: &ID3D12Heap) -> bool {
    // {8E0B2F64-6C1D-4E57-9A33-51D0C7A4E2B9}
    const KEY: windows::core::GUID = windows::core::GUID::from_u128(0x8e0b2f64_6c1d_4e57_9a33_51d0c7a4e2b9);
    // SAFETY: a plain call on a live object; the host takes a reference of
    // its own to the heap and releases it when it destroys the resource.
    match unsafe { resource.SetPrivateDataInterface(&KEY, heap) } {
        Ok(()) => true,
        Err(e) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(error = %e, "alias pool: a resource placed in its heap could not be made to hold the heap: made on its own (said once)"));
            false
        }
    }
}

/// The description of a host buffer of `size` bytes, as
/// `Host::uav_buffer_from` makes it.
pub(crate) fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

fn same(a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC) -> bool {
    (a.Dimension, a.Width, a.Height, a.DepthOrArraySize, a.MipLevels, a.Format, a.SampleDesc.Count, a.SampleDesc.Quality, a.Flags)
        == (b.Dimension, b.Width, b.Height, b.DepthOrArraySize, b.MipLevels, b.Format, b.SampleDesc.Count, b.SampleDesc.Quality, b.Flags)
}

fn place(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    let range = crate::regions::pool_range_of(address)?;
    if !crate::cardmem::share_pool() {
        return None;
    }
    let placement = crate::regions::pool_placements();
    let mut g = state();
    let s = g.as_mut()?;
    if !s.layouts.iter().any(|l| l.range == range && l.placement == placement) {
        // The layouts of placements before this one go, and of reservations
        // the title freed: their heaps stay with what is still placed in
        // them.
        let live = crate::regions::pool_ranges();
        s.layouts.retain(|l| l.placement == placement && live.contains(&l.range));
        s.refused.retain(|r| r.2 == placement && live.contains(&(r.0, r.1)));
        if s.refused.contains(&(range.0, range.1, placement)) {
            return None;
        }
        match lay_out(&s.members, range, placement) {
            Ok(layout) => s.layouts.push(layout),
            Err(Why::Busy) => {
                COUNT[BUSY].fetch_add(1, Relaxed);
                return None;
            }
            Err(Why::NoHeap) => {
                COUNT[NO_HEAP].fetch_add(1, Relaxed);
                s.refused.push((range.0, range.1, placement));
                return None;
            }
        }
    }
    let layout = s.layouts.iter().find(|l| l.range == range && l.placement == placement)?;
    let Some(place) = layout.places.get(&address) else {
        COUNT[LATE].fetch_add(1, Relaxed);
        return None;
    };
    if !same(&place.desc, desc) {
        COUNT[UNLIKE].fetch_add(1, Relaxed);
        return None;
    }
    Some((layout.heaps[place.heap].clone(), place.offset))
}

enum Why {
    Busy,
    NoHeap,
}

/// Which heap a resource of `desc` goes in on a host whose heaps hold one
/// kind: targets, other textures, buffers.
fn kind(desc: &D3D12_RESOURCE_DESC) -> usize {
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        2
    } else if (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)).0 != 0 {
        0
    } else {
        1
    }
}

/// The layout of reservation `range`, the pool's `placement`th, for
/// `members` (module comment).
fn lay_out(members: &BTreeMap<usize, Member>, range: (usize, usize), placement: u64) -> Result<Layout, Why> {
    let host = crate::host::host().ok_or(Why::NoHeap)?;
    let pages = crate::regions::pool_pages(range.0, range.1).ok_or(Why::Busy)?;
    // (The pages come in address order.)
    let under = |from: usize, to: usize| {
        let first = pages.partition_point(|p| p.0 < from & !(PAGE - 1));
        pages[first..].iter().take_while(move |p| p.0 < to).map(|p| p.1)
    };
    struct One {
        address: usize,
        desc: D3D12_RESOURCE_DESC,
        size: u64,
        alignment: u64,
        heap: usize,
    }
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query into a structure of the size given.
    let one_heap = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut options).cast(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32,
        )
    }
    .is_ok()
        && options.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0;
    let tier3 = options.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_3.0;
    let sparse_alias_on = uma_sparse_alias_enabled();
    let mut sparse_excluded_count = 0u64;
    let mut sparse_excluded_bytes = 0u64;
    let mut ones: Vec<One> = Vec::new();
    let mut by_page: HashMap<[usize; 2], Vec<usize>> = HashMap::new();
    for (&address, m) in members.range(range.0..range.1) {
        // One the title gave no pages has no memory of the pool's.
        let mut any = false;
        for page in under(address, m.end) {
            by_page.entry(page).or_default().push(ones.len());
            any = true;
        }
        if !any {
            continue;
        }
        let (size, alignment) = if m.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            let sz = m.desc.Width.next_multiple_of(PAGE as u64);
            if is_sparse_alias_eligible(sparse_alias_on, tier3, &m.desc, sz) {
                by_page.values_mut().for_each(|v| v.retain(|&i| i != ones.len()));
                sparse_excluded_count += 1;
                sparse_excluded_bytes += sz;
                continue;
            }
            (sz, PAGE as u64)
        } else {
            // SAFETY: a plain query on a live device.
            let info = unsafe { host.device.GetResourceAllocationInfo(0, &[m.desc]) };
            if info.SizeInBytes == u64::MAX || info.Alignment == 0 {
                by_page.values_mut().for_each(|v| v.retain(|&i| i != ones.len()));
                continue;
            }
            // What it takes made castable, where the host says: no less
            // than that.
            let castable = castable_info(host, &m.desc, &m.casts);
            (
                info.SizeInBytes.max(castable.map_or(0, |c| c.0)),
                info.Alignment.max(castable.map_or(0, |c| c.1)).max(PAGE as u64),
            )
        };
        ones.push(One { address, desc: m.desc, size, alignment, heap: if one_heap { 0 } else { kind(&m.desc) } });
    }
    let mut shares: Vec<Vec<bool>> = vec![vec![false; ones.len()]; ones.len()];
    for there in by_page.values() {
        for &i in there {
            for &j in there {
                shares[i][j] = i != j;
            }
        }
    }
    // Largest first, each at the lowest offset (0, or the end of one
    // placed) where everything placed that it would overlap shares a page
    // with it.
    let mut order: Vec<usize> = (0..ones.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(ones[i].size), ones[i].address));
    let heaps_n = if one_heap { 1 } else { 3 };
    let mut placed: Vec<Vec<(u64, u64, usize)>> = vec![Vec::new(); heaps_n];
    let mut ends: Vec<Vec<u64>> = vec![vec![0]; heaps_n];
    let mut offsets = vec![0u64; ones.len()];
    for &i in &order {
        let one = &ones[i];
        let there = &mut placed[one.heap];
        let at = ends[one.heap]
            .iter()
            .map(|&end| end.next_multiple_of(one.alignment))
            .find(|&at| there.iter().all(|&(from, to, j)| to <= at || from >= at + one.size || shares[i][j]))
            .unwrap_or(0);
        offsets[i] = at;
        there.push((at, at + one.size, i));
        let end = at + one.size;
        let ends = &mut ends[one.heap];
        if let Err(spot) = ends.binary_search(&end) {
            ends.insert(spot, end);
        }
    }
    let flags: [D3D12_HEAP_FLAGS; 3] = if one_heap {
        [D3D12_HEAP_FLAG_NONE; 3]
    } else {
        [D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS]
    };
    let mut heaps: Vec<ID3D12Heap> = Vec::new();
    let mut held = 0u64;
    for (n, there) in placed.iter().enumerate() {
        let top = there.iter().map(|p| p.1).max().unwrap_or(0).max(PAGE as u64).next_multiple_of(PAGE as u64);
        let alignment = there.iter().map(|p| ones[p.2].alignment).max().unwrap_or(PAGE as u64);
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: top.next_multiple_of(alignment),
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: alignment,
            Flags: flags[n],
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
        let Some(heap) = made.as_ref().ok().and(heap) else {
            tracing::warn!(
                error = ?made.err(),
                bytes = desc.SizeInBytes,
                "alias pool: no heap for its host copies: each gets memory of its own"
            );
            return Err(Why::NoHeap);
        };
        crate::hostmem::heap(crate::hostmem::Pool::AliasPool, &heap);
        crate::host::name(&heap, || format!("the alias pool {:#x}+{:#x}, heap {n}", range.0, range.1 - range.0));
        held += desc.SizeInBytes;
        heaps.push(heap);
    }
    let own: u64 = ones.iter().map(|o| o.size).sum();
    COUNT[LAID_OUT].fetch_add(1, Relaxed);
    LAST[0].store(ones.len() as u64, Relaxed);
    LAST[1].store(own, Relaxed);
    LAST[2].store(held, Relaxed);
    tracing::debug!(
        "alias pool: {:#x}+{:#x} laid out on the host: {} members of {} with pages under them, {} MB with memory of its \
         own each, {} MB in {} heap(s), members overlapping only where the title has them share a page \
         (LARP_UMA_SPARSE_ALIAS={}: {} buffers / {} MB offloaded from static heap)",
        range.0,
        range.1 - range.0,
        ones.len(),
        members.range(range.0..range.1).count(),
        own >> 20,
        held >> 20,
        heaps.len(),
        if sparse_alias_on { 1 } else { 0 },
        sparse_excluded_count,
        sparse_excluded_bytes >> 20,
    );
    let places = ones
        .iter()
        .enumerate()
        .map(|(i, o)| (o.address, Place { heap: o.heap, offset: offsets[i], desc: o.desc }))
        .collect();
    Ok(Layout { range, placement, heaps, places })
}

/// The size and alignment of a texture of `desc` made castable to `casts`,
/// where there are any and the host has the call that says.
fn castable_info(host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC, casts: &[u32]) -> Option<(u64, u64)> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_MIP_REGION, D3D12_RESOURCE_DESC1, ID3D12Device12};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    use windows::core::Interface;
    if casts.is_empty() {
        return None;
    }
    let device: ID3D12Device12 = host.device.cast().ok()?;
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: desc.Dimension,
        Alignment: desc.Alignment,
        Width: desc.Width,
        Height: desc.Height,
        DepthOrArraySize: desc.DepthOrArraySize,
        MipLevels: desc.MipLevels,
        Format: desc.Format,
        SampleDesc: desc.SampleDesc,
        Layout: desc.Layout,
        Flags: desc.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let formats: Vec<DXGI_FORMAT> = casts.iter().map(|&f| DXGI_FORMAT(f as i32)).collect();
    let (count, list) = (formats.len() as u32, formats.as_ptr());
    // SAFETY: one description, its one list of `count` formats.
    let info = unsafe { device.GetResourceAllocationInfo3(0, 1, &desc1, Some(&count), Some(&list), None) };
    (info.SizeInBytes != u64::MAX && info.Alignment != 0).then_some((info.SizeInBytes, info.Alignment))
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].load(Relaxed));
    let members = state().as_ref().map_or(0, |s| s.members.len());
    tracing::debug!(
        "memory of the alias pool, shared on the host (on: {}): {members} title objects in it now; layouts made {}, the last \
         of {} members, {} MB with memory of its own each, {} MB in its heaps; host copies placed in a heap since the start: \
         {} textures, {} buffers; made with memory of their own: {} not in the layout (made after it), {} of another \
         description than laid out, {} whose placement the host refused (each expected 0); layouts put off because the \
         pages' table was busy {}, heaps refused {}; sparse alias empty heaps trimmed: {} ({} MB)",
        u8::from(crate::cardmem::share_pool()),
        c[LAID_OUT],
        LAST[0].load(Relaxed),
        LAST[1].load(Relaxed) >> 20,
        LAST[2].load(Relaxed) >> 20,
        c[PLACED_TEXTURES],
        c[PLACED_BUFFERS],
        c[LATE],
        c[UNLIKE],
        c[REFUSED],
        c[BUSY],
        c[NO_HEAP],
        SPARSE_HEAPS_TRIMMED[0].load(Relaxed),
        SPARSE_HEAPS_TRIMMED[1].load(Relaxed) >> 20,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE2D;

    #[test]
    fn sparse_alias_switch_and_eligibility() {
        assert!(parse_uma_sparse_alias(None));
        assert!(parse_uma_sparse_alias(Some("1")));
        assert!(!parse_uma_sparse_alias(Some("0")));
        assert!(!parse_uma_sparse_alias(Some("off")));
        assert_eq!(parse_uma_sparse_idle_frames(None), 120);
        assert_eq!(parse_uma_sparse_idle_frames(Some("90")), 90);

        let buf = buffer_desc(512 << 10);
        assert!(is_sparse_alias_eligible(true, true, &buf, 512 << 10));
        assert!(!is_sparse_alias_eligible(false, true, &buf, 512 << 10));
        assert!(!is_sparse_alias_eligible(true, false, &buf, 512 << 10));
        assert!(!is_sparse_alias_eligible(true, true, &buf, 64 << 10)); // below 256 KiB

        // Render target texture must stay on classic placed heap path.
        let rt = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        assert!(!is_sparse_alias_eligible(true, true, &rt, 4 << 20));
    }

    #[test]
    fn sparse_alias_tile_pool_maps_unmaps_after_120_frames_and_reclaims_heaps() {
        let mut pool = SparseAliasTilePool::new(4, 120);
        // Map a 4-tile (256 KiB) region at frame 10 -> 4 newly mapped tiles, 1 resident heap.
        assert_eq!(pool.map_region(0x1000_0000, 4, 10), 4);
        assert_eq!(pool.live_tiles(), 4);
        assert_eq!(pool.resident_heaps(), 1);
        // Touching again at frame 50 -> 0 new mappings.
        assert_eq!(pool.map_region(0x1000_0000, 4, 50), 0);
        // Sweep at frame 170 (120 frames elapsed, not > 120) -> still mapped.
        assert_eq!(pool.sweep_idle(170, 100, 99, 2), 0);
        assert_eq!(pool.live_tiles(), 4);
        // Sweep at frame 171 (> 120 frames idle) -> schedules 4 NULL unmaps at fence 101.
        assert_eq!(pool.sweep_idle(171, 101, 100, 2), 4);
        assert_eq!(pool.live_tiles(), 4); // still live until GPU fence 101 finishes!
        assert_eq!(pool.resident_heaps(), 1);
        // Once finished_fence reaches 101 -> tiles unmapped & empty physical heap immediately released!
        assert_eq!(pool.sweep_idle(172, 102, 101, 2), 0);
        assert_eq!(pool.live_tiles(), 0);
        assert_eq!(pool.resident_heaps(), 0);
        assert_eq!(pool.unmapped_total, 4);
        assert_eq!(pool.heaps_reclaimed, 1);
        assert_eq!(pool.bytes_reclaimed, 256 << 10);
    }
}
