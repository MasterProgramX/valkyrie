//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed (two release runs on a card with a budget of
//! 7.1 GB, as a Series S: 11.8 and 13.6 GB in use at the removal). Nothing
//! of the title's sizes itself by the host's card (its budgets are constants
//! by console), so the bound is the layer's to keep. `crate::hostmem` is
//! the account of what each pool holds; this module is what is done with it.
//!
//! **The figures.** The system's budget and use ([`figures`]) are asked once
//! a frame and held: every reader in a frame goes by the same figures, and
//! a copy made on a title thread costs no call into the system. The launch
//! may name a lower budget (`larp run --card-budget`, [`ask`]): for a
//! card other programs share, and for a run on a large card that is to
//! behave as a small one.
//!
//! **The target** is the budget less a margin ([`Figures::target`]): the
//! system's budget moves by hundreds of MB while a title runs, and what no
//! pool names (the runtime's and the driver's own) grows with it. The layer
//! aims to keep the use at or under the target.
//!
//! **The classes.** A pool is of one class ([`Class`]), which says what is
//! done with it when the use nears the target, in this order:
//! - a cache is dropped (the kept mip textures, `crate::mips` `Store::trim`;
//!   free space of the layer's heaps);
//! - what can be placed in the PC's memory instead is placed there
//!   ([`may_place`], asked when a copy is made);
//! - the title's own demand is left to the title, which bounds it by its
//!   stream budget: that budget stepped down while the world ran had the
//!   title retry refused loads tens of thousands of times a frame and shed
//!   slowly, so nothing here moves it; the player can ask for coarser
//!   streamed textures (the texture detail, [`ask_texture_drop`]), which the
//!   title then streams by its own level choice;
//! - the rest is required and is never refused.
//!
//! What was given up is counted in every build and said with the account's
//! line ([`line`]).

use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::hostmem::Pool;

/// What may be done with a pool's memory when the use nears the target
/// (module comment), in the order it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// Held to save work, made again from what the title or the layer still
    /// has: dropped first.
    Cache = 0,
    /// On the card for speed, with a variant in the PC's memory.
    Placeable,
    /// What the title streams, bounded by its own stream budget.
    TitleDemand,
    /// What the title's frame cannot do without.
    Required,
}

/// Every class, in [`Class`]'s order, with its name in the line.
pub(crate) const CLASSES: [(Class, &str); 4] = [
    (Class::Cache, "cache"),
    (Class::Placeable, "placeable"),
    (Class::TitleDemand, "the title's streaming"),
    (Class::Required, "required"),
];

/// The class of `pool`'s memory on the card. The streamed textures are two
/// classes in one pool: the kept ones are a cache, counted apart by the
/// caller (`crate::mips::kept_bytes`).
pub(crate) fn class(pool: Pool) -> Class {
    match pool {
        Pool::Streamed | Pool::Geometry => Class::TitleDemand,
        Pool::Copies | Pool::Bind => Class::Placeable,
        Pool::Textures
        | Pool::FedHeap
        | Pool::RayTracing
        | Pool::FrameGen
        | Pool::Sharpen
        | Pool::Upload
        | Pool::ReadBack
        | Pool::Diagnostics
        | Pool::AliasPool => Class::Required,
    }
}

/// Whether aggressive VRAM heap best-fit packing and empty-heap trimming under
/// budget pressure are enabled (`LARP_VRAM_OPT`, on by default; set to `0` to disable).
pub(crate) fn vram_opt_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let enabled = std::env::var("LARP_VRAM_OPT")
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"))
            .unwrap_or(true);
        tracing::info!(enabled, "LARP_VRAM_OPT: VRAM heap best-fit & pressure trimming");
        enabled
    })
}

/// Percentage of DXGI local VRAM budget at which `LARP_VRAM_OPT` trims empty
/// spare `Kind::Card` heaps and steers placeable buffers to system RAM.
pub(crate) const VRAM_PRESSURE_PCT: u64 = 88;

/// Non-local (shared RAM) spillover threshold (bytes) that also triggers VRAM
/// pressure relief when local usage is already elevated (>= 75% of budget).
/// Slice #10: restored to stable 512 MiB / 75% default (avoiding premature texture
/// eviction churn seen at 256 MiB / 70%).
const SHARED_SPILL_PRESSURE: u64 = 512 << 20;

/// Returns `true` when local VRAM usage has reached or exceeded [`VRAM_PRESSURE_PCT`]
/// of the active DXGI budget, or when significant spillover into shared system RAM
/// is occurring while local VRAM is already >= 75% full.
#[inline]
pub(crate) fn is_under_vram_pressure(f: &Figures) -> bool {
    if f.budget == 0 {
        return false;
    }
    if f.used.saturating_mul(100) >= f.budget.saturating_mul(VRAM_PRESSURE_PCT) {
        return true;
    }
    f.shared_used >= SHARED_SPILL_PRESSURE && f.used.saturating_mul(100) >= f.budget.saturating_mul(75)
}

/// Non-blocking check against the most recently polled DXGI memory figures.
pub(crate) fn under_vram_pressure() -> bool {
    let l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    l.figures.is_some_and(|f| is_under_vram_pressure(&f))
}

/// Parses the Vertical Slice #2 master switch (`LARP_RE_SLICE2`) together with a granular
/// switch (`LARP_DXGI_STREAM_FEEDBACK` or `LARP_GBUF_WRITEONCE`). Both default to enabled (`1`).
pub(crate) fn parse_re_slice2_switch(master: Option<&str>, specific: Option<&str>) -> bool {
    let enabled = |v: Option<&str>| {
        !matches!(
            v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
            Some("0" | "false" | "off" | "no")
        )
    };
    enabled(master) && enabled(specific)
}

/// Whether the DXGI -> streaming/mips hysteresis feedback loop is enabled
/// (`LARP_RE_SLICE2` + `LARP_DXGI_STREAM_FEEDBACK`, default on).
pub(crate) fn dxgi_stream_feedback_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = parse_re_slice2_switch(
            std::env::var("LARP_RE_SLICE2").ok().as_deref(),
            std::env::var("LARP_DXGI_STREAM_FEEDBACK").ok().as_deref(),
        );
        tracing::info!(enabled = on, "LARP_DXGI_STREAM_FEEDBACK: DXGI hysteresis streaming pressure loop");
        on
    })
}

/// Title address of `g_mem_stream_pressure` (`u8`, e.g. RVA `0x098CC2A6`), registered at
/// launch when the build table has it so DXGI pressure can signal RAGE's mip scheduler.
static STREAM_PRESSURE_ADDR: AtomicUsize = AtomicUsize::new(0);

/// Registers the mapped address of `g_mem_stream_pressure` (`u8`) in the title image.
pub fn register_stream_pressure(addr: usize) {
    STREAM_PRESSURE_ADDR.store(addr, Relaxed);
}

/// Discrete DXGI VRAM pressure states with deadband hysteresis and cooldown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub(crate) enum StreamPressureLevel {
    Normal = 0,
    Elevated = 1,
    Critical = 2,
}

impl StreamPressureLevel {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Elevated,
            2 => Self::Critical,
            _ => Self::Normal,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Elevated => "elevated",
            Self::Critical => "critical",
        }
    }
}

// Hysteresis thresholds (separate enter/exit bands to prevent oscillation):
// - Elevated enter: local >= 86% OR (shared >= 384 MiB AND local >= 78%)
// - Elevated exit:  local <= 79% AND shared <= 192 MiB
// - Critical enter: local >= 93% OR (shared >= 768 MiB AND local >= 84%)
// - Critical exit:  local <= 85% AND shared <= 448 MiB
const ELEVATED_ENTER_LOCAL_PCT: u64 = 86;
const ELEVATED_ENTER_SHARED_BYTES: u64 = 384 << 20;
const ELEVATED_ENTER_SHARED_LOCAL_PCT: u64 = 78;
const ELEVATED_EXIT_LOCAL_PCT: u64 = 79;
const ELEVATED_EXIT_SHARED_BYTES: u64 = 192 << 20;

const CRITICAL_ENTER_LOCAL_PCT: u64 = 93;
const CRITICAL_ENTER_SHARED_BYTES: u64 = 768 << 20;
const CRITICAL_ENTER_SHARED_LOCAL_PCT: u64 = 84;
const CRITICAL_EXIT_LOCAL_PCT: u64 = 85;
const CRITICAL_EXIT_SHARED_BYTES: u64 = 448 << 20;

/// Sustained frames / elapsed time required before escalating (filters 1-frame spikes).
const ESCALATE_MIN_FRAMES: u64 = 15;
const ESCALATE_MIN_MS: u64 = 500;
/// Minimum cooldown (BOTH frames AND wall-clock time) before relaxing a pressure state.
const RELAX_COOLDOWN_FRAMES: u64 = 90;
const RELAX_COOLDOWN_MS: u64 = 3_000;

/// Hysteresis state machine translating DXGI `Figures` into stable streaming pressure.
#[derive(Debug, Clone)]
pub(crate) struct DxgiStreamFeedback {
    level: StreamPressureLevel,
    last_transition_frame: u64,
    last_transition_ms: u64,
    pending_up_target: Option<StreamPressureLevel>,
    pending_up_since_frame: u64,
    pending_up_since_ms: u64,
}

impl DxgiStreamFeedback {
    pub(crate) const fn new() -> Self {
        Self {
            level: StreamPressureLevel::Normal,
            last_transition_frame: 0,
            last_transition_ms: 0,
            pending_up_target: None,
            pending_up_since_frame: 0,
            pending_up_since_ms: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn level(&self) -> StreamPressureLevel {
        self.level
    }

    fn meets_elevated_enter(f: &Figures) -> bool {
        if f.budget == 0 {
            return false;
        }
        f.used.saturating_mul(100) >= f.budget.saturating_mul(ELEVATED_ENTER_LOCAL_PCT)
            || (f.shared_used >= ELEVATED_ENTER_SHARED_BYTES
                && f.used.saturating_mul(100) >= f.budget.saturating_mul(ELEVATED_ENTER_SHARED_LOCAL_PCT))
    }

    fn meets_elevated_exit(f: &Figures) -> bool {
        if f.budget == 0 {
            return true;
        }
        f.used.saturating_mul(100) <= f.budget.saturating_mul(ELEVATED_EXIT_LOCAL_PCT)
            && f.shared_used <= ELEVATED_EXIT_SHARED_BYTES
    }

    fn meets_critical_enter(f: &Figures) -> bool {
        if f.budget == 0 {
            return false;
        }
        f.used.saturating_mul(100) >= f.budget.saturating_mul(CRITICAL_ENTER_LOCAL_PCT)
            || (f.shared_used >= CRITICAL_ENTER_SHARED_BYTES
                && f.used.saturating_mul(100) >= f.budget.saturating_mul(CRITICAL_ENTER_SHARED_LOCAL_PCT))
    }

    fn meets_critical_exit(f: &Figures) -> bool {
        if f.budget == 0 {
            return true;
        }
        f.used.saturating_mul(100) <= f.budget.saturating_mul(CRITICAL_EXIT_LOCAL_PCT)
            && f.shared_used <= CRITICAL_EXIT_SHARED_BYTES
    }

    /// Evaluates `f` at `(frame, now_ms)` and returns `Some((old, new))` on a state change.
    pub(crate) fn update(
        &mut self,
        f: &Figures,
        frame: u64,
        now_ms: u64,
    ) -> Option<(StreamPressureLevel, StreamPressureLevel)> {
        let want_up = if Self::meets_critical_enter(f) && self.level < StreamPressureLevel::Critical {
            Some(StreamPressureLevel::Critical)
        } else if Self::meets_elevated_enter(f) && self.level < StreamPressureLevel::Elevated {
            Some(StreamPressureLevel::Elevated)
        } else {
            None
        };

        if let Some(target) = want_up {
            match self.pending_up_target {
                Some(prev) if prev <= target => {
                    // Keep earliest escalation start time; upgrade target if pressure jumped to Critical.
                    self.pending_up_target = Some(target);
                    let frames_held = frame.saturating_sub(self.pending_up_since_frame);
                    let ms_held = now_ms.saturating_sub(self.pending_up_since_ms);
                    if frames_held >= ESCALATE_MIN_FRAMES || ms_held >= ESCALATE_MIN_MS {
                        let old = self.level;
                        self.level = target;
                        self.last_transition_frame = frame;
                        self.last_transition_ms = now_ms;
                        self.pending_up_target = None;
                        return Some((old, target));
                    }
                }
                _ => {
                    self.pending_up_target = Some(target);
                    self.pending_up_since_frame = frame;
                    self.pending_up_since_ms = now_ms;
                }
            }
            return None;
        }

        // Not escalating: clear any transient spike timer.
        self.pending_up_target = None;

        // Check relaxation with strict deadband + minimum frame & wall-clock cooldown.
        let frames_since = frame.saturating_sub(self.last_transition_frame);
        let ms_since = now_ms.saturating_sub(self.last_transition_ms);
        if frames_since < RELAX_COOLDOWN_FRAMES || ms_since < RELAX_COOLDOWN_MS {
            return None;
        }

        let next_down = match self.level {
            StreamPressureLevel::Critical if Self::meets_critical_exit(f) => Some(StreamPressureLevel::Elevated),
            StreamPressureLevel::Elevated if Self::meets_elevated_exit(f) => Some(StreamPressureLevel::Normal),
            _ => None,
        };
        if let Some(target) = next_down {
            let old = self.level;
            self.level = target;
            self.last_transition_frame = frame;
            self.last_transition_ms = now_ms;
            return Some((old, target));
        }
        None
    }
}

static STREAM_FEEDBACK: Mutex<DxgiStreamFeedback> = Mutex::new(DxgiStreamFeedback::new());
static STREAM_FEEDBACK_LEVEL: AtomicU8 = AtomicU8::new(0);
static FEEDBACK_EPOCH: OnceLock<Instant> = OnceLock::new();
static DXGI_FEEDBACK_ELEVATED: AtomicU64 = AtomicU64::new(0);
static DXGI_FEEDBACK_CRITICAL: AtomicU64 = AtomicU64::new(0);
static DXGI_FEEDBACK_RELAXED: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn stream_feedback_level() -> StreamPressureLevel {
    if !dxgi_stream_feedback_enabled() {
        return StreamPressureLevel::Normal;
    }
    StreamPressureLevel::from_u8(STREAM_FEEDBACK_LEVEL.load(Relaxed))
}

fn apply_stream_pressure_flag(level: StreamPressureLevel) {
    let addr = STREAM_PRESSURE_ADDR.load(Relaxed);
    if addr == 0 {
        return;
    }
    let val = u8::from(level != StreamPressureLevel::Normal);
    // SAFETY: `addr` was registered from the build-verified `mip_counts.pressure` RVA
    // (`g_mem_stream_pressure`, u8) inside the mapped title image.
    unsafe { (addr as *mut u8).write_volatile(val) };
}

fn step_dxgi_stream_feedback(f: &Figures, frame: u64) {
    if !dxgi_stream_feedback_enabled() {
        return;
    }
    let now_ms = FEEDBACK_EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64;
    let transition = {
        let mut fb = STREAM_FEEDBACK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        fb.update(f, frame, now_ms)
    };
    if let Some((old, new)) = transition {
        STREAM_FEEDBACK_LEVEL.store(new as u8, Relaxed);
        apply_stream_pressure_flag(new);
        match new {
            StreamPressureLevel::Elevated if old < new => {
                DXGI_FEEDBACK_ELEVATED.fetch_add(1, Relaxed);
            }
            StreamPressureLevel::Critical => {
                DXGI_FEEDBACK_CRITICAL.fetch_add(1, Relaxed);
            }
            _ if new < old => {
                DXGI_FEEDBACK_RELAXED.fetch_add(1, Relaxed);
            }
            _ => {}
        }
        tracing::info!(
            from = old.name(),
            to = new.name(),
            used_mb = f.used >> 20,
            budget_mb = f.budget >> 20,
            shared_mb = f.shared_used >> 20,
            title_flag = STREAM_PRESSURE_ADDR.load(Relaxed) != 0,
            "LARP_DXGI_STREAM_FEEDBACK: VRAM pressure state transition"
        );
    }
}

/// The budget the launch asked for, in bytes; 0: the system's.
static ASKED: AtomicU64 = AtomicU64::new(0);

/// The launch names a budget of the card's memory (`larp run
/// --card-budget`), in bytes: it takes the place of the system's where it
/// is lower. Call before the title runs.
pub fn ask(budget: Option<u64>) {
    ASKED.store(budget.unwrap_or(0), Relaxed);
    if let Some(b) = budget {
        tracing::info!("card memory: budget {} MB (--card-budget); the lower of it and the system's holds", b >> 20);
    }
}

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The budget: the system's, or the launch's where that is lower.
    pub(crate) budget: u64,
    /// The system's own budget.
    pub(crate) system: u64,
    /// The card's own memory in use, by the system's count.
    pub(crate) used: u64,
    /// Non-local (shared system RAM) memory in use by this process, as reported by DXGI.
    pub(crate) shared_used: u64,
}

impl Figures {
    /// What the layer aims to stay under: the budget less a sixteenth of
    /// it, at least [`MARGIN_LEAST`].
    pub(crate) fn target(&self) -> u64 {
        self.budget.saturating_sub((self.budget / 16).max(MARGIN_LEAST))
    }

    /// The free space the streamed textures' heaps are held at while the
    /// use is near the target (`crate::mips` `Store::trim`): what the
    /// textures of the next frames take with no heap made. A sixteenth of
    /// the budget, between `reserve_least` (128 MiB on <= 8.5 GiB cards with
    /// `LARP_VRAM_OPT=1`, else 256 MiB) and [`RESERVE_MOST`].
    pub(crate) fn reserve(&self) -> u64 {
        let least = if vram_opt_enabled() && self.budget <= (8704 << 20) {
            RESERVE_LEAST_CONSTRAINED
        } else {
            RESERVE_LEAST
        };
        (self.budget / 16).clamp(least, RESERVE_MOST)
    }
}

/// The least margin between the budget and the target.
const MARGIN_LEAST: u64 = 256 << 20;
/// The bounds of [`Figures::reserve`].
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_LEAST_CONSTRAINED: u64 = 128 << 20;
const RESERVE_MOST: u64 = 1 << 30;

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// The last look at the system: the frame and the time of it, what it
/// gave, and the bytes of the streamed textures' heaps then.
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Figures>,
    heaps: u64,
}

static LOOK: Mutex<Look> = Mutex::new(Look { frame: 0, at: None, figures: None, heaps: 0 });

/// The figures of this frame and the streamed textures' heaps' bytes at the
/// look that gave them; the system is asked at the first call of a frame
/// (and after [`HELD`] where none begins). `None`: the system reports none.
fn look() -> (Option<Figures>, u64) {
    let frame = crate::frame::current();
    let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if l.at.is_some_and(|at| l.frame == frame && at.elapsed() < HELD) {
        return (l.figures, l.heaps);
    }
    let asked = ASKED.load(Relaxed);
    l.figures = crate::host::host().and_then(|h| h.video_memory()).map(|[system, used, _shared_budget, shared_used]| Figures {
        budget: if asked == 0 { system } else { system.min(asked) },
        system,
        used,
        shared_used,
    });
    l.heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
    PLACED_SINCE.store(0, Relaxed);
    (l.frame, l.at) = (frame, Some(Instant::now()));
    add(LOOKS, 1);
    if l.figures.is_some_and(|f| f.used > f.target()) {
        add(LOOKS_OVER, 1);
    }
    let pressure = vram_opt_enabled() && l.figures.is_some_and(|f| is_under_vram_pressure(&f));
    let out = (l.figures, l.heaps);
    drop(l);
    if let Some(ref f) = out.0 {
        step_dxgi_stream_feedback(f, frame);
    }
    if pressure || stream_feedback_level() != StreamPressureLevel::Normal {
        let freed = crate::heaps::trim_empty_heaps(true);
        if freed > 0 {
            tracing::debug!(freed_mb = freed >> 20, "LARP_VRAM_OPT: released empty card heaps under VRAM pressure");
        }
    }
    out
}

/// The card's memory as the layer goes by it this frame; `None`: the
/// system reports no figures.
pub(crate) fn figures() -> Option<Figures> {
    look().0
}

/// The texture detail the player asked for (`larp_game` `settings.rs`
/// `Target::TextureDetail`): how many levels below the title's choice every
/// streamed texture is asked for, 0 to 2. The title's own band choice is
/// replaced whole by one that takes this many bands off its answer
/// (`apps/larp` `hooks.rs` `stream_band`); the title then drops the
/// levels through its own jobs and sets its own views. Textures loaded
/// whole with their resource have no bands and keep every level.
static TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);

/// Whether the title's band choice is the layer's (`stream_band` placed).
static TEXTURE_DROP_PLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The player's texture detail: `levels` below the title's choice.
pub fn ask_texture_drop(levels: u32) {
    let levels = levels.min(MOST_TEXTURE_DROP);
    if TEXTURE_DROP.swap(u64::from(levels), Relaxed) != u64::from(levels) {
        tracing::info!("card memory: streamed textures {levels} levels below the title's choice");
    }
}

/// The most levels [`ask_texture_drop`] takes: the bands are four, and the
/// coarsest stays.
const MOST_TEXTURE_DROP: u32 = 2;

/// The levels below the title's choice; read at every band the title
/// chooses.
pub fn texture_drop() -> u32 {
    TEXTURE_DROP.load(Relaxed) as u32
}

/// The title's band choice is the layer's: [`ask_texture_drop`] reaches it.
pub fn texture_drop_placed() {
    TEXTURE_DROP_PLACED.store(true, Relaxed);
}

/// The texture detail's line for the menu: empty when it takes effect.
pub fn texture_drop_status() -> String {
    if TEXTURE_DROP_PLACED.load(Relaxed) {
        String::new()
    } else {
        "not in effect: the title's band choice is not the layer's on this build".to_owned()
    }
}

/// Whether the streamed textures' heaps may grow by `bytes`: the use, with
/// what those heaps grew by since the frame's look, stays at or under the
/// target. With no figures, they may.
pub(crate) fn may_grow(bytes: u64) -> bool {
    let (Some(f), at_look) = look() else { return true };
    let grown = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps.saturating_sub(at_look));
    f.used + grown + bytes <= f.target()
}

/// Optional explicit percentage of the card budget (`LARP_VRAM_TRIM_PCT`, 50–95) at
/// which `crate::mips` begins proactive LRU trimming before RAM spillover.
fn asked_trim_pct() -> Option<u64> {
    static ASKED: OnceLock<Option<u64>> = OnceLock::new();
    *ASKED.get_or_init(|| {
        let Ok(raw) = std::env::var("LARP_VRAM_TRIM_PCT") else {
            return None;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        match trimmed.parse::<u64>() {
            Ok(pct) if (50..=95).contains(&pct) => {
                tracing::info!("card memory: early LRU mip trim threshold set to {pct}% (LARP_VRAM_TRIM_PCT)");
                Some(pct)
            }
            _ => {
                tracing::warn!("card memory: LARP_VRAM_TRIM_PCT={trimmed} is not 50 to 95; dynamic threshold used");
                None
            }
        }
    })
}

/// How many bytes `crate::mips` should hold free inside streamed texture heaps.
/// On constrained GPUs (`<= 8.5 GiB` budget) and/or when frame generation is active,
/// begins progressive LRU trimming around 72–75% of budget so cold mips release before
/// `may_place` hits its 80% system-RAM spillover threshold.
pub(crate) fn trim_asked(f: &Figures) -> u64 {
    let target_asked = (f.used + f.reserve()).saturating_sub(f.target());
    let pct = if let Some(explicit) = asked_trim_pct() {
        Some(explicit)
    } else {
        let constrained = f.budget <= (8704 << 20);
        let fg_on = crate::dlssfg::generated_each() > 0;
        match (constrained, fg_on) {
            (true, true) => Some(72),
            (true, false) | (false, true) => Some(75),
            (false, false) => None,
        }
    };
    let feedback_asked = match stream_feedback_level() {
        StreamPressureLevel::Normal => 0,
        StreamPressureLevel::Elevated => {
            let ceil = f.budget * 82 / 100;
            f.used.saturating_sub(ceil).saturating_add(f.shared_used / 2)
        }
        StreamPressureLevel::Critical => {
            let ceil = f.budget * 74 / 100;
            f.used.saturating_sub(ceil).saturating_add(f.shared_used)
        }
    };
    let Some(pct) = pct else {
        return target_asked.max(feedback_asked);
    };
    static LOGGED_DYNAMIC: std::sync::Once = std::sync::Once::new();
    if asked_trim_pct().is_none() {
        LOGGED_DYNAMIC.call_once(|| {
            tracing::info!(
                budget_mb = f.budget >> 20,
                fg = crate::dlssfg::generated_each() > 0,
                trim_pct = pct,
                "card memory: dynamic early LRU mip trim active before 80% RAM spillover"
            );
        });
    }
    let early_ceil = f.budget * pct / 100;
    target_asked.max(f.used.saturating_sub(early_ceil)).max(feedback_asked)
}

/// Whether a copy of title memory of `bytes` may be made in the card's
/// memory instead of the PC's (`crate::shadow`): with it the use stays
/// under four fifths of the budget. Copies are made as the world loads,
/// before its textures and targets are on the card: the fifth is theirs.
/// With no figures, it may. What was allowed since the frame's look is
/// counted with the use: a load makes many copies between two looks.
pub(crate) fn may_place(bytes: u64) -> bool {
    let Some(f) = figures() else { return true };
    if (vram_opt_enabled() && is_under_vram_pressure(&f))
        || stream_feedback_level() == StreamPressureLevel::Critical
    {
        return false;
    }
    let may = f.used + PLACED_SINCE.load(Relaxed) + bytes <= f.budget / 10 * 8;
    if may {
        PLACED_SINCE.fetch_add(bytes, Relaxed);
    }
    may
}

/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (`crate::poolheap`): on a card whose
/// budget is under [`SHARE_UNDER`]. Sharing saves memory and nothing else,
/// so a card with room keeps a host copy of its own for each resource.
/// `LARP_ALIAS_SHARE=1` or `0` says it for the run, whatever the card.
pub(crate) fn share_pool() -> bool {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| match std::env::var("LARP_ALIAS_SHARE").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        });
    // By the first figures there are, and then for the run: the budget
    // moves while the title runs, and a pool laid out is not taken apart.
    static BY_BUDGET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ASKED.unwrap_or_else(|| match BY_BUDGET.get() {
        Some(&share) => share,
        None => figures().is_some_and(|f| *BY_BUDGET.get_or_init(|| f.budget < SHARE_UNDER)),
    })
}

/// The budget under which the alias pool's host copies share memory
/// ([`share_pool`]): as a Series S, with a host copy each, the layer held
/// 9.4 to 9.7 GB on the card. (The system's budget is under the card's
/// size: a card of 10 GB has about 9.)
const SHARE_UNDER: u64 = 10 << 30;

/// The bytes [`may_place`] allowed since the last look at the system.
static PLACED_SINCE: AtomicU64 = AtomicU64::new(0);

// What was given up and what went past the target, since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Kept textures dropped for the target, and their bytes.
pub(crate) const KEPT_DROPPED: usize = 2;
pub(crate) const KEPT_DROPPED_BYTES: usize = 3;
/// Textures placed in a heap made past the target (no room in the heaps
/// there were), and textures larger than a heap, given one of their own.
pub(crate) const PAST_TARGET: usize = 4;
pub(crate) const OWN_HEAP: usize = 5;
/// Streamed textures placed; those of them placed on 4 KiB, and the bytes
/// that took less than the default alignment would have
/// (`crate::texheap`).
pub(crate) const PLACED: usize = 6;
pub(crate) const PLACED_SMALL: usize = 7;
pub(crate) const PLACED_SMALL_SAVED: usize = 8;
const COUNTS: usize = 9;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

/// The budget's part of the account's line (`crate::hostmem` `line`), with
/// `kept` bytes of kept textures and the account `a`; the counts are since
/// the last call.
pub(crate) fn line(a: &crate::hostmem::Account, kept: u64) -> String {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let mb = |b: u64| b >> 20;
    let Some(f) = figures() else {
        return "; the card's budget: the system reports no figures, so nothing is bounded".to_owned();
    };
    let mut by = [0u64; CLASSES.len()];
    for (pool, bytes) in a.largest(crate::hostmem::Place::Card) {
        by[class(pool) as usize] += bytes;
    }
    // The kept textures are the streamed pool's cache; the heaps' free
    // space is nobody's.
    let kept = kept.min(by[Class::TitleDemand as usize]);
    by[Class::TitleDemand as usize] -= kept;
    by[Class::Cache as usize] += kept + a.free[crate::hostmem::Place::Card as usize];
    let named: u64 = by.iter().sum();
    by[Class::Required as usize] += f.used.saturating_sub(named);
    let classes = CLASSES.iter().map(|&(class, name)| format!("{name} {}", mb(by[class as usize]))).collect::<Vec<_>>().join(", ");
    let heaps = crate::texheap::blocks().map_or(String::new(), |[blocks, pooled, all]| {
        format!(
            "; the streamed textures' heaps: {blocks} of {} MB, {} MB in heaps of one texture",
            mb(crate::texheap::block_size()),
            mb(all.saturating_sub(pooled))
        )
    });
    let (wo_count, wo_bytes) = crate::wcheap::writeonce_stats();
    let fb_level = stream_feedback_level().name();
    let fb_elev = DXGI_FEEDBACK_ELEVATED.load(Relaxed);
    let fb_crit = DXGI_FEEDBACK_CRITICAL.load(Relaxed);
    let fb_relax = DXGI_FEEDBACK_RELAXED.load(Relaxed);
    format!(
        "; the card's budget: target {} of a budget of {}{}, the use {} it by {}; by class: {classes} (what no pool names \
         is with the required){heaps}; since the last line: {} of {} looks over the target, {} kept textures dropped for \
         it ({} MB), {} textures placed in a heap made past it, {} given a heap of their own; of {} streamed textures \
         placed {} on 4 KiB, {} MB less than at 64 KiB; slice2: dxgi_feedback={fb_level} (elev={fb_elev}, crit={fb_crit}, \
         relax={fb_relax}), gbuf_writeonce={wo_count} ({} MB)",
        mb(f.target()),
        mb(f.budget),
        if f.budget < f.system { " (--card-budget)" } else { "" },
        if f.used > f.target() { "over" } else { "under" },
        mb(f.used.abs_diff(f.target())),
        c[LOOKS_OVER],
        c[LOOKS],
        c[KEPT_DROPPED],
        mb(c[KEPT_DROPPED_BYTES]),
        c[PAST_TARGET],
        c[OWN_HEAP],
        c[PLACED],
        c[PLACED_SMALL],
        mb(c[PLACED_SMALL_SAVED]),
        mb(wo_bytes),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_pressure_threshold_triggers_at_88_percent() {
        let budget = 8000u64 << 20;
        let below = Figures { budget, system: budget, used: budget * 87 / 100, shared_used: 0 };
        let at = Figures { budget, system: budget, used: budget * 88 / 100, shared_used: 0 };
        let above = Figures { budget, system: budget, used: budget * 95 / 100, shared_used: 0 };
        let shared_spill = Figures { budget, system: budget, used: budget * 80 / 100, shared_used: 600 << 20 };
        let low_local_shared = Figures { budget, system: budget, used: budget * 60 / 100, shared_used: 600 << 20 };
        assert!(!is_under_vram_pressure(&below));
        assert!(is_under_vram_pressure(&at));
        assert!(is_under_vram_pressure(&above));
        assert!(is_under_vram_pressure(&shared_spill));
        assert!(!is_under_vram_pressure(&low_local_shared));
        let zero = Figures { budget: 0, system: 0, used: 1024, shared_used: 0 };
        assert!(!is_under_vram_pressure(&zero));
    }

    #[test]
    fn re_slice2_switch_parsing() {
        assert!(parse_re_slice2_switch(None, None));
        assert!(parse_re_slice2_switch(Some("1"), None));
        assert!(!parse_re_slice2_switch(Some("0"), None));
        assert!(!parse_re_slice2_switch(Some("off"), Some("1")));
        assert!(!parse_re_slice2_switch(Some("1"), Some("0")));
        assert!(!parse_re_slice2_switch(None, Some("false")));
    }

    #[test]
    fn dxgi_stream_feedback_hysteresis_deadband_and_cooldown() {
        let budget = 8000u64 << 20;
        let fig = |pct: u64, shared_mb: u64| Figures {
            budget,
            system: budget,
            used: budget * pct / 100,
            shared_used: shared_mb << 20,
        };
        let mut fb = DxgiStreamFeedback::new();
        assert_eq!(fb.level(), StreamPressureLevel::Normal);

        // 1) Transient 1-frame spike must NOT escalate.
        assert_eq!(fb.update(&fig(90, 0), 1, 100), None);
        assert_eq!(fb.level(), StreamPressureLevel::Normal);
        // Drops back next frame -> pending timer resets.
        assert_eq!(fb.update(&fig(70, 0), 2, 133), None);

        // 2) Sustained Elevated pressure (>= 15 frames) escalates Normal -> Elevated.
        assert_eq!(fb.update(&fig(87, 0), 10, 1_000), None);
        assert_eq!(fb.update(&fig(87, 0), 24, 1_400), None);
        assert_eq!(
            fb.update(&fig(87, 0), 25, 1_450),
            Some((StreamPressureLevel::Normal, StreamPressureLevel::Elevated))
        );
        assert_eq!(fb.level(), StreamPressureLevel::Elevated);

        // 3) Deadband check: 82% local (between 79% exit and 86% enter) must stay Elevated even after cooldown.
        assert_eq!(fb.update(&fig(82, 100), 200, 10_000), None);
        assert_eq!(fb.level(), StreamPressureLevel::Elevated);

        // 4) Sustained shared-RAM spillover (800 MiB at 85% local) escalates Elevated -> Critical.
        assert_eq!(fb.update(&fig(85, 800), 210, 10_300), None);
        assert_eq!(
            fb.update(&fig(85, 800), 225, 10_900),
            Some((StreamPressureLevel::Elevated, StreamPressureLevel::Critical))
        );
        assert_eq!(fb.level(), StreamPressureLevel::Critical);

        // 5) Cooldown check: even if usage drops to 70% / 0 shared immediately, relaxation is blocked
        //    until BOTH >= 90 frames AND >= 3000 ms have elapsed since frame 225 / 10_900 ms.
        assert_eq!(fb.update(&fig(70, 0), 280, 12_000), None); // too early (frames & ms)
        assert_eq!(fb.update(&fig(70, 0), 320, 13_000), None); // frames ok, ms < 3000
        assert_eq!(fb.update(&fig(70, 0), 300, 14_500), None); // ms ok, frames < 90
        // Once both cooldowns pass -> Critical relaxes one step to Elevated.
        assert_eq!(
            fb.update(&fig(70, 0), 315, 14_500),
            Some((StreamPressureLevel::Critical, StreamPressureLevel::Elevated))
        );
        assert_eq!(fb.level(), StreamPressureLevel::Elevated);

        // 6) Second cooldown passes -> Elevated relaxes to Normal.
        assert_eq!(fb.update(&fig(70, 0), 400, 18_000), None); // 85 frames < 90
        assert_eq!(
            fb.update(&fig(70, 0), 405, 18_000),
            Some((StreamPressureLevel::Elevated, StreamPressureLevel::Normal))
        );
        assert_eq!(fb.level(), StreamPressureLevel::Normal);
    }
}
