//! Our own compiled shaders in place of the translator's output, chosen by
//! the title program's hash (the binding contract: `shaders/replace/README.md`).
//!
//! The folder ([`folder`]) is `LARP_SHADER_REPLACE=<folder>` when that is
//! set, else the first that exists of `shader-replace` in the executable's
//! folder (a distribution's layout) and `..\..\shader-replace` from it (the
//! build tree: the executable is `target\<target>\<profile>\larp.exe`,
//! and the build compiles the replacements into `target\shader-replace`).
//! `larp run` and `translate` stop at their start, with the folders
//! they looked for, when none is found or it cannot be read ([`open`]):
//! the programs the layer runs are those with their replacements.
//!
//! The folder holds `<hash>.<stage>.dxil`: the 16 hex digits the layer
//! prints for a program, and `vertex`, `pixel`, `compute` or `mesh`. Only
//! the code is replaced: the translation still runs (or comes from the
//! shader cache, which therefore never holds a replacement) and its
//! [`HostShader`] is kept, its `dxil` swapped for the file's bytes. So a
//! replacement binds a subset of what the translation binds; that is
//! checked against the container's `PSV0` at the program's first use.
//!
//! The folder is read once per process, at [`open`]; every file is checked
//! then and a file that is not a usable container is refused with one
//! line. A refused file, or a replacement whose bindings the host does not
//! declare, leaves the translation in place.
//!
//! Beside a container, `<hash>.<stage>.views` declares the structure views
//! the replacement traces with ray queries ([`View`]): what the translation
//! of a program in `sites::TABLE` declares when its walk is substituted, for
//! a program whose walk is not. [`apply`] adds them to the translation's
//! interface. A view declared with `positions` also has its top level's
//! instance array and the pool of the triangles' positions (`crate::rt`) and
//! the counters (`u252`) bound, for the replacement's position reads. A
//! `heap` line says the replacement also traces structures it picks from the
//! view heap by index, which the layer shows in their slots (`crate::rt`
//! "heap slots").
//!
//! A program that does not translate has no interface to take. Its
//! replacement comes with `<hash>.<stage>.interface` ([`Interface`]): the
//! interface is made from the console's layout and that file
//! ([`without_translation`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use larp_shader::emit::sites::{RTAS_VIEWS, SLOT_RT_COUNTS, SLOT_RTAS, USER_RTAS, is_rtas_slot};
use larp_shader::emit::{
    HostShader, ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, StaticSampler, USER_DATA_SPACE,
    USER_GROUP_BASE, USER_HEAP_VIEW_SLOT, USER_VIEW_HEAP_LIMIT, USER_VIEW_TITLE_LIMIT, UserData,
};
use larp_shader::{Container, DxilProgram, FourCC, HwStage, NativeProgram, ResourceType, RootType, ShaderKind};

/// The stages a replacement can be for, as the layer names them.
const STAGES: [(&str, ShaderKind); 4] = [
    ("vertex", ShaderKind::Vertex),
    ("pixel", ShaderKind::Pixel),
    ("compute", ShaderKind::Compute),
    ("mesh", ShaderKind::Mesh),
];

/// The layer's name of a translated program's stage.
pub fn stage_name(stage: HwStage) -> Option<&'static str> {
    match stage {
        HwStage::Vs => Some("vertex"),
        HwStage::Ps => Some("pixel"),
        HwStage::Cs => Some("compute"),
        HwStage::Ms => Some("mesh"),
        _ => None,
    }
}

/// A resource bound by register, as `PSV0` lists it.
#[derive(Debug, Clone, Copy)]
struct Binding {
    /// PSV resource type: 1 sampler, 2 CBV, 3 to 5 SRV (typed, raw,
    /// structured), 6 to 9 UAV (the same, and structured with a counter).
    kind: u32,
    space: u32,
    lower: u32,
    upper: u32,
    /// Whether the resource is a `RaytracingAccelerationStructure` (DXIL
    /// resource kind 16, in the records of `PSV0` version 1 and later; a raw
    /// SRV by its type).
    structure: bool,
}

/// DXIL's resource kind of a `RaytracingAccelerationStructure`.
const KIND_STRUCTURE: u32 = 16;

/// A structure view a replacement declares: the host top level bound at
/// `t<SLOT_RTAS + k> space1` is the one the title's view names that begins
/// at dword `dword` of the descriptor table at root parameter `slot`, as the
/// translation of a substituted walk declares it (`emit::sites`: root SRV
/// `SLOT_RTAS + k` and a user-data dword of kind `USER_RTAS + k` naming the
/// table and dword, which the shader does not read).
///
/// With `positions` (the word after the dword): also the root UAVs
/// `u<SLOT_INSTANCES + k> space1`, the instance array of that top level,
/// `u<SLOT_POOL> space1`, the pool of the bottom levels' copies of their
/// triangles' positions, and `u<SLOT_RT_COUNTS> space1`, the counters the
/// replacement adds to (`crate::rt::POSITION_COUNTS_AT`), all read only but
/// the counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct View {
    k: u8,
    slot: u8,
    dword: u32,
    positions: bool,
}

impl std::fmt::Display for Binding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (class, what) = match self.kind {
            4 if self.structure => ('t', "ray-tracing structure"),
            1 => ('s', "sampler"),
            2 => ('b', "constant buffer"),
            3 => ('t', "typed SRV"),
            4 => ('t', "raw SRV"),
            5 => ('t', "structured SRV"),
            6 => ('u', "typed UAV"),
            7 => ('u', "raw UAV"),
            8 => ('u', "structured UAV"),
            9 => ('u', "structured UAV with a counter"),
            _ => ('?', "resource of unknown type"),
        };
        write!(f, "{what} {class}{}", self.lower)?;
        if self.upper != self.lower {
            write!(f, "..{}", self.upper)?;
        }
        write!(f, " space{}", self.space)
    }
}

/// A usable file of the folder.
struct File {
    path: PathBuf,
    /// The container, its digest set if the file's did not match.
    bytes: Vec<u8>,
    /// Whether the file's digest was wrong (zero: compiled without
    /// validation) and was set.
    digest_set: bool,
    bindings: Vec<Binding>,
    /// The structure views its `.views` file declares (none without one).
    views: Vec<View>,
    /// Its `.views` file has a `heap` line: it picks structures from the view heap.
    heap: bool,
    /// Its `.interface` file, for a program that does not translate.
    interface: Option<Interface>,
}

/// The usable files of the folder, or why the folder was not read.
static FOLDER: OnceLock<Result<HashMap<(String, &'static str), File>, String>> = OnceLock::new();

/// Programs replaced; files refused (when the folder was read, or at a
/// program's first use); files whose program does not translate.
static REPLACED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static UNTRANSLATED: AtomicU64 = AtomicU64::new(0);
/// Programs replaced without a translation (an interface from the layout and the file).
static WITHOUT: AtomicU64 = AtomicU64::new(0);

/// The programs whose replacement in use picks structures from the view heap, by hash.
static HEAP: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// What `<hash>.<stage>.interface` declares, one per line (`#` begins a comment):
/// - `user <index> group-base`: user-data dword `index` is the number of the first thread
///   group in x (`USER_GROUP_BASE`), which a dispatch in parts sets;
/// - `strides`: the root SRV `t<SLOT_STRIDES> space1`, the stride table of the view heap's
///   buffer views, which also has those views made ready for the dispatch;
/// - `sampler <n> <w0> <w1> <w2> <w3> [compare]`: the immediate sampler `s<n> space0`, the
///   console's four sampler words in hex (a comparison sampler with `compare`), `n` from 0
///   without gaps.
///
/// The rest of the interface is the console layout's (see [`without_translation`]).
#[derive(Debug, Clone, Default)]
struct Interface {
    group_base: Option<u32>,
    heap_view_slot: Option<u32>,
    view_heap_limit: Option<u32>,
    view_title_limit: Option<u32>,
    keep_slot_views: bool,
    tables: bool,
    shifts: bool,
    strides: bool,
    samplers: Vec<([u32; 4], bool)>,
}

/// The usable file for program `hash` of `stage`.
fn file(hash: &str, stage: &str) -> Option<&'static File> {
    let stage = STAGES.iter().find(|s| s.0 == stage)?.0;
    files().get(&(hash.to_owned(), stage))
}

/// Reads the folder, once. Called at the start of `larp run` and
/// `translate`, before any program is translated; each stops on the error,
/// which names the folders looked for.
pub fn open() -> Result<(), String> {
    FOLDER.get_or_init(|| folder().and_then(|dir| read(&dir))).as_ref().map(|_| ()).map_err(Clone::clone)
}

/// The usable files, read by [`open`] at the start.
fn files() -> &'static HashMap<(String, &'static str), File> {
    FOLDER.get().and_then(|f| f.as_ref().ok()).expect("shader_replace::open succeeded at the start")
}

/// The replacements' folder: `LARP_SHADER_REPLACE` when set, else the
/// first that exists of `<executable's folder>\shader-replace` and
/// `<executable's folder>\..\..\shader-replace`.
fn folder() -> Result<PathBuf, String> {
    if let Some(dir) = std::env::var_os("LARP_SHADER_REPLACE") {
        return Ok(PathBuf::from(dir));
    }
    let exe = std::env::current_exe()
        .map_err(|e| format!("no replacement shaders: the executable's folder is not known ({e})"))?;
    let at = exe.parent().unwrap_or(Path::new("."));
    let looked: Vec<PathBuf> =
        [Some(at), at.parent().and_then(Path::parent)].into_iter().flatten().map(|d| d.join("shader-replace")).collect();
    looked.iter().find(|d| d.is_dir()).cloned().ok_or_else(|| {
        let looked: Vec<String> = looked.iter().map(|d| d.display().to_string()).collect();
        format!(
            "no replacement shaders: none of these folders exists: {} (LARP_SHADER_REPLACE=<folder> names another)",
            looked.join(", ")
        )
    })
}

/// Parses Vertical Slice #3 master switch (`LARP_RE_SLICE3`) and granular switch
/// (`LARP_SHADER_REPLACE_CLEAN`). Both default to enabled (`1`).
pub(crate) fn parse_clean_replace_switch(master: Option<&str>, specific: Option<&str>) -> bool {
    let enabled = |v: Option<&str>| {
        !matches!(
            v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
            Some("0" | "false" | "off" | "no")
        )
    };
    enabled(master) && enabled(specific)
}

/// Whether the isolated FP32-clean replacement folder (`shader-replace-clean\`) is enabled
/// (`LARP_RE_SLICE3` + `LARP_SHADER_REPLACE_CLEAN`, default on — compatible with `-Profile ultra`).
pub(crate) fn clean_replace_enabled() -> bool {
    parse_clean_replace_switch(
        std::env::var("LARP_RE_SLICE3").ok().as_deref(),
        std::env::var("LARP_SHADER_REPLACE_CLEAN").ok().as_deref(),
    )
}

fn read(dir: &Path) -> Result<HashMap<(String, &'static str), File>, String> {
    let clean_dir = clean_replace_enabled().then(|| clean_folder(dir)).flatten();
    let fast = std::env::var("LARP_SHADER_QUALITY")
        .is_ok_and(|v| v.trim().eq_ignore_ascii_case("fast"));
    let fast_dir = fast.then(|| fast_folder(dir)).flatten();
    let (files, refused, clean_overrides, fast_overrides, clean_dir_used, fast_dir_used) =
        read_with_layers(dir, clean_dir.as_deref(), fast_dir.as_deref())?;
    REFUSED.fetch_add(refused, Relaxed);
    tracing::info!(
        folder = %dir.display(),
        clean_folder = ?clean_dir_used.as_ref().map(|p| p.display().to_string()),
        clean_overrides,
        fast_folder = ?fast_dir_used.as_ref().map(|p| p.display().to_string()),
        fast_overrides,
        usable = files.len(),
        with_structure_views = files.values().filter(|f| !f.views.is_empty()).count(),
        with_interface = files.values().filter(|f| f.interface.is_some()).count(),
        refused,
        "shader replacements: folder read"
    );
    Ok(files)
}

type LayeredRead = (
    HashMap<(String, &'static str), File>,
    u64,
    usize,
    usize,
    Option<PathBuf>,
    Option<PathBuf>,
);

/// Reads `base_dir`, then optionally overlays `clean_dir` (FP32-clean verified replacements,
/// active even in `-Profile ultra`), then optionally overlays `fast_dir` (`LARP_SHADER_QUALITY=fast`).
fn read_with_layers(
    base_dir: &Path,
    clean_dir: Option<&Path>,
    fast_dir: Option<&Path>,
) -> Result<LayeredRead, String> {
    let mut files = HashMap::new();
    let mut refused = read_dir_into(base_dir, &mut files)?;
    let mut clean_overrides = 0usize;
    let mut clean_dir_used: Option<PathBuf> = None;
    if let Some(cdir) = clean_dir {
        let mut clean_files = HashMap::new();
        match read_dir_into(cdir, &mut clean_files) {
            Ok(clean_refused) => {
                refused += clean_refused;
                clean_overrides = clean_files.len();
                for (k, v) in clean_files {
                    files.insert(k, v);
                }
                clean_dir_used = Some(cdir.to_path_buf());
            }
            Err(why) => {
                tracing::warn!(folder = %cdir.display(), "shader replacements clean folder skipped: {why}");
            }
        }
    }
    let mut fast_overrides = 0usize;
    let mut fast_dir_used: Option<PathBuf> = None;
    if let Some(fdir) = fast_dir {
        let mut fast_files = HashMap::new();
        match read_dir_into(fdir, &mut fast_files) {
            Ok(fast_refused) => {
                refused += fast_refused;
                fast_overrides = fast_files.len();
                for (k, v) in fast_files {
                    files.insert(k, v);
                }
                fast_dir_used = Some(fdir.to_path_buf());
            }
            Err(why) => {
                tracing::warn!(folder = %fdir.display(), "shader replacements fast folder skipped: {why}");
            }
        }
    }
    Ok((files, refused, clean_overrides, fast_overrides, clean_dir_used, fast_dir_used))
}

/// Companion FP32-clean replacement folder (`LARP_SHADER_REPLACE_CLEAN_DIR`, sibling
/// `<dir>/../shader-replace-clean`, or `<exe_dir>\shader-replace-clean` /
/// `<exe_dir>\..\..\shader-replace-clean`).
fn clean_folder(base_dir: &Path) -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("LARP_SHADER_REPLACE_CLEAN_DIR").filter(|d| !d.is_empty()) {
        let p = PathBuf::from(dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    if let Some(sibling) = base_dir.parent().map(|p| p.join("shader-replace-clean"))
        && sibling.is_dir()
    {
        return Some(sibling);
    }
    let exe = std::env::current_exe().ok()?;
    let at = exe.parent()?;
    [Some(at), at.parent().and_then(Path::parent)]
        .into_iter()
        .flatten()
        .map(|d| d.join("shader-replace-clean"))
        .find(|d| d.is_dir())
}

/// Companion fast replacement folder (`LARP_SHADER_REPLACE_FAST`, sibling
/// `<dir>/../shader-replace-fast`, or `<exe_dir>\shader-replace-fast` /
/// `<exe_dir>\..\..\shader-replace-fast`).
fn fast_folder(base_dir: &Path) -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("LARP_SHADER_REPLACE_FAST").filter(|d| !d.is_empty()) {
        let p = PathBuf::from(dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    if let Some(sibling) = base_dir.parent().map(|p| p.join("shader-replace-fast"))
        && sibling.is_dir()
    {
        return Some(sibling);
    }
    let exe = std::env::current_exe().ok()?;
    let at = exe.parent()?;
    [Some(at), at.parent().and_then(Path::parent)]
        .into_iter()
        .flatten()
        .map(|d| d.join("shader-replace-fast"))
        .find(|d| d.is_dir())
}

fn read_dir_into(dir: &Path, files: &mut HashMap<(String, &'static str), File>) -> Result<u64, String> {
    let mut refused = 0u64;
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("the replacement shaders' folder {} cannot be read: {e}", dir.display()))?;
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
    paths.sort();
    let (declarations, paths): (Vec<PathBuf>, Vec<PathBuf>) =
        paths.into_iter().partition(|p| p.extension().is_some_and(|e| e == "views"));
    let (interfaces, paths): (Vec<PathBuf>, Vec<PathBuf>) =
        paths.into_iter().partition(|p| p.extension().is_some_and(|e| e == "interface"));
    for path in paths {
        match load(&path) {
            Ok((key, file)) => {
                files.insert(key, file);
            }
            Err(why) => {
                refused += 1;
                tracing::warn!(file = %path.display(), "shader replacement refused: {why}; the translation is used");
            }
        }
    }
    for path in declarations {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let declared = key(name, ".views").ok_or_else(|| {
            "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.views".to_owned()
        });
        let declared = declared.and_then(|(hash, stage, _)| {
            let key = (hash, stage);
            if !files.contains_key(&key) {
                return Err(format!(
                    "a declaration of structure views with no usable {}.{}.dxil beside it",
                    key.0, key.1
                ));
            }
            let views = views(&path);
            match views {
                Ok((views, heap)) => {
                    let file = files.get_mut(&key).expect("checked above");
                    file.views = views;
                    file.heap = heap;
                    Ok(())
                }
                Err(why) => {
                    // The container was written to trace these views: without them it is not used.
                    let name = files.remove(&key).map(|f| f.path.display().to_string()).unwrap_or_default();
                    Err(format!("{why}; the replacement {name} beside it is not used"))
                }
            }
        });
        if let Err(why) = declared {
            refused += 1;
            tracing::warn!(file = %path.display(), "shader replacement refused: {why}; the translation is used");
        }
    }
    for path in interfaces {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let declared = key(name, ".interface")
            .ok_or_else(|| "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.interface".to_owned())
            .and_then(|(hash, stage, _)| {
                let key = (hash, stage);
                if !files.contains_key(&key) {
                    return Err(format!("an interface with no usable {}.{}.dxil beside it", key.0, key.1));
                }
                let interface = read_interface(&path)?;
                files.get_mut(&key).expect("checked above").interface = Some(interface);
                Ok(())
            });
        if let Err(why) = declared {
            refused += 1;
            tracing::warn!(file = %path.display(), "shader replacement interface refused: {why}");
        }
    }
    Ok(refused)
}

/// The (hash, stage name, stage) a file of the folder is for, by its name:
/// `<16 lower-case hex digits>.<stage><suffix>`.
fn key(name: &str, suffix: &str) -> Option<(String, &'static str, ShaderKind)> {
    name.strip_suffix(suffix)
        .and_then(|stem| stem.split_once('.'))
        .filter(|(hash, _)| hash.len() == 16 && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
        .and_then(|(hash, stage)| STAGES.iter().find(|s| s.0 == stage).map(|s| (hash.to_owned(), s.0, s.1)))
}

/// The structure views a `.views` file declares: one per line, `<k> <root
/// parameter> <dword>` (decimal; `#` begins a comment), `k` below
/// `RTAS_VIEWS` and each at most once, the dword a multiple of 8 (a view
/// descriptor is 32 bytes), optionally followed by the word `positions`
/// ([`View`]); and a line `heap` for a replacement that also picks
/// structures from the view heap. Whether it has that line.
fn views(path: &Path) -> Result<(Vec<View>, bool), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("unreadable: {e}"))?;
    let mut views: Vec<View> = Vec::new();
    let mut heap = false;
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        if line == "heap" {
            heap = true;
            continue;
        }
        let bad =
            |what: &str| format!("line {}: {what} (a line is `<k> <root parameter> <dword>` [positions])", n + 1);
        let mut words: Vec<&str> = line.split_whitespace().collect();
        let positions = words.len() == 4 && words[3] == "positions";
        if positions {
            words.pop();
        }
        let words: Vec<u32> = words
            .into_iter()
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|_| bad("not three decimal numbers"))?;
        let &[k, slot, dword] = words.as_slice() else {
            return Err(bad("not three numbers"));
        };
        if k >= u32::from(RTAS_VIEWS) {
            return Err(bad(&format!("structure view {k}: there are {RTAS_VIEWS} (t{SLOT_RTAS}..)")));
        }
        let slot = u8::try_from(slot).map_err(|_| bad(&format!("root parameter {slot}")))?;
        if dword % 8 != 0 {
            return Err(bad(&format!("dword {dword} is not the start of a descriptor (a multiple of 8)")));
        }
        if views.iter().any(|v| u32::from(v.k) == k) {
            return Err(bad(&format!("structure view {k} declared twice")));
        }
        views.push(View { k: k as u8, slot, dword, positions });
    }
    if views.is_empty() {
        return Err("it declares no structure view".to_owned());
    }
    Ok((views, heap))
}

/// What an `.interface` file declares ([`Interface`]).
fn read_interface(path: &Path) -> Result<Interface, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("unreadable: {e}"))?;
    let mut f = Interface::default();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        let bad = |what: &str| format!("line {}: {what}", n + 1);
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["user", index, kind @ ("group-base" | "heap-view-slot" | "view-heap-limit" | "view-title-limit")] => {
                let index = index.parse().map_err(|_| bad("not a decimal user-data dword"))?;
                let slot = match *kind {
                    "group-base" => &mut f.group_base,
                    "heap-view-slot" => &mut f.heap_view_slot,
                    "view-heap-limit" => &mut f.view_heap_limit,
                    "view-title-limit" => &mut f.view_title_limit,
                    _ => unreachable!(),
                };
                if slot.replace(index).is_some() {
                    return Err(bad(&format!("{kind} declared twice")));
                }
            }
            ["slot-views", "keep"] | ["keep-slot-views"] => f.keep_slot_views = true,
            ["tables"] => f.tables = true,
            ["shifts"] => f.shifts = true,
            ["strides"] => f.strides = true,
            ["sampler", at, w @ ..] if (4..=5).contains(&w.len()) => {
                let at: usize = at.parse().map_err(|_| bad("not a decimal sampler number"))?;
                if at != f.samplers.len() {
                    return Err(bad(&format!("sampler {at} where s{} comes next", f.samplers.len())));
                }
                let compare = match w.get(4) {
                    None => false,
                    Some(&"compare") => true,
                    Some(_) => return Err(bad("the word after the sampler's four is not `compare`")),
                };
                let mut words = [0u32; 4];
                for (k, word) in w[..4].iter().enumerate() {
                    words[k] = u32::from_str_radix(word.trim_start_matches("0x"), 16)
                        .map_err(|_| bad("a sampler word that is not hex"))?;
                }
                f.samplers.push((words, compare));
            }
            _ => {
                return Err(bad(
                    "not `user <index> group-base|heap-view-slot|view-heap-limit|view-title-limit`, \
                     `slot-views keep`, `tables`, `shifts`, `strides` or `sampler <n> <four hex words> [compare]`",
                ));
            }
        }
    }
    Ok(f)
}

/// A file of the folder: its key (hash, stage) and contents, or why it is
/// refused.
fn load(path: &Path) -> Result<((String, &'static str), File), String> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let Some((hash, stage, kind)) = key(name, ".dxil") else {
        return Err(
            "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.dxil (or .views, a declaration)".to_owned()
        );
    };
    let mut bytes = std::fs::read(path).map_err(|e| format!("unreadable: {e}"))?;
    let c = Container::parse(&bytes).map_err(|e| format!("its container does not parse ({e})"))?;
    if c.size != bytes.len() {
        return Err(format!("{} bytes, its container {}", bytes.len(), c.size));
    }
    let part = c.part(FourCC::DXIL).ok_or("a container without a DXIL part")?;
    let program = DxilProgram::parse(part.data).map_err(|e| format!("its DXIL part does not parse: {e}"))?;
    if program.kind != kind {
        return Err(format!("a {:?} program, named {stage}", program.kind));
    }
    if c.part(FourCC::RTS0).is_some() {
        return Err("it has a root signature of its own (RTS0); the host's is made from the translation".to_owned());
    }
    let bindings = bindings(&c)?;
    let digest = larp_shader::emit::container_digest(&bytes);
    let digest_set = bytes[4..20] != digest;
    if digest_set {
        bytes[4..20].copy_from_slice(&digest);
    }
    let file = File {
        path: path.to_owned(),
        bytes,
        digest_set,
        bindings,
        views: Vec::new(),
        heap: false,
        interface: None,
    };
    Ok(((hash, stage), file))
}

/// The resources a container binds by register (`PSV0`: the runtime
/// info's size and the info, the resource count, the record size, the
/// records, each starting type, space, lower and upper register, from
/// version 1 (24-byte records) then the resource kind and flags).
fn bindings(c: &Container) -> Result<Vec<Binding>, String> {
    let psv = c.part(FourCC::PSV0).ok_or("no PSV0 part: its bindings cannot be checked")?.data;
    let word = |at: usize| {
        psv.get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
            .ok_or_else(|| "a PSV0 part cut short".to_owned())
    };
    let info = word(0)? as usize;
    let count = word(4 + info)? as usize;
    if count == 0 {
        return Ok(Vec::new());
    }
    let stride = word(8 + info)? as usize;
    if stride < 16 {
        return Err(format!("PSV0 resource records of {stride} bytes"));
    }
    (0..count)
        .map(|i| {
            let at = 12 + info + i * stride;
            Ok(Binding {
                kind: word(at)?,
                space: word(at + 4)?,
                lower: word(at + 8)?,
                upper: word(at + 12)?,
                structure: stride >= 24 && word(at + 16)? == KIND_STRUCTURE,
            })
        })
        .collect()
}

/// Whether the host's root signature declares register `register` of
/// binding `b`'s kind for a stage translated as `host`
/// (`pipeline::host::HostPipeline::new`): user data as root constants at
/// `b0 space0`, root views at `b/t/u<root parameter> space1` (SRVs and UAVs
/// are raw views or, the layer's own, root descriptors), immediate samplers
/// at `s<n> space0`. A structure binds only at a host structure's slot
/// (`t<SLOT_RTAS + k>`), and nothing else does.
fn declared(host: &HostShader, b: &Binding, register: u32) -> bool {
    let root = |slots: &[u8]| b.space == ROOT_CBV_SPACE && u8::try_from(register).is_ok_and(|r| slots.contains(&r));
    match b.kind {
        2 => {
            (b.space == USER_DATA_SPACE && register == 0 && host.user_data_dwords() > 0) || root(&host.root_cbvs)
        }
        4 => root(&host.root_srvs) && u8::try_from(register).is_ok_and(is_rtas_slot) == b.structure,
        7 => root(&host.root_uavs),
        1 => b.space == SAMPLER_SPACE && (register as usize) < host.static_samplers.len(),
        _ => false,
    }
}

/// What the host declares for a stage translated as `host`, for the log.
fn interface(host: &HostShader) -> String {
    let slots = |s: &[u8]| s.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
    let user = host
        .user_data
        .iter()
        .map(|u| format!("{}:{}/{:?}/{}", u.index, u.slot, u.root, u.dword))
        .collect::<Vec<_>>()
        .join(" ");
    let (structures, raw): (Vec<u8>, Vec<u8>) = host.root_srvs.iter().partition(|&&s| is_rtas_slot(s));
    format!(
        "user data b0 space0 {} dwords [dword:root parameter/type/dword {user}]; root CBVs b space1 [{}]; raw SRVs t \
         space1 [{}]; structures t space1 [{}]; raw UAVs u space1 [{}]; immediate samplers s0..s{} space0",
        host.user_data_dwords(),
        slots(&host.root_cbvs),
        slots(&raw),
        slots(&structures),
        slots(&host.root_uavs),
        host.static_samplers.len() as i64 - 1,
    )
}

/// The declared structure views, for the log: `t<slot>=<root parameter>/<dword>`, and
/// `+positions` for one declared with them.
fn views_text(views: &[View]) -> String {
    if views.is_empty() {
        return "none declared".to_owned();
    }
    let positions = |v: &View| {
        if v.positions {
            format!("+positions(u{},u{})", crate::rt::SLOT_INSTANCES + v.k, crate::rt::SLOT_POOL)
        } else {
            String::new()
        }
    };
    views
        .iter()
        .map(|v| format!("t{}={}/{}{}", SLOT_RTAS + v.k, v.slot, v.dword, positions(v)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Whether a container binds the positions' pool (`u<SLOT_POOL> space1`).
fn reads_positions(file: &File) -> bool {
    file.bindings.iter().any(|b| {
        b.kind == 7 && b.space == ROOT_CBV_SPACE && (b.lower..=b.upper).contains(&u32::from(crate::rt::SLOT_POOL))
    })
}

/// vkd3d-proton's hash of a shader (`vkd3d_shader_hash`, FNV-1 over the
/// bytes): the name of its dumps (`VKD3D_SHADER_DUMP_PATH`).
fn fnv1(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| h.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(b))
}

/// `host` with the structure views `views` declared as the translation of a
/// substituted walk declares them (`emit::sites`): root SRV `SLOT_RTAS + k`,
/// and a user-data dword of kind `USER_RTAS + k` naming the view's table and
/// dword, at the first dword after the translation's last (so the root
/// constants, `user_data_dwords`, cover it). A view the translation already
/// declares must be declared at the same place; why not otherwise.
fn with_views(host: &HostShader, views: &[View]) -> Result<HostShader, String> {
    let mut with = host.clone();
    for v in views {
        let root = RootType::Other(USER_RTAS + u32::from(v.k));
        if let Some(u) = host.user_data.iter().find(|u| u.root == root) {
            if (u.slot, u.dword) != (v.slot, v.dword) {
                return Err(format!(
                    "it declares structure view {} at root parameter {} dword {}, the translation at root parameter {} \
                     dword {}",
                    v.k, v.slot, v.dword, u.slot, u.dword
                ));
            }
        } else {
            let index = with.user_data.iter().map(|u| u.index + 1).max().unwrap_or(0);
            with.user_data.push(UserData { index, slot: v.slot, root, dword: v.dword });
        }
        let slot = SLOT_RTAS + v.k;
        if !with.root_srvs.contains(&slot) {
            with.root_srvs.push(slot);
        }
        if v.positions {
            for slot in [crate::rt::SLOT_INSTANCES + v.k, crate::rt::SLOT_POOL, SLOT_RT_COUNTS] {
                if !with.root_uavs.contains(&slot) {
                    with.root_uavs.push(slot);
                }
            }
        }
    }
    Ok(with)
}

fn with_interface(with: &mut HostShader, interface: Option<&Interface>) -> Result<(), String> {
    let Some(f) = interface else {
        return Ok(());
    };
    for (index, kind, what) in [
        (f.group_base, USER_GROUP_BASE, "group base"),
        (f.heap_view_slot, USER_HEAP_VIEW_SLOT, "heap view slot"),
        (f.view_heap_limit, USER_VIEW_HEAP_LIMIT, "view heap limit"),
        (f.view_title_limit, USER_VIEW_TITLE_LIMIT, "view title limit"),
    ] {
        let Some(index) = index else {
            continue;
        };
        let root = RootType::Other(kind);
        if with.user_data.iter().any(|u| u.index == index && u.root == root) {
            continue;
        }
        if with.user_data.iter().any(|u| u.index == index) {
            return Err(format!("user-data dword {index} collides with the translation for `{what}`"));
        }
        with.user_data.push(UserData { index, slot: 0, root, dword: 0 });
    }
    if f.tables && !with.root_srvs.contains(&SLOT_TABLES) {
        with.root_srvs.push(SLOT_TABLES);
    }
    if f.shifts && !with.root_srvs.contains(&SLOT_SHIFTS) {
        with.root_srvs.push(SLOT_SHIFTS);
    }
    if f.strides && !with.root_srvs.contains(&SLOT_STRIDES) {
        with.root_srvs.push(SLOT_STRIDES);
    }
    with.user_data.sort_by_key(|u| u.index);
    Ok(())
}

/// Puts the replacement for program `hash` of `stage`, if the folder has a
/// usable one, in place of `host`'s code, with the structure views it
/// declares added to the interface. The file's path when it did.
pub fn apply(hash: &str, stage: &str, host: &mut HostShader) -> Option<&'static Path> {
    let file = file(hash, stage)?;
    let with = with_views(host, &file.views).and_then(|mut with| {
        with_interface(&mut with, file.interface.as_ref())?;
        Ok(with)
    });
    let with = match with {
        Ok(with) => with,
        Err(why) => {
            REFUSED.fetch_add(1, Relaxed);
            tracing::warn!(
                hash,
                stage,
                file = %file.path.display(),
                "shader replacement refused: {why}; the translation is used"
            );
            return None;
        }
    };
    let undeclared = file.bindings.iter().find_map(|b| {
        let unbounded = b.upper < b.lower || b.upper - b.lower >= 256;
        (unbounded || (b.lower..=b.upper).any(|r| !declared(&with, b, r))).then_some(b)
    });
    if let Some(b) = undeclared {
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(
            hash,
            stage,
            file = %file.path.display(),
            "shader replacement refused: it binds {b}, which the host does not declare for this program (it \
             declares: {}); the translation is used",
            interface(&with)
        );
        return None;
    }
    *host = with;
    host.dxil = file.bytes.clone();
    // The replacement's own code says how it reads its views: no place is
    // shown an unsigned twin for it (`crate::halves`).
    host.half_views.clear();
    host.half_accesses = 0;
    // Legacy replacements expect table buffer descriptors as heap slots (`EVERY_ENTRY`);
    // modern dynamic replacements declaring `slot-views keep` (or not reading `t252`)
    // preserve the translation's static `slot_views` untouched.
    let binds_tables = file.bindings.iter().any(|b| {
        b.kind == 4
            && b.space == ROOT_CBV_SPACE
            && (b.lower..=b.upper).contains(&u32::from(SLOT_TABLES))
    });
    let keep_slot_views = file.interface.as_ref().is_some_and(|f| f.keep_slot_views);
    if !keep_slot_views && binds_tables {
        host.slot_views = host
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| (u.slot, larp_shader::emit::EVERY_ENTRY))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
    }
    // (nor are the translation's meetings its)
    host.lds_meetings = [0; 2];
    REPLACED.fetch_add(1, Relaxed);
    if file.heap {
        let mut heap = HEAP.lock().unwrap_or_else(|e| e.into_inner());
        if !heap.iter().any(|h| h == hash) {
            heap.push(hash.to_owned());
        }
    }
    tracing::info!(
        hash,
        stage,
        file = %file.path.display(),
        size = file.bytes.len(),
        blake3 = %&blake3::hash(&file.bytes).to_hex()[..16],
        vkd3d_hash = format_args!("{:016x}", fnv1(&file.bytes)),
        digest = if file.digest_set { "set (the file's did not match)" } else { "kept" },
        structure_views = %views_text(&file.views),
        heap_structures = file.heap,
        positions = if reads_positions(file) { "read" } else { "not read" },
        interface = %interface(host),
        "shader replaced"
    );
    Some(&file.path)
}

/// Program `hash` of `stage` does not translate: said if the folder has a
/// replacement for it, which then is not used.
pub fn untranslated(hash: &str, stage: &str) {
    let Some(file) = file(hash, stage) else {
        return;
    };
    if file.interface.is_some() {
        // Its interface from the layout was refused: said there.
        return;
    }
    UNTRANSLATED.fetch_add(1, Relaxed);
    tracing::warn!(
        hash,
        stage,
        file = %file.path.display(),
        "shader replacement not used: the program does not translate, and its binding interface comes from the \
         translation"
    );
}

/// For program `hash` of `stage`, which does not translate, the interface
/// its replacement's `.interface` file asks for, if the folder has both: what
/// [`apply`] then puts the replacement in. Made from the console layout
/// `native`, as the translation binds the same parameters:
/// - user data for each `Constants` and `Table` parameter: dword `d` of the
///   parameter at index `user_data + d` (a parameter's ranges share it);
/// - the table lists `t<SLOT_TABLES>` when a table holds views;
/// - root descriptors (`Descriptor` parameters) as root views `b`, `t` or
///   `u<root parameter> space1` by the kind the used-resource list gives (a
///   root UAV gets no bias dword: the replacement reads it from its start);
/// - what the file adds ([`Interface`]).
///
/// A program with a spilled user-data table is refused (its parameters'
/// dwords are not where the layout says), as is a layout parameter of another
/// kind.
pub fn without_translation(hash: &str, stage: &str, native: &NativeProgram) -> Option<HostShader> {
    let file = file(hash, stage)?;
    let f = file.interface.as_ref()?;
    let refuse = |why: String| {
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(hash, stage, file = %file.path.display(), "shader replacement refused: {why}");
        None
    };
    if larp_shader::spill::is_spilled(native) {
        return refuse("the program does not translate and has a spilled user-data table".to_owned());
    }
    let mut host = HostShader {
        stage: native.stage,
        dxil: Vec::new(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
    };
    for p in &native.layout {
        match p.root {
            RootType::Constants | RootType::Table => {
                for dword in 0..p.sgprs.max(1) {
                    let index = u32::from(p.user_data) + dword;
                    if !host.user_data.iter().any(|u| u.index == index) {
                        host.user_data.push(UserData { index, slot: p.slot, root: p.root, dword });
                    }
                }
            }
            RootType::Descriptor => {
                let kinds: Vec<ResourceType> =
                    native.used.iter().filter(|u| u.slot == p.slot && u.root == p.root).map(|u| u.kind).collect();
                let list = match kinds.first() {
                    Some(ResourceType::Cbv) => &mut host.root_cbvs,
                    Some(ResourceType::Srv) => &mut host.root_srvs,
                    Some(ResourceType::Uav) => &mut host.root_uavs,
                    _ => return refuse(format!("root descriptor parameter {} is read as {kinds:?}", p.slot)),
                };
                if !list.contains(&p.slot) {
                    list.push(p.slot);
                }
            }
            RootType::ImmediateSampler | RootType::ResourceHeap | RootType::SamplerHeap => {}
            RootType::Other(n) => return refuse(format!("a layout parameter of kind {n}")),
        }
    }
    let views_in_tables =
        native.used.iter().any(|u| u.root == RootType::Table && !matches!(u.kind, ResourceType::Sampler));
    if views_in_tables {
        host.root_srvs.push(SLOT_TABLES);
    }
    if f.strides {
        host.root_srvs.push(SLOT_STRIDES);
    }
    // The bytes each raw buffer view of the heap begins early by, as the
    // translation binds them for a program that reads views from tables or
    // the heap.
    if views_in_tables || f.strides {
        host.root_srvs.push(SLOT_SHIFTS);
    }
    if let Some(index) = f.group_base {
        if host.user_data.iter().any(|u| u.index == index) {
            return refuse(format!("user-data dword {index} is the layout's and the group base's"));
        }
        host.user_data.push(UserData { index, slot: 0, root: RootType::Other(USER_GROUP_BASE), dword: 0 });
    }
    for &(words, compare) in &f.samplers {
        let mut s = StaticSampler::from_words(words);
        if compare {
            s.filter |= 0x80;
        }
        host.samplers.push(words);
        host.static_samplers.push(s);
    }
    host.user_data.sort_by_key(|u| u.index);
    WITHOUT.fetch_add(1, Relaxed);
    tracing::debug!(
        hash,
        stage,
        file = %file.path.display(),
        interface = %interface(&host),
        "shader replacement: the program does not translate, the replacement's interface is made from the console \
         layout and its .interface file"
    );
    Some(host)
}

/// Whether the replacement in use for program `hash` picks structures from
/// the view heap (its `.views` file's `heap` line).
pub fn heap_structures(hash: &str) -> bool {
    HEAP.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|h| h == hash)
}

/// Programs replaced, files refused and files for programs that do not
/// translate (and have no interface of their own), since the start.
pub fn counts() -> [u64; 3] {
    [REPLACED.load(Relaxed), REFUSED.load(Relaxed), UNTRANSLATED.load(Relaxed)]
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let [replaced, refused, untranslated] = counts();
    let without_translation = WITHOUT.load(Relaxed);
    tracing::debug!(
        replaced,
        without_translation,
        refused,
        untranslated,
        "shader replacements since the start: programs replaced, of which without a translation (an interface \
         from the layout), files refused (when the folder was read or at the program's first use), files for \
         programs that do not translate"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interface_parses_dynamic_heap_bindings_and_preserves_slot_views() {
        let dir = std::env::temp_dir().join("larp_shader_replace_dyn_bind_test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("test.interface");
        std::fs::write(
            &path,
            "user 12 heap-view-slot\nuser 13 view-heap-limit\nuser 14 view-title-limit\nslot-views keep\ntables\nshifts\n",
        )
        .unwrap();
        let iface = read_interface(&path).unwrap();
        assert_eq!(iface.heap_view_slot, Some(12));
        assert_eq!(iface.view_heap_limit, Some(13));
        assert_eq!(iface.view_title_limit, Some(14));
        assert!(iface.keep_slot_views);
        assert!(iface.tables);
        assert!(iface.shifts);

        let mut host = HostShader {
            stage: HwStage::Ps,
            dxil: Vec::new(),
            user_data: vec![
                UserData { index: 8, slot: 0, root: RootType::Table, dword: 0 },
                UserData { index: 9, slot: 1, root: RootType::Table, dword: 0 },
            ],
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: vec![(1, 3)],
        };
        with_interface(&mut host, Some(&iface)).unwrap();
        assert_eq!(host.user_data_dwords(), 16);
        assert!(host.user_data.iter().any(|u| u.index == 12 && u.root == RootType::Other(USER_HEAP_VIEW_SLOT)));
        assert!(host.user_data.iter().any(|u| u.index == 13 && u.root == RootType::Other(USER_VIEW_HEAP_LIMIT)));
        assert!(host.user_data.iter().any(|u| u.index == 14 && u.root == RootType::Other(USER_VIEW_TITLE_LIMIT)));
        assert!(host.root_srvs.contains(&SLOT_TABLES));
        assert!(host.root_srvs.contains(&SLOT_SHIFTS));
        assert_eq!(host.slot_views, vec![(1, 3)]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn re_slice3_clean_replace_switch_and_layer_precedence() {
        assert!(parse_clean_replace_switch(None, None));
        assert!(parse_clean_replace_switch(Some("1"), None));
        assert!(!parse_clean_replace_switch(Some("0"), None));
        assert!(!parse_clean_replace_switch(Some("off"), Some("1")));
        assert!(!parse_clean_replace_switch(Some("1"), Some("0")));
        assert!(!parse_clean_replace_switch(None, Some("false")));

        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        let clean_src = repo.join("shaders").join("replace-clean");
        let expected_shaders: [(&str, &str); 13] = [
            // Lote 1 Pixel Shaders (Slice #5)
            ("456f02b52910aabc", "pixel"),
            ("b4cd8ffc694ed96e", "pixel"),
            ("3084ebdc38f9b9ec", "pixel"),
            ("a1f23b1756077215", "pixel"),
            // Lote 2 Compute Shaders (Slice #6)
            ("f22a76fcb967ee59", "compute"),
            ("6871d6e4b3ac9a10", "compute"),
            ("926c46bab3b86bd6", "compute"),
            ("a10179ab7eda0dc3", "compute"),
            // Lote 3 DXR Compute Shaders (Slice #7)
            ("3592426e3e9142d8", "compute"),
            ("b58eb3ca6ee46427", "compute"),
            ("6d7fe7745ab9c6d8", "compute"),
            // Top #1 + #4 G-Buffer Twins (decompiled 1:1 via dxil-spirv + spirv-cross)
            ("6539386abadf88c7", "pixel"),
            ("64ea0f3428db6a24", "pixel"),
        ];
        // Regression guard: foliage Pair B caused opaque grass cards / z-fighting flicker
        // (SampleGrad drops sampler MipLODBias + non-exact alpha-test vs depth prepass)
        // and must stay excluded from replace-clean.
        for excluded in ["d9fcb8a4425fc59b", "43fc2af1f70920f1"] {
            assert!(
                !clean_src.join(format!("{excluded}.pixel.hlsl")).exists(),
                "foliage Pair B shader {excluded} must remain excluded from shaders/replace-clean"
            );
        }
        // Discover every .hlsl (pixel/compute/vertex/mesh) in shaders/replace-clean so no shader bypasses audit.
        let mut discovered: Vec<(String, String)> = std::fs::read_dir(&clean_src)
            .expect("shaders/replace-clean must exist")
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                let stem = name.strip_suffix(".hlsl")?;
                let (hash, stage) = stem.split_once('.')?;
                Some((hash.to_owned(), stage.to_owned()))
            })
            .collect();
        discovered.sort();
        for (hash, stage) in expected_shaders {
            assert!(
                discovered.iter().any(|(h, s)| h == hash && s == stage),
                "expected clean shader {hash}.{stage}.hlsl missing from shaders/replace-clean"
            );
        }
        for (hash, stage) in &discovered {
            let hlsl_path = clean_src.join(format!("{hash}.{stage}.hlsl"));
            let src = std::fs::read_to_string(&hlsl_path)
                .unwrap_or_else(|e| panic!("missing {}: {e}", hlsl_path.display()));
            // Strip comment lines before checking forbidden tokens so doc comments can name them.
            let code: String = src
                .lines()
                .filter(|l| !l.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n");
            assert!(!code.contains("min16float"), "{hash}.{stage} must not use min16float");
            assert!(!code.contains("float16_t"), "{hash}.{stage} must not use float16_t");
            assert!(!code.contains("half "), "{hash}.{stage} must not use half");
            assert!(!code.contains("half2"), "{hash}.{stage} must not use half2");
            assert!(!code.contains("half3"), "{hash}.{stage} must not use half3");
            assert!(!code.contains("half4"), "{hash}.{stage} must not use half4");
            assert!(!code.contains("QuadReadLaneAt"), "{hash}.{stage} must not use QuadReadLaneAt");
            if stage == "pixel" {
                assert!(!code.contains("f32tof16"), "{hash}.{stage} must not quantize FP32 inputs via f32tof16");
                let iface_path = clean_src.join(format!("{hash}.pixel.interface"));
                let iface = read_interface(&iface_path).expect("clean .interface must parse");
                assert!(iface.keep_slot_views, "{hash}.pixel.interface must preserve slot-views");
            }
        }

        // If `target/shader-replace-clean` has already been compiled by `apps/larp/build.rs`,
        // verify EVERY DXIL container loads cleanly, has zero NATIVE_16BIT_OPS, zero
        // quadReadLaneAt, matching .interface (for pixel), and obeys LARP_RE_SLICE3=0 rollback.
        let clean_out = repo.join("target").join("shader-replace-clean");
        if clean_out.is_dir() {
            let empty_base = std::env::temp_dir().join("larp_slice3_empty_base");
            let _ = std::fs::create_dir_all(&empty_base);
            let (with_clean, refused, clean_n, fast_n, _, _) =
                read_with_layers(&empty_base, Some(&clean_out), None).expect("clean layer must load");
            assert_eq!(refused, 0, "zero clean shaders should be refused");
            assert_eq!(
                clean_n,
                discovered.len(),
                "every clean shader in shaders/replace-clean must compile and load"
            );
            assert_eq!(fast_n, 0, "fast layer must remain off");
            for (hash, stage) in &discovered {
                let stage_static: &'static str = match stage.as_str() {
                    "pixel" => "pixel",
                    "compute" => "compute",
                    "vertex" => "vertex",
                    "mesh" => "mesh",
                    other => panic!("unexpected stage {other}"),
                };
                let f = with_clean
                    .get(&(hash.clone(), stage_static))
                    .unwrap_or_else(|| panic!("{hash}.{stage}.dxil missing from clean layer"));
                if stage_static == "pixel" {
                    assert!(f.interface.as_ref().is_some_and(|i| i.keep_slot_views));
                } else if matches!(
                    hash.as_str(),
                    "f22a76fcb967ee59" | "3592426e3e9142d8" | "b58eb3ca6ee46427" | "6d7fe7745ab9c6d8"
                ) {
                    assert!(!f.views.is_empty(), "{hash}.compute.views must be loaded");
                }
                // Verify SFI0 feature flags in DXBC container do NOT set NATIVE_16BIT_OPS (bit 23 = 0x80_0000).
                let c = Container::parse(&f.bytes).expect("valid DXBC container");
                if let Some(sfi0) = c.part(FourCC(*b"SFI0")) && sfi0.data.len() >= 8 {
                    let flags = u64::from_le_bytes(sfi0.data[0..8].try_into().unwrap());
                    assert_eq!(flags & (1u64 << 23), 0, "{hash}.{stage}.dxil must not set NATIVE_16BIT_OPS");
                }
                // Verify no QuadReadLaneAt intrinsic in DXIL payload.
                assert!(
                    !f.bytes.windows(b"quadReadLaneAt".len()).any(|w| w == b"quadReadLaneAt"),
                    "{hash}.{stage}.dxil must not contain quadReadLaneAt"
                );
            }
            // Verify LARP_RE_SLICE3=0 / LARP_SHADER_REPLACE_CLEAN=0 (clean_dir = None) yields 0 overrides.
            let (without_clean, _, clean_n0, _, _, _) =
                read_with_layers(&empty_base, None, None).expect("base layer must load");
            assert_eq!(clean_n0, 0);
            assert!(without_clean.is_empty());
            let _ = std::fs::remove_dir_all(&empty_base);
        }
    }
}
