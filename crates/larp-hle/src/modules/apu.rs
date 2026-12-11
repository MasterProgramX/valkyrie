//! The console's audio decoder (`xapu.dll`): Opus packets in, float PCM out.
//!
//! A title connects once for one kind of processing, gets a block of memory
//! for its packets and output, and then queues per-stream commands
//! (activate, process, reset, deactivate) and dequeues one result per
//! command. We decode each command when it is queued, so its result is ready
//! at once; the order of results is the order of commands.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;

use opus_pure::OpusDecoder;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows_sys::Win32::System::Threading::{
    CreateEventW, GetCurrentThread, SetEvent, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
};

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
const QUEUE_FULL: HRESULT = 0x8AC8_1000_u32 as i32;
/// No result yet, which titles poll for.
pub(crate) const PENDING_RESULTS: HRESULT = 0x8AC8_1001_u32 as i32;
const INVALID_COMMAND: HRESULT = 0x8AC8_1002_u32 as i32;
const INVALID_STREAM: HRESULT = 0x8AC8_1003_u32 as i32;
const ALREADY_ACTIVE: HRESULT = 0x8AC8_1005_u32 as i32;
const BAD_PACKET: HRESULT = 0x8AC8_1008_u32 as i32;

/// Processing kinds; only plain decoding is implemented.
const DECODE_OPUS: u32 = 1;

const ACTIVATE: u32 = 1;
const DEACTIVATE: u32 = 2;
const PROCESS: u32 = 3;
const NOTIFY: u32 = 4;
const RESET: u32 = 5;

/// Command option: signal the connection's event when the result is ready.
const SIGNAL: u32 = 1;
/// Connect options.
const DEINTERLEAVED_OUTPUT: u32 = 4;
const RESULT_EVENT: u32 = 8;

/// The longest Opus packet duration at 48 kHz (120 ms).
const MAX_FRAMES: usize = 5760;

#[repr(C)]
pub struct ConnectInput {
    process: u32,
    streams: u32,
    commands_per_stream: u32,
    memory: u32,
    frames_per_output: u32,
    options: u32,
}

#[repr(C)]
pub struct ConnectOutput {
    memory: *mut c_void,
    result_event: HANDLE,
}

/// What every command starts with, and what its result echoes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CommandId {
    kind: u32,
    stream: u32,
    sequence: u32,
    options: u32,
    context: u64,
}

#[repr(C, packed)]
struct Activate {
    id: CommandId,
    channels: u32,
    init_length: u32,
    init: *const c_void,
    start_pitch: f32,
    processing_length: u32,
    processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Process {
    id: CommandId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_length: u32,
    input: *const u8,
    output_length: u32,
    output: *mut u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ApuResult {
    id: CommandId,
    state: u32,
    state_data: u64,
    usec: u64,
    error: HRESULT,
    frames: u32,
    output_length: u32,
    output: *mut u8,
    pitch: f32,
    input_length: u32,
    input: *const u8,
}

// SAFETY: the raw pointers are title addresses carried through, never
// dereferenced after the result is made.
unsafe impl Send for ApuResult {}

/// Parses `LARP_RE_AUDIO_OPT` (Pilar 4: decoupled async Opus worker + scratch
/// buffer reuse + MMCSS/priority + FTZ/DAZ). Default ON (`true`); set
/// `0`/`false`/`off`/`no` to roll back to synchronous in-caller decoding.
pub fn parse_audio_opt(env: Option<&str>) -> bool {
    !matches!(
        env.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

fn audio_opt_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_audio_opt(std::env::var("LARP_RE_AUDIO_OPT").ok().as_deref());
        tracing::info!(
            enabled = on,
            "LARP_RE_AUDIO_OPT: decoupled async Opus worker + XMA 64-bit bit reader"
        );
        on
    })
}

/// Command copied by value on enqueue for the decoupled Opus worker.
enum QueuedCommand {
    Activate { id: CommandId, channels: u32 },
    Deactivate { id: CommandId },
    Reset { id: CommandId },
    Notify { id: CommandId },
    Process(Process),
}

// SAFETY: `Process` carries pointers into `Connection::memory`, which outlives
// the worker thread (`XApuDisconnect` joins the worker before deallocating).
unsafe impl Send for QueuedCommand {}

impl QueuedCommand {
    fn id(&self) -> CommandId {
        match self {
            Self::Activate { id, .. }
            | Self::Deactivate { id }
            | Self::Reset { id }
            | Self::Notify { id } => *id,
            Self::Process(p) => p.id,
        }
    }
}

/// Per-connection decoder state (owned exclusively by the worker thread in
/// async mode, or guarded by `Mutex` in `LARP_RE_AUDIO_OPT=0` sync mode).
struct DecoderState {
    streams: Vec<Option<OpusDecoder>>,
    /// Reusable PCM scratch buffer (`MAX_FRAMES * 2` floats = 45 KiB).
    pcm: Vec<f32>,
}

impl DecoderState {
    fn new(stream_count: usize) -> Self {
        Self {
            streams: (0..stream_count).map(|_| None).collect(),
            pcm: vec![0f32; MAX_FRAMES * 2],
        }
    }
}

struct QueueState {
    pending: VecDeque<QueuedCommand>,
    /// Results not yet dequeued (including in-flight), per stream.
    queued: Vec<u32>,
    results: VecDeque<ApuResult>,
    commands: u32,
    dequeued: u32,
    shutdown: bool,
}

struct Shared {
    /// Auto-reset event handle stored as `usize` for `Send + Sync` (0 = none).
    event: usize,
    options: u32,
    per_stream: u32,
    stream_count: usize,
    queue: Mutex<QueueState>,
    wake: Condvar,
}

enum Mode {
    Async(Option<JoinHandle<()>>),
    Sync(Mutex<DecoderState>),
}

pub struct Connection {
    memory: *mut u8,
    layout: Layout,
    shared: Arc<Shared>,
    mode: Mode,
}

fn lock_queue(shared: &Shared) -> std::sync::MutexGuard<'_, QueueState> {
    shared.queue.lock().unwrap_or_else(|e| e.into_inner())
}

/// RAII guard for MMCSS `"Pro Audio"` thread registration on the Opus worker.
struct MmcssGuard {
    handle: HANDLE,
    revert: Option<unsafe extern "system" fn(HANDLE) -> i32>,
}

impl Drop for MmcssGuard {
    fn drop(&mut self) {
        if !self.handle.is_null()
            && let Some(revert) = self.revert
        {
            // SAFETY: handle returned by `AvSetMmThreadCharacteristicsW`.
            unsafe { revert(self.handle) };
        }
    }
}

/// Configures the dedicated Opus decoder thread with `THREAD_PRIORITY_ABOVE_NORMAL`,
/// opportunistic MMCSS `"Pro Audio"` registration, and SSE FTZ/DAZ (flush/denormals
/// to zero) to prevent subnormal stalls in Opus IIR/MDCT filters.
fn configure_audio_worker_thread() -> MmcssGuard {
    // SAFETY: valid pseudo-handle for current thread.
    unsafe {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 MXCSR control register is always present on x86-64.
    unsafe {
        let mut csr: u32 = 0;
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut csr, options(nostack, preserves_flags));
        // Bit 15 = FTZ (0x8000), Bit 6 = DAZ (0x0040).
        csr |= 0x8040;
        std::arch::asm!("ldmxcsr [{}]", in(reg) &csr, options(nostack, preserves_flags));
    }

    let mut guard = MmcssGuard {
        handle: std::ptr::null_mut(),
        revert: None,
    };
    // Opportunistic MMCSS registration via `avrt.dll` (no hard link dependency).
    const AVRT_DLL: [u16; 9] = [
        b'a' as u16, b'v' as u16, b'r' as u16, b't' as u16, b'.' as u16, b'd' as u16, b'l' as u16,
        b'l' as u16, 0,
    ];
    const PRO_AUDIO: [u16; 10] = [
        b'P' as u16, b'r' as u16, b'o' as u16, b' ' as u16, b'A' as u16, b'u' as u16, b'd' as u16,
        b'i' as u16, b'o' as u16, 0,
    ];
    // SAFETY: NUL-terminated UTF-16/ASCII names and standard Win32 `avrt.dll` signatures.
    unsafe {
        let module = LoadLibraryW(AVRT_DLL.as_ptr());
        if !module.is_null() {
            let set_fn = GetProcAddress(module, c"AvSetMmThreadCharacteristicsW".as_ptr().cast());
            let rev_fn = GetProcAddress(module, c"AvRevertMmThreadCharacteristics".as_ptr().cast());
            if let Some(set_raw) = set_fn {
                let set_mm: unsafe extern "system" fn(*const u16, *mut u32) -> HANDLE =
                    std::mem::transmute(set_raw);
                let mut task_index = 0u32;
                let h = set_mm(PRO_AUDIO.as_ptr(), &mut task_index);
                if !h.is_null() {
                    guard.handle = h;
                    guard.revert = rev_fn.map(|f| std::mem::transmute(f));
                }
            }
        }
    }
    guard
}

fn worker_loop(shared: Arc<Shared>, mut decoders: DecoderState) {
    let _mmcss = configure_audio_worker_thread();
    loop {
        let cmd = {
            let mut q = lock_queue(&shared);
            while q.pending.is_empty() && !q.shutdown {
                q = shared.wake.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            match q.pending.pop_front() {
                Some(cmd) => cmd,
                None => break,
            }
        };
        let signal = cmd.id().options & SIGNAL != 0;
        let result = run_command(&mut decoders, shared.options, cmd);
        {
            let mut q = lock_queue(&shared);
            q.results.push_back(result);
        }
        if signal && shared.event != 0 {
            // SAFETY: our event, alive until after this thread is joined.
            unsafe { SetEvent(shared.event as HANDLE) };
        }
    }
}

fn connect_with_mode(
    input: &ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
    async_mode: bool,
) -> HRESULT {
    if !(1..=500).contains(&input.streams)
        || !(1..=16).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return E_INVALIDARG;
    }
    if input.process != DECODE_OPUS {
        // shortcut: rate conversion (decode-convert, PCM convert) is not
        // implemented; add a resampler if a title connects for it.
        tracing::warn!(
            process = input.process,
            "audio decoder: processing kind not implemented"
        );
        return E_NOTIMPL;
    }
    if input.frames_per_output != 0 {
        return E_INVALIDARG;
    }
    let Ok(layout) = Layout::from_size_align(input.memory as usize, 16) else {
        return E_INVALIDARG;
    };
    // SAFETY: non-zero size.
    let memory = unsafe { std::alloc::alloc_zeroed(layout) };
    if memory.is_null() {
        return E_OUTOFMEMORY;
    }
    let event = if input.options & RESULT_EVENT != 0 {
        // SAFETY: plain auto-reset event, no name.
        unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) }
    } else {
        std::ptr::null_mut()
    };
    let streams = input.streams as usize;
    tracing::debug!(
        streams,
        memory = input.memory,
        options = input.options,
        async_worker = async_mode,
        "audio decoder: connected"
    );
    let shared = Arc::new(Shared {
        event: event as usize,
        options: input.options,
        per_stream: input.commands_per_stream,
        stream_count: streams,
        queue: Mutex::new(QueueState {
            pending: VecDeque::new(),
            queued: vec![0; streams],
            results: VecDeque::new(),
            commands: 0,
            dequeued: 0,
            shutdown: false,
        }),
        wake: Condvar::new(),
    });
    let mode = if async_mode {
        let worker_shared = Arc::clone(&shared);
        let decoders = DecoderState::new(streams);
        match std::thread::Builder::new()
            .name("larp Opus decoder".into())
            .spawn(move || worker_loop(worker_shared, decoders))
        {
            Ok(join) => Mode::Async(Some(join)),
            Err(e) => {
                tracing::warn!(error = %e, "audio decoder: async worker spawn failed; falling back to sync");
                Mode::Sync(Mutex::new(DecoderState::new(streams)))
            }
        }
    } else {
        Mode::Sync(Mutex::new(DecoderState::new(streams)))
    };
    let connection = Box::new(Connection {
        memory,
        layout,
        shared,
        mode,
    });
    // SAFETY: checked non-null.
    unsafe {
        output.write(ConnectOutput {
            memory: memory.cast(),
            result_event: event,
        });
        handle.write(Box::into_raw(connection));
    }
    S_OK
}

pub extern "system" fn XApuConnect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
) -> HRESULT {
    if input.is_null() || output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    let input = unsafe { &*input };
    connect_with_mode(input, output, handle, audio_opt_enabled())
}

pub extern "system" fn XApuDisconnect(handle: *mut Connection) -> HRESULT {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XApuConnect`; disconnected once.
    let mut connection = unsafe { Box::from_raw(handle) };
    if let Mode::Async(ref mut worker) = connection.mode {
        {
            let mut q = lock_queue(&connection.shared);
            q.shutdown = true;
        }
        connection.shared.wake.notify_all();
        if let Some(join) = worker.take() {
            let _ = join.join();
        }
    }
    if connection.shared.event != 0 {
        // SAFETY: our event, worker already joined.
        unsafe { CloseHandle(connection.shared.event as HANDLE) };
    }
    // SAFETY: allocated in `XApuConnect` with this layout; worker already joined.
    unsafe { std::alloc::dealloc(connection.memory, connection.layout) };
    S_OK
}

pub extern "system" fn XApuEnqueueCommand(
    handle: *mut Connection,
    command: *const CommandId,
    total: *mut u32,
) -> HRESULT {
    if handle.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`; every command starts with an id.
    let (connection, id) = unsafe { (&*handle, command.read_unaligned()) };
    let stream = id.stream as usize;
    if stream >= connection.shared.stream_count {
        return INVALID_STREAM;
    }
    let queued_cmd = match id.kind {
        ACTIVATE => {
            // SAFETY: an activate command is this struct.
            let channels = unsafe { command.cast::<Activate>().read_unaligned() }.channels;
            QueuedCommand::Activate { id, channels }
        }
        DEACTIVATE => QueuedCommand::Deactivate { id },
        RESET => QueuedCommand::Reset { id },
        NOTIFY => QueuedCommand::Notify { id },
        PROCESS => {
            // SAFETY: a process command is this struct.
            let cmd = unsafe { command.cast::<Process>().read_unaligned() };
            QueuedCommand::Process(cmd)
        }
        _ => return INVALID_COMMAND,
    };

    match &connection.mode {
        Mode::Async(_) => {
            let mut q = lock_queue(&connection.shared);
            if q.queued[stream] >= connection.shared.per_stream {
                return QUEUE_FULL;
            }
            q.queued[stream] += 1;
            q.commands = q.commands.wrapping_add(1);
            let commands = q.commands;
            q.pending.push_back(queued_cmd);
            drop(q);
            connection.shared.wake.notify_one();
            if !total.is_null() {
                // SAFETY: optional out parameter.
                unsafe { total.write(commands) };
            }
            S_OK
        }
        Mode::Sync(decoders) => {
            let mut q = lock_queue(&connection.shared);
            if q.queued[stream] >= connection.shared.per_stream {
                return QUEUE_FULL;
            }
            let mut dec = decoders.lock().unwrap_or_else(|e| e.into_inner());
            let result = run_command(&mut dec, connection.shared.options, queued_cmd);
            drop(dec);
            q.queued[stream] += 1;
            q.commands = q.commands.wrapping_add(1);
            let commands = q.commands;
            q.results.push_back(result);
            drop(q);
            if !total.is_null() {
                // SAFETY: optional out parameter.
                unsafe { total.write(commands) };
            }
            if id.options & SIGNAL != 0 && connection.shared.event != 0 {
                // SAFETY: our event.
                unsafe { SetEvent(connection.shared.event as HANDLE) };
            }
            S_OK
        }
    }
}

fn run_command(decoders: &mut DecoderState, options: u32, cmd: QueuedCommand) -> ApuResult {
    let id = cmd.id();
    let stream = id.stream as usize;
    let mut result = ApuResult {
        id,
        state: 0,
        state_data: 0,
        usec: 0,
        error: S_OK,
        frames: 0,
        output_length: 0,
        output: std::ptr::null_mut(),
        pitch: 1.0,
        input_length: 0,
        input: std::ptr::null(),
    };
    let DecoderState { streams, pcm } = decoders;
    let decoder = &mut streams[stream];
    match cmd {
        QueuedCommand::Activate { channels, .. } => {
            tracing::trace!(stream, channels, "Opus stream: activated");
            result.error = if decoder.is_some() {
                ALREADY_ACTIVE
            } else {
                match OpusDecoder::new(48_000, channels as usize) {
                    Ok(d) if (1..=2).contains(&channels) => {
                        *decoder = Some(d);
                        S_OK
                    }
                    _ => {
                        odd(
                            "Opus stream: activation refused",
                            stream,
                            format_args!("channels={channels}"),
                        );
                        E_INVALIDARG
                    }
                }
            };
        }
        QueuedCommand::Deactivate { .. } => *decoder = None,
        QueuedCommand::Reset { .. } => {
            if let Some(d) = decoder {
                let _ = d.reset_state();
            }
        }
        QueuedCommand::Notify { .. } => {}
        QueuedCommand::Process(command) => match decoder {
            Some(d) => process(d, pcm, options, &command, &mut result),
            None => {
                odd("Opus stream: packet for a stream not active", stream, format_args!(""));
                result.error = INVALID_STREAM;
            }
        },
    }
    result
}

/// Decodes one packet into the command's output buffer, keeping the frames
/// from `first_frame` on, at most `frame_count` of them.
fn process(
    decoder: &mut OpusDecoder,
    pcm_scratch: &mut Vec<f32>,
    options: u32,
    command: &Process,
    result: &mut ApuResult,
) {
    let channels = decoder.channels();
    let (input, input_length) = (command.input, command.input_length);
    let (output, output_length) = (command.output, command.output_length);
    result.input = input;
    result.input_length = input_length;
    result.output = output;
    if input.is_null() || output.is_null() || input_length == 0 {
        result.error = E_INVALIDARG;
        return;
    }
    // SAFETY: the title's packet in its connection memory.
    let packet = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
    let need = MAX_FRAMES * channels;
    if pcm_scratch.len() < need {
        pcm_scratch.resize(need, 0.0);
    }
    let pcm = &mut pcm_scratch[..need];
    let decoded = match decoder.decode(packet, MAX_FRAMES, pcm) {
        Ok(n) => n,
        Err(e) => {
            odd("Opus stream: packet did not decode", command.id.stream as usize, format_args!("bytes={input_length} {e:?}"));
            result.error = BAD_PACKET;
            return;
        }
    };
    let first = (command.first_frame as usize).min(decoded);
    let frames = (decoded - first)
        .min(command.frame_count as usize)
        .min(output_length as usize / (4 * channels));
    let kept = &pcm[first * channels..(first + frames) * channels];
    // SAFETY: the title's output buffer holds `output_length` bytes.
    let out = unsafe { std::slice::from_raw_parts_mut(output.cast::<f32>(), frames * channels) };
    if options & DEINTERLEAVED_OUTPUT != 0 && channels == 2 {
        for (i, frame) in kept.as_chunks::<2>().0.iter().enumerate() {
            (out[i], out[frames + i]) = (frame[0], frame[1]);
        }
    } else {
        out.copy_from_slice(kept);
    }
    result.frames = frames as u32;
    result.output_length = (frames * channels * 4) as u32;
    if frames == 0 {
        odd(
            "Opus stream: packet gave no frames",
            command.id.stream as usize,
            format_args!(
                "decoded={decoded} first_frame={} frame_count={} output_bytes={output_length}",
                { command.first_frame },
                { command.frame_count }
            ),
        );
    }
}

/// TEMPORARY (phone audio): the first few of each kind of Opus command that gives the title no
/// sound, which the title is otherwise told only by a result's error or length.
fn odd(what: &'static str, stream: usize, detail: std::fmt::Arguments) {
    static SAID: Mutex<Vec<(&'static str, u32)>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    let count = match said.iter_mut().find(|(w, _)| *w == what) {
        Some((_, n)) => n,
        None => {
            said.push((what, 0));
            &mut said.last_mut().expect("pushed").1
        }
    };
    *count += 1;
    if *count <= 20 || count.is_power_of_two() {
        tracing::debug!(stream, count = *count, "{what}: {detail}");
    }
}

pub extern "system" fn XApuDequeueResult(handle: *mut Connection, out: *mut ApuResult) -> HRESULT {
    if handle.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`.
    let mut state = lock_queue(&unsafe { &*handle }.shared);
    let Some(result) = state.results.pop_front() else {
        return PENDING_RESULTS;
    };
    let stream = result.id.stream as usize;
    state.queued[stream] -= 1;
    state.dequeued = state.dequeued.wrapping_add(1);
    // SAFETY: the title passes room for one result.
    unsafe { out.write_unaligned(result) };
    S_OK
}

pub extern "system" fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: a connection from `XApuConnect`.
    let state = lock_queue(&unsafe { &*handle }.shared);
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(state.dequeued) };
    }
    state.results.len() as u32
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "apu",
        dlls: &["xapu.dll"],
        exports: vec![
            hle_export!(XApuConnect),
            hle_export!(XApuDisconnect),
            hle_export!(XApuEnqueueCommand),
            hle_export!(XApuDequeueResult),
            hle_export!(XApuGetResultCount),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_opt_switch_parses_rollback() {
        assert!(parse_audio_opt(None));
        assert!(parse_audio_opt(Some("1")));
        assert!(parse_audio_opt(Some("true")));
        assert!(!parse_audio_opt(Some("0")));
        assert!(!parse_audio_opt(Some("false")));
        assert!(!parse_audio_opt(Some("off")));
        assert!(!parse_audio_opt(Some("no")));
    }

    fn run_sequence(async_mode: bool, options: u32) -> (Vec<(u32, u32, HRESULT, u32, u32)>, Vec<u8>) {
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 2,
            commands_per_stream: 8,
            memory: 64 * 1024,
            frames_per_output: 0,
            options,
        };
        let mut out = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle: *mut Connection = std::ptr::null_mut();
        assert_eq!(connect_with_mode(&input, &mut out, &mut handle, async_mode), S_OK);
        assert!(!handle.is_null());
        assert!(!out.memory.is_null());

        // Write a valid RFC 6716 20ms stereo CELT silence Opus packet into connection memory.
        let pkt: [u8; 3] = [0xFC, 0xFF, 0xFE];
        let mem_base = out.memory.cast::<u8>();
        let out_offset = 1024usize;
        let out_bytes = 960 * 2 * 4; // 960 frames * 2 channels * f32
        // SAFETY: within the 64 KiB connection allocation.
        unsafe {
            std::ptr::copy_nonoverlapping(pkt.as_ptr(), mem_base, pkt.len());
        }

        let act = Activate {
            id: CommandId { kind: ACTIVATE, stream: 0, sequence: 1, options: SIGNAL, context: 10 },
            channels: 2,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        let proc_cmd = Process {
            id: CommandId { kind: PROCESS, stream: 0, sequence: 2, options: SIGNAL, context: 20 },
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: pkt.len() as u32,
            input: mem_base,
            output_length: out_bytes as u32,
            // SAFETY: within the 64 KiB connection allocation.
            output: unsafe { mem_base.add(out_offset) },
        };
        let reset = CommandId { kind: RESET, stream: 0, sequence: 3, options: 0, context: 30 };
        let deact = CommandId { kind: DEACTIVATE, stream: 0, sequence: 4, options: SIGNAL, context: 40 };

        let mut total = 0u32;
        assert_eq!(XApuEnqueueCommand(handle, (&raw const act).cast(), &mut total), S_OK);
        assert_eq!(total, 1);
        assert_eq!(XApuEnqueueCommand(handle, (&raw const proc_cmd).cast(), &mut total), S_OK);
        assert_eq!(total, 2);
        assert_eq!(XApuEnqueueCommand(handle, &raw const reset, &mut total), S_OK);
        assert_eq!(total, 3);
        assert_eq!(XApuEnqueueCommand(handle, &raw const deact, &mut total), S_OK);
        assert_eq!(total, 4);

        let mut results = Vec::new();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while results.len() < 4 {
            let mut r = std::mem::MaybeUninit::<ApuResult>::zeroed();
            let hr = XApuDequeueResult(handle, r.as_mut_ptr());
            if hr == S_OK {
                // SAFETY: initialized by `XApuDequeueResult`.
                let r = unsafe { r.assume_init() };
                results.push((
                    { r.id.kind },
                    { r.id.sequence },
                    { r.error },
                    { r.frames },
                    { r.output_length },
                ));
            } else {
                assert_eq!(hr, PENDING_RESULTS);
                assert!(std::time::Instant::now() < deadline, "timed out waiting for async Opus worker");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        // SAFETY: within the 64 KiB connection allocation.
        let pcm_bytes = unsafe { std::slice::from_raw_parts(mem_base.add(out_offset), out_bytes).to_vec() };
        assert_eq!(XApuDisconnect(handle), S_OK);
        (results, pcm_bytes)
    }

    #[test]
    fn async_and_sync_decode_match_bit_for_bit_and_preserve_fifo() {
        for opts in [RESULT_EVENT, RESULT_EVENT | DEINTERLEAVED_OUTPUT] {
            let (sync_res, sync_pcm) = run_sequence(false, opts);
            let (async_res, async_pcm) = run_sequence(true, opts);
            assert_eq!(async_res, sync_res);
            assert_eq!(async_pcm, sync_pcm);
            // Verify strict FIFO sequence ordering 1..=4 and successful decode.
            let seqs: Vec<u32> = async_res.iter().map(|r| r.1).collect();
            assert_eq!(seqs, vec![1, 2, 3, 4]);
            assert_eq!(async_res[1].2, S_OK);
            assert_eq!(async_res[1].3, 960);
        }
    }
}
