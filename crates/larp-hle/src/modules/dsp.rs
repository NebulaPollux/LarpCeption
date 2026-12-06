//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. Commands complete when submitted here.
//!
//! Mono 1024-sample convolution streams are computed on the CPU using
//! partitioned frequency-domain convolution with a 2048-point radix-2 FFT.
//! Unsupported stream kinds, channel counts, or block sizes output silence.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{Ordering, fence};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

const BLOCK_SIZE: usize = 1024;
const FFT_SIZE: usize = 2048;
const HALF_BINS: usize = 1024;
const FFT_LOG2: u32 = 11;
const IR_SENTINEL: u32 = 0xFFFF_ACE1;
const IFFT_SCALE: f32 = 2.0 / (FFT_SIZE as f32);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Complex {
    re: f32,
    im: f32,
}

impl Complex {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };

    #[inline]
    fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    #[inline]
    fn mul_add_to(&self, rhs: Self, acc: &mut Self) {
        acc.re += self.re * rhs.re - self.im * rhs.im;
        acc.im += self.re * rhs.im + self.im * rhs.re;
    }
}

struct FftPlan {
    bit_rev: [u16; FFT_SIZE],
    fwd_twiddles: Vec<Complex>,
    inv_twiddles: Vec<Complex>,
}

static FFT_PLAN: OnceLock<FftPlan> = OnceLock::new();

fn fft_plan() -> &'static FftPlan {
    FFT_PLAN.get_or_init(|| {
        let mut bit_rev = [0u16; FFT_SIZE];
        let shift = u16::BITS - FFT_LOG2;
        for i in 0..FFT_SIZE {
            bit_rev[i] = (i as u16).reverse_bits() >> shift;
        }
        let mut fwd_twiddles = Vec::with_capacity(FFT_SIZE - 1);
        let mut inv_twiddles = Vec::with_capacity(FFT_SIZE - 1);
        for stage in 0..FFT_LOG2 {
            let half = 1usize << stage;
            let len = (half << 1) as f64;
            for k in 0..half {
                let angle = 2.0 * std::f64::consts::PI * (k as f64) / len;
                let (sin, cos) = angle.sin_cos();
                fwd_twiddles.push(Complex {
                    re: cos as f32,
                    im: -sin as f32,
                });
                inv_twiddles.push(Complex {
                    re: cos as f32,
                    im: sin as f32,
                });
            }
        }
        FftPlan {
            bit_rev,
            fwd_twiddles,
            inv_twiddles,
        }
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fft_stage_avx2(buf: &mut [Complex; FFT_SIZE], twiddles: &[Complex], half: usize) {
    use std::arch::x86_64::*;
    let step = half << 1;
    let base = buf.as_mut_ptr().cast::<f32>();
    let tw = twiddles.as_ptr().cast::<f32>();
    for block_start in (0..FFT_SIZE).step_by(step) {
        let mut k = 0;
        while k < half {
            let i0 = (block_start + k) * 2;
            let i1 = (block_start + k + half) * 2;
            let u = unsafe { _mm256_loadu_ps(base.add(i0)) };
            let v = unsafe { _mm256_loadu_ps(base.add(i1)) };
            let w = unsafe { _mm256_loadu_ps(tw.add(k * 2)) };
            let v_re = _mm256_moveldup_ps(v);
            let v_im = _mm256_movehdup_ps(v);
            let w_sw = _mm256_permute_ps::<0xB1>(w);
            let t = _mm256_fmaddsub_ps(v_re, w, _mm256_mul_ps(v_im, w_sw));
            unsafe {
                _mm256_storeu_ps(base.add(i0), _mm256_add_ps(u, t));
                _mm256_storeu_ps(base.add(i1), _mm256_sub_ps(u, t));
            }
            k += 4;
        }
    }
}

/// Register-tiled AVX2+FMA partitioned complex MAC: accumulates 16 complex
/// bins (4 YMM registers) across all `num_partitions` before writing `acc`
/// once, eliminating 2x memory traffic on `acc` per partition.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn convolve_partitions_avx2(
    ring: &[Complex],
    ir_partitions: &[Complex],
    ring_head: usize,
    num_partitions: usize,
    acc: &mut [Complex],
) {
    use std::arch::x86_64::*;
    debug_assert_eq!(acc.len(), HALF_BINS);
    debug_assert!(ring.len() >= num_partitions * HALF_BINS);
    debug_assert!(ir_partitions.len() >= num_partitions * HALF_BINS);
    let rp = ring.as_ptr().cast::<f32>();
    let ip = ir_partitions.as_ptr().cast::<f32>();
    let ap = acc.as_mut_ptr().cast::<f32>();
    let mut b = 0usize;
    while b < HALF_BINS {
        let mut c0 = _mm256_setzero_ps();
        let mut c1 = _mm256_setzero_ps();
        let mut c2 = _mm256_setzero_ps();
        let mut c3 = _mm256_setzero_ps();
        let boff = b * 2;
        let mut slot = ring_head;
        for k in 0..num_partitions {
            let xbase = unsafe { rp.add(slot * (HALF_BINS * 2) + boff) };
            let ibase = unsafe { ip.add(k * (HALF_BINS * 2) + boff) };

            macro_rules! cmac {
                ($c:ident, $off:expr) => {{
                    let a = unsafe { _mm256_loadu_ps(xbase.add($off)) };
                    let w = unsafe { _mm256_loadu_ps(ibase.add($off)) };
                    let a_re = _mm256_moveldup_ps(a);
                    let a_im = _mm256_movehdup_ps(a);
                    let w_sw = _mm256_permute_ps::<0xB1>(w);
                    let prod = _mm256_fmaddsub_ps(a_re, w, _mm256_mul_ps(a_im, w_sw));
                    $c = _mm256_add_ps($c, prod);
                }};
            }
            cmac!(c0, 0);
            cmac!(c1, 8);
            cmac!(c2, 16);
            cmac!(c3, 24);

            slot = if slot == 0 { num_partitions - 1 } else { slot - 1 };
        }
        unsafe {
            _mm256_storeu_ps(ap.add(boff), c0);
            _mm256_storeu_ps(ap.add(boff + 8), c1);
            _mm256_storeu_ps(ap.add(boff + 16), c2);
            _mm256_storeu_ps(ap.add(boff + 24), c3);
        }
        b += 16;
    }
}

#[cfg(target_arch = "x86_64")]
fn has_avx2_fma() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
}

/// In-place radix-2 DIT FFT (unnormalized for both forward and inverse).
fn fft(buf: &mut [Complex; FFT_SIZE], inverse: bool) {
    let plan = fft_plan();
    for i in 0..FFT_SIZE {
        let j = plan.bit_rev[i] as usize;
        if i < j {
            buf.swap(i, j);
        }
    }
    let twiddles_all = if inverse {
        &plan.inv_twiddles
    } else {
        &plan.fwd_twiddles
    };
    #[cfg(target_arch = "x86_64")]
    let avx2 = has_avx2_fma();
    for stage in 0..FFT_LOG2 {
        let half = 1usize << stage;
        let twiddles = &twiddles_all[(half - 1)..(half - 1 + half)];
        #[cfg(target_arch = "x86_64")]
        if avx2 && half >= 4 {
            // SAFETY: CPU feature checked by `has_avx2_fma()`; `half` is a
            // power of two >= 4 so `k` steps cleanly by 4.
            unsafe { fft_stage_avx2(buf, twiddles, half) };
            continue;
        }
        let step = half << 1;
        for block_start in (0..FFT_SIZE).step_by(step) {
            for k in 0..half {
                let i0 = block_start + k;
                let i1 = i0 + half;
                let t = buf[i1].mul(twiddles[k]);
                let u = buf[i0];
                buf[i0] = Complex {
                    re: u.re + t.re,
                    im: u.im + t.im,
                };
                buf[i1] = Complex {
                    re: u.re - t.re,
                    im: u.im - t.im,
                };
            }
        }
    }
}

struct ConvolutionState {
    ir_partitions: Vec<Complex>,
    num_partitions: usize,
    ring: Vec<Complex>,
    ring_head: usize,
    fft_buf: Box<[Complex; FFT_SIZE]>,
}

impl ConvolutionState {
    /// Parses a partitioned frequency-domain IR for mono 1024-sample convolution.
    fn from_desc(desc: &StreamDesc) -> Option<Self> {
        let (kind, frames, channels, ir_floats, ir) =
            (desc.kind, desc.frames, desc.channels, desc.ir_floats, desc.ir);
        if kind != CONVOLUTION || channels != 1 || frames != BLOCK_SIZE as u32 || ir.is_null() {
            return None;
        }
        let mut num_partitions = (ir_floats as usize) / FFT_SIZE;
        if num_partitions == 0 {
            return None;
        }
        // SAFETY: `ir` is non-null and the title provides at least `ir_floats` f32 values.
        let ir_slice = unsafe { std::slice::from_raw_parts(ir, num_partitions * FFT_SIZE) };
        if ir_slice[(num_partitions - 1) * FFT_SIZE].to_bits() == IR_SENTINEL {
            num_partitions -= 1;
        }
        if num_partitions == 0 {
            return None;
        }
        let mut ir_partitions = Vec::with_capacity(num_partitions * HALF_BINS);
        for p in 0..num_partitions {
            let part = &ir_slice[p * FFT_SIZE..(p + 1) * FFT_SIZE];
            for b in 0..HALF_BINS {
                ir_partitions.push(Complex {
                    re: part[2 * b],
                    im: part[2 * b + 1],
                });
            }
        }
        Some(Self {
            ir_partitions,
            num_partitions,
            ring: vec![Complex::ZERO; num_partitions * HALF_BINS],
            ring_head: 0,
            fft_buf: Box::new([Complex::ZERO; FFT_SIZE]),
        })
    }

    fn process(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
        for i in 0..BLOCK_SIZE {
            self.fft_buf[i] = Complex {
                re: input[i],
                im: 0.0,
            };
        }
        self.fft_buf[BLOCK_SIZE..FFT_SIZE].fill(Complex::ZERO);

        fft(&mut self.fft_buf, false);

        let head_offset = self.ring_head * HALF_BINS;
        self.ring[head_offset..head_offset + HALF_BINS]
            .copy_from_slice(&self.fft_buf[..HALF_BINS]);

        #[cfg(target_arch = "x86_64")]
        let avx2 = has_avx2_fma();
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: AVX2+FMA verified; `ring`, `ir_partitions`, and `fft_buf[..HALF_BINS]`
            // have exact partition sizes.
            unsafe {
                convolve_partitions_avx2(
                    &self.ring,
                    &self.ir_partitions,
                    self.ring_head,
                    self.num_partitions,
                    &mut self.fft_buf[..HALF_BINS],
                );
            }
        } else {
            self.fft_buf[..HALF_BINS].fill(Complex::ZERO);
            for k in 0..self.num_partitions {
                let slot = (self.ring_head + self.num_partitions - k) % self.num_partitions;
                let x_part = &self.ring[slot * HALF_BINS..(slot + 1) * HALF_BINS];
                let ir_part = &self.ir_partitions[k * HALF_BINS..(k + 1) * HALF_BINS];
                for b in 0..HALF_BINS {
                    x_part[b].mul_add_to(ir_part[b], &mut self.fft_buf[b]);
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            self.fft_buf[..HALF_BINS].fill(Complex::ZERO);
            for k in 0..self.num_partitions {
                let slot = (self.ring_head + self.num_partitions - k) % self.num_partitions;
                let x_part = &self.ring[slot * HALF_BINS..(slot + 1) * HALF_BINS];
                let ir_part = &self.ir_partitions[k * HALF_BINS..(k + 1) * HALF_BINS];
                for b in 0..HALF_BINS {
                    x_part[b].mul_add_to(ir_part[b], &mut self.fft_buf[b]);
                }
            }
        }

        self.ring_head = (self.ring_head + 1) % self.num_partitions;

        self.fft_buf[HALF_BINS] = Complex::ZERO;
        for b in 1..HALF_BINS {
            self.fft_buf[FFT_SIZE - b] = self.fft_buf[b].conj();
        }

        fft(&mut self.fft_buf, true);

        let gain_start = gains[0];
        let gain_step = (gains[1] - gains[0]) / (BLOCK_SIZE as f32);
        for i in 0..BLOCK_SIZE {
            let gain = gain_start + gain_step * (i as f32);
            output[i] = self.fft_buf[BLOCK_SIZE + i].re * IFFT_SCALE * gain;
        }
    }
}

pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: u32,
    completed: u32,
    reserved: u32,
    result: HRESULT,
}

/// Runtime toggle for offloading mono convolution DSP work onto a dedicated
/// background worker thread (`LARP_ASYNC_DSP=0` runs synchronously).
fn async_dsp_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_ASYNC_DSP").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no")
        );
        tracing::info!(async_dsp = on, "audio DSP: execution mode selected");
        on
    })
}

struct AsyncConv {
    conv: Mutex<ConvolutionState>,
    /// Reusable snapshot buffer of the submitted block's input samples (only
    /// written when `pending == 0`, read by the worker while `pending == 1`).
    input_copy: std::cell::UnsafeCell<Box<[f32; BLOCK_SIZE]>>,
    pending: Mutex<bool>,
    done: Condvar,
}

// SAFETY: `input_copy` is strictly serialized by `pending` (producer writes
// only while `pending == false`, worker reads only while `pending == true`),
// and `conv` is behind its own `Mutex`.
unsafe impl Send for AsyncConv {}
unsafe impl Sync for AsyncConv {}

impl AsyncConv {
    fn wait_idle(&self) {
        let mut p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        while *p {
            p = self.done.wait(p).unwrap_or_else(|e| e.into_inner());
        }
    }
}

struct DspJob {
    state: Arc<AsyncConv>,
    output: usize,
    gains: [f32; 2],
    status: usize,
    ticket: u32,
}

struct DspWorker {
    queue: Mutex<VecDeque<DspJob>>,
    cv: Condvar,
}

fn dsp_worker() -> &'static DspWorker {
    static WORKER: OnceLock<DspWorker> = OnceLock::new();
    WORKER.get_or_init(|| {
        let w = DspWorker {
            queue: Mutex::new(VecDeque::with_capacity(16)),
            cv: Condvar::new(),
        };
        let ptr = &w as *const DspWorker as usize;
        // NOTE: leak/OnceLock guarantees static lifetime; spawn after return
        // below using the static reference instead.
        let _ = ptr;
        w
    })
}

fn ensure_dsp_thread() -> &'static DspWorker {
    let worker = dsp_worker();
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("larp-dsp".into())
            .spawn(move || {
                loop {
                    let job = {
                        let mut q = worker.queue.lock().unwrap_or_else(|e| e.into_inner());
                        while q.is_empty() {
                            q = worker.cv.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                        q.pop_front().unwrap()
                    };
                    {
                        let mut conv = job.state.conv.lock().unwrap_or_else(|e| e.into_inner());
                        // SAFETY: `pending == true` guarantees exclusive read of `input_copy`;
                        // `output` and `status` remain live until `XDspDeactivate` waits for `pending == false`.
                        unsafe {
                            let input = &*job.state.input_copy.get();
                            let output = std::slice::from_raw_parts_mut(job.output as *mut f32, BLOCK_SIZE);
                            conv.process(&input[..], output, job.gains);
                            let status = &mut *(job.status as *mut Status);
                            std::ptr::write_volatile(&mut status.result, S_OK);
                            fence(Ordering::Release);
                            std::ptr::write_volatile(&mut status.completed, job.ticket);
                        }
                    }
                    {
                        let mut p = job.state.pending.lock().unwrap_or_else(|e| e.into_inner());
                        *p = false;
                        job.state.done.notify_all();
                    }
                }
            });
    });
    worker
}

pub struct Stream {
    dsp: *mut Dsp,
    frames: u32,
    channels: u32,
    status: Box<Status>,
    convolution: Option<Arc<AsyncConv>>,
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::debug!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP: connected"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    tracing::trace!(
        kind,
        options,
        frames,
        channels,
        "audio DSP stream: activated"
    );
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    let new = Box::new(Stream {
        dsp,
        frames: desc.frames,
        channels: desc.channels,
        status: Box::new(Status {
            submitted: 0,
            completed: 0,
            reserved: 0,
            result: S_OK,
        }),
        convolution: ConvolutionState::from_desc(desc).map(|c| {
            Arc::new(AsyncConv {
                conv: Mutex::new(c),
                input_copy: std::cell::UnsafeCell::new(Box::new([0.0f32; BLOCK_SIZE])),
                pending: Mutex::new(false),
                done: Condvar::new(),
            })
        }),
    });
    // SAFETY: checked non-null.
    unsafe {
        status.write(&*new.status);
        stream.write(Box::into_raw(new));
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    if let Some(conv) = &stream.convolution {
        conv.wait_idle();
    }
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// Processes one block and publishes completion: mono 1024-sample convolution
/// runs asynchronously on a background worker thread (unless `LARP_ASYNC_DSP=0`);
/// unsupported modes write silence synchronously.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (stream, command) = unsafe { (&mut *stream, &*command) };
    let status = &mut *stream.status;
    let next = status.submitted.wrapping_add(1);
    if !command.output.is_null()
        && let Some(async_conv) = stream.convolution.as_ref()
        && !command.input.is_null()
    {
        if async_dsp_enabled() {
            async_conv.wait_idle();
            // SAFETY: `pending == false` after `wait_idle`; `command.input` holds
            // `BLOCK_SIZE` f32 samples.
            unsafe {
                let src = std::slice::from_raw_parts(command.input, BLOCK_SIZE);
                (*async_conv.input_copy.get()).copy_from_slice(src);
                std::ptr::write_volatile(&mut status.submitted, next);
            }
            if !ticket.is_null() {
                // SAFETY: optional out parameter.
                unsafe { ticket.write(next) };
            }
            {
                let mut p = async_conv.pending.lock().unwrap_or_else(|e| e.into_inner());
                *p = true;
            }
            let worker = ensure_dsp_thread();
            {
                let mut q = worker.queue.lock().unwrap_or_else(|e| e.into_inner());
                q.push_back(DspJob {
                    state: Arc::clone(async_conv),
                    output: command.output as usize,
                    gains: command.gains,
                    status: status as *mut Status as usize,
                    ticket: next,
                });
            }
            worker.cv.notify_one();
            return S_OK;
        }
        async_conv.wait_idle();
        let mut conv = async_conv.conv.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: mono 1024-sample convolution stream; title provides one
        // `BLOCK_SIZE` input block and one `BLOCK_SIZE` output block.
        let (input, output) = unsafe {
            (
                std::slice::from_raw_parts(command.input, BLOCK_SIZE),
                std::slice::from_raw_parts_mut(command.output, BLOCK_SIZE),
            )
        };
        conv.process(input, output, command.gains);
    } else if !command.output.is_null() {
        let samples = (stream.frames * stream.channels) as usize;
        // SAFETY: the title's output buffer holds one block of the stream.
        unsafe { std::ptr::write_bytes(command.output, 0, samples) };
    }
    // SAFETY: the status block is read by title code on other threads; the
    // release fence ensures output samples are visible before `completed`.
    unsafe {
        std::ptr::write_volatile(&mut status.submitted, next);
        std::ptr::write_volatile(&mut status.result, S_OK);
        fence(Ordering::Release);
        std::ptr::write_volatile(&mut status.completed, next);
    }
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_desc(kind: u32, frames: u32, channels: u32, ir: &[f32]) -> StreamDesc {
        StreamDesc {
            kind,
            options: 0,
            frames,
            channels,
            ir_floats: ir.len() as u32,
            ir: if ir.is_empty() {
                std::ptr::null()
            } else {
                ir.as_ptr()
            },
        }
    }

    #[test]
    fn convolution_bin_scale_and_gain_ramp() {
        let mut ir = vec![0.0f32; FFT_SIZE];
        ir[2 * 4] = 1.0;

        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("mono 1024 convolution");

        let mut input = vec![0.0f32; BLOCK_SIZE];
        input[0] = 1.0;
        let mut output = vec![0.0f32; BLOCK_SIZE];

        conv.process(&input, &mut output, [0.25, 0.75]);

        for (i, &sample) in output.iter().enumerate() {
            let n = (BLOCK_SIZE + i) as f32;
            let gain = 0.25 + 0.5 * (i as f32 / BLOCK_SIZE as f32);
            let expected =
                2.0 * (2.0 * std::f32::consts::PI * 4.0 * n / FFT_SIZE as f32).cos()
                    * IFFT_SCALE
                    * gain;
            assert!(
                (sample - expected).abs() < 1e-5,
                "sample {i}: got {sample}, expected {expected}"
            );
        }
    }

    #[test]
    fn ir_sentinel_skips_final_partition() {
        let mut ir = vec![0.0f32; 2 * FFT_SIZE];
        ir[FFT_SIZE] = f32::from_bits(IR_SENTINEL);
        ir[FFT_SIZE + 2 * 4] = 1.0;

        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("1 valid partition remains");
        assert_eq!(conv.num_partitions, 1);

        let mut impulse = vec![0.0f32; BLOCK_SIZE];
        impulse[0] = 1.0;
        let zeros = vec![0.0f32; BLOCK_SIZE];
        let mut output = vec![1.0f32; BLOCK_SIZE];

        conv.process(&impulse, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        let mut only_sentinel = vec![0.0f32; FFT_SIZE];
        only_sentinel[0] = f32::from_bits(IR_SENTINEL);
        let empty_desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &only_sentinel);
        assert!(ConvolutionState::from_desc(&empty_desc).is_none());
    }

    #[test]
    fn spectrum_ring_delays_by_partition() {
        let mut ir = vec![0.0f32; 2 * FFT_SIZE];
        ir[FFT_SIZE + 2 * 4] = 1.0;

        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("2-partition convolution");

        let mut impulse = vec![0.0f32; BLOCK_SIZE];
        impulse[0] = 1.0;
        let zeros = vec![0.0f32; BLOCK_SIZE];
        let mut output = vec![0.0f32; BLOCK_SIZE];

        conv.process(&impulse, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        for (i, &sample) in output.iter().enumerate() {
            let n = (BLOCK_SIZE + i) as f32;
            let expected =
                2.0 * (2.0 * std::f32::consts::PI * 4.0 * n / FFT_SIZE as f32).cos() * IFFT_SCALE;
            assert!(
                (sample - expected).abs() < 1e-5,
                "delayed sample {i}: got {sample}, expected {expected}"
            );
        }

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));
    }

    #[test]
    fn unsupported_modes_output_silence_and_publish_completion() {
        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        let hr = XDspConnectWithMaximumStreamLimit(
            dsp_mem.as_mut_ptr().cast(),
            dsp_mem.len() as u32,
            1,
            4,
            2,
            &mut dsp,
        );
        assert_eq!(hr, S_OK);
        assert!(!dsp.is_null());

        for (kind, channels) in [(CONVOLUTION, 2), (2, 1)] {
            let desc = make_desc(kind, BLOCK_SIZE as u32, channels, &[]);
            let mut status_ptr = std::ptr::null();
            let mut stream = std::ptr::null_mut();
            assert_eq!(
                XDspActivate(dsp, &desc, &mut status_ptr, &mut stream),
                S_OK
            );
            assert!(!status_ptr.is_null());
            assert!(!stream.is_null());

            let samples = BLOCK_SIZE * channels as usize;
            let input = vec![1.0f32; samples];
            let mut output = vec![1.0f32; samples];
            let cmd = Command {
                gains: [1.0, 1.0],
                input: input.as_ptr(),
                output: output.as_mut_ptr(),
                reserved: 0,
            };
            let mut ticket = 0u32;
            assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
            assert_eq!(ticket, 1);
            assert!(output.iter().all(|&s| s == 0.0));

            // SAFETY: `status_ptr` points to the stream's live status block until deactivation.
            let status = unsafe { &*status_ptr };
            assert_eq!(status.submitted, 1);
            assert_eq!(status.completed, 1);
            assert_eq!(status.result, S_OK);

            assert_eq!(XDspDeactivate(stream), S_OK);
        }

        assert_eq!(XDspDisconnect(dsp), S_OK);
    }
}
