// Band power features on the GPU: the same numbers as
// bandFeatures(playResample(x, sr, pitch, maxLen), cfg, nTicks, pre) from dsp.ts,
// for many signals per dispatch.  One workgroup computes two frames with one
// complex 2048-point FFT (frame A in the real part, B in the imaginary part),
// resampling straight from the source audio.  Only the nfft = 2048 layouts
// (sub >= 3) are supported; anything else stays on the CPU workers.
import { checkSize, watchDevice } from "./gpuguard";
import { dimOf, filterbank, FeatureConfig, hopOf, nfftOf, nTicksFor, outLength, SR, winOf } from "./dsp";

export interface FeatJob { x: Float32Array; sr: number; pitch: number; maxLen?: number; nTicks?: number; pre: number }

const N = 2048, LOG = 11, NB = N / 2 + 1;
const JOB_U32 = 9;
// per dispatch: source samples and output values (floats)
const MAX_AUDIO = 1 << 23, MAX_OUT = 1 << 22;

const WGSL = /* wgsl */ `
struct Job { srcOff: u32, srcLen: u32, si: u32, fs: u32, nOut: u32, nFrames: u32, outOff: u32, off: u32, pairStart: u32 };
struct Params { nJobs: u32, nPairs: u32, bands: u32, hop: u32, scale: f32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read> audio: array<f32>;
@group(0) @binding(1) var<storage, read> jobs: array<Job>;
// window[N] | twiddles (cos, sin)[N/2] | per bin (b0, w0, b1, w1)[NB] | per band (lo, hi)
@group(0) @binding(2) var<storage, read> tab: array<f32>;
@group(0) @binding(3) var<storage, read_write> outp: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;

const N = ${N}u;
const LOG = ${LOG}u;
const NB = ${NB}u;
var<workgroup> z: array<vec2<f32>, ${N}>;

// full 64-bit product of two u32 as (lo, hi)
fn mul64(a: u32, b: u32) -> vec2<u32> {
  let a0 = a & 0xffffu; let a1 = a >> 16u; let b0 = b & 0xffffu; let b1 = b >> 16u;
  let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
  let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
  return vec2<u32>((p00 & 0xffffu) | (mid << 16u), p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u));
}

// sample p of the zero-padded, resampled signal (linear interpolation at q * step,
// step as 32.32 fixed point)
fn sampleAt(j: Job, p: u32) -> f32 {
  if (p < j.off) { return 0.0; }
  let q = p - j.off;
  if (q >= j.nOut) { return 0.0; }
  let m = mul64(q, j.fs);
  let i0 = q * j.si + m.y;
  let last = j.srcLen - 1u;
  if (i0 >= last) { return audio[j.srcOff + last]; }
  let frac = f32(m.x >> 8u) * (1.0 / 16777216.0);
  let a = audio[j.srcOff + i0];
  return a + (audio[j.srcOff + i0 + 1u] - a) * frac;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let pair = wg.x + wg.y * nw.x;
  if (pair >= P.nPairs) { return; }
  var lo = 0u;
  var hi = P.nJobs - 1u;
  while (lo < hi) {
    let mid = (lo + hi + 1u) / 2u;
    if (jobs[mid].pairStart <= pair) { lo = mid; } else { hi = mid - 1u; }
  }
  let j = jobs[lo];
  let f = (pair - j.pairStart) * 2u;
  let two = f + 1u < j.nFrames;
  let sA = f * P.hop + P.hop / 2u;
  let sB = sA + P.hop;
  for (var i = t; i < N; i += 256u) {
    let w = tab[i];
    var b = 0.0;
    if (two) { b = sampleAt(j, sB + i) * w; }
    z[reverseBits(i) >> (32u - LOG)] = vec2<f32>(sampleAt(j, sA + i) * w, b);
  }
  workgroupBarrier();
  for (var s = 1u; s <= LOG; s++) {
    let half = 1u << (s - 1u);
    for (var k = t; k < N / 2u; k += 256u) {
      let r = k & (half - 1u);
      let a = ((k >> (s - 1u)) << s) + r;
      let ti = N + 2u * (r << (LOG - s));
      let tw = vec2<f32>(tab[ti], tab[ti + 1u]);
      let zb = z[a + half];
      let x = vec2<f32>(zb.x * tw.x - zb.y * tw.y, zb.x * tw.y + zb.y * tw.x);
      let za = z[a];
      z[a + half] = za - x;
      z[a] = za + x;
    }
    workgroupBarrier();
  }
  let bank = 2u * N;
  let rng = bank + 4u * NB;
  for (var u = t; u < 2u * P.bands; u += 256u) {
    let which = u / P.bands;
    let b = f32(u % P.bands);
    if (which == 1u && !two) { continue; }
    var acc = 0.0;
    for (var k = u32(tab[rng + 2u * (u % P.bands)]); k <= u32(tab[rng + 2u * (u % P.bands) + 1u]); k++) {
      let zk = z[k];
      let zk2 = z[(N - k) % N];
      var pr: f32;
      if (which == 0u) {
        let ar = (zk.x + zk2.x) * 0.5; let ai = (zk.y - zk2.y) * 0.5; pr = ar * ar + ai * ai;
      } else {
        let br = (zk.y + zk2.y) * 0.5; let bi = (zk2.x - zk.x) * 0.5; pr = br * br + bi * bi;
      }
      let e = bank + 4u * k;
      var w = 0.0;
      if (tab[e] == b) { w = tab[e + 1u]; } else if (tab[e + 2u] == b) { w = tab[e + 3u]; }
      acc += w * pr;
    }
    outp[j.outOff + (f + which) * P.bands + u % P.bands] = acc * P.scale;
  }
}
`;

export class GpuFeatures {
    private dev!: GPUDevice;
    private pipe!: GPUComputePipeline;
    private tabs = new Map<string, { buf: GPUBuffer; scale: number }>();
    private queue: Promise<unknown> = Promise.resolve();
    private guard!: ReturnType<typeof watchDevice>;
    get failed() { return this.guard.failed; }
    label = "";

    static supports(cfg: FeatureConfig) { return nfftOf(cfg) === N && winOf(cfg) === N && 2 * cfg.bands <= 4096; }

    static async create(): Promise<GpuFeatures | null> {
        try {
            if (typeof navigator === "undefined" || !("gpu" in navigator)) return null;
            const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
            if (!adapter) return null;
            const g = new GpuFeatures();
            const lim = adapter.limits;
            g.dev = await adapter.requestDevice({
                requiredLimits: {
                    maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
                    maxBufferSize: lim.maxBufferSize,
                    maxComputeWorkgroupsPerDimension: lim.maxComputeWorkgroupsPerDimension,
                },
            });
            g.guard = watchDevice(g.dev);
            const module = g.dev.createShaderModule({ code: WGSL });
            const info = await module.getCompilationInfo?.();
            const errs = info?.messages.filter((m) => m.type === "error") ?? [];
            if (errs.length) throw new Error(errs.map((m) => `WGSL ${m.lineNum}:${m.linePos} ${m.message}`).join("; "));
            g.dev.pushErrorScope("validation");
            g.pipe = g.dev.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main" } });
            const err = await g.dev.popErrorScope();
            if (err) throw new Error(err.message);
            return g;
        } catch (e) {
            console.warn("GPU features unavailable:", e);
            return null;
        }
    }

    private table(cfg: FeatureConfig) {
        const key = `${cfg.bands}|${cfg.fmin}|${cfg.fmax}`;
        let t = this.tabs.get(key);
        if (t) return t;
        const { b0, w0, b1, w1 } = filterbank(cfg);
        const tab = new Float32Array(2 * N + 4 * NB + 2 * cfg.bands);
        let s2 = 0;
        for (let i = 0; i < N; i++) { const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * (i + 1)) / (N + 1)); tab[i] = w; s2 += w * w; }
        for (let k = 0; k < N / 2; k++) { tab[N + 2 * k] = Math.cos((2 * Math.PI * k) / N); tab[N + 2 * k + 1] = -Math.sin((2 * Math.PI * k) / N); }
        const lo = new Array(cfg.bands).fill(NB), hi = new Array(cfg.bands).fill(-1);
        for (let k = 0; k < NB; k++) {
            tab[2 * N + 4 * k] = b0[k]; tab[2 * N + 4 * k + 1] = w0[k]; tab[2 * N + 4 * k + 2] = b1[k]; tab[2 * N + 4 * k + 3] = w1[k];
            for (const b of [b0[k], b1[k]]) if (b >= 0) { lo[b] = Math.min(lo[b], k); hi[b] = Math.max(hi[b], k); }
        }
        for (let b = 0; b < cfg.bands; b++) {
            // an empty band gets an empty range (lo > hi)
            tab[2 * N + 4 * NB + 2 * b] = hi[b] < 0 ? 1 : lo[b];
            tab[2 * N + 4 * NB + 2 * b + 1] = hi[b] < 0 ? 0 : hi[b];
        }
        const buf = this.dev.createBuffer({ size: tab.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        this.dev.queue.writeBuffer(buf, 0, tab);
        t = { buf, scale: 2 / (N * s2) };
        this.tabs.set(key, t);
        return t;
    }

    /** Features of every job (each nTicks * sub * bands floats). */
    run(jobs: FeatJob[], cfg: FeatureConfig, onProgress?: (done: number) => void): Promise<Float32Array[]> {
        const p = this.queue.then(() => this.runAll(jobs, cfg, onProgress));
        this.queue = p.catch(() => undefined);
        return p;
    }

    private async runAll(jobs: FeatJob[], cfg: FeatureConfig, onProgress?: (done: number) => void) {
        if (!GpuFeatures.supports(cfg)) throw new Error("GPU features need a 2048-point FFT (sub >= 3)");
        const dim = dimOf(cfg);
        const plan = jobs.map((jb) => {
            const step = (jb.pitch * jb.sr) / SR;
            const exact = Math.abs(step - 1) < 1e-9;
            let nOut = outLength(jb.x.length, jb.sr, jb.pitch);
            if (jb.maxLen !== undefined) nOut = Math.min(nOut, jb.maxLen);
            const nTicks = jb.nTicks ?? nTicksFor(nOut, cfg.tick) + jb.pre;
            // only the source samples the output reads are uploaded
            const srcLen = nOut ? Math.min(jb.x.length, exact ? nOut : Math.floor((nOut - 1) * step) + 2) : 0;
            const si = exact ? 1 : Math.floor(step);
            const fs = exact ? 0 : Math.min(0xffffffff, Math.round((step - si) * 2 ** 32));
            return { jb, nOut, nTicks, srcLen, si, fs };
        });
        const out: Float32Array[] = new Array(jobs.length);
        let i = 0, done = 0;
        while (i < plan.length) {
            let a = 0, o = 0, e = i;
            while (e < plan.length && (e === i || (a + plan[e].srcLen <= MAX_AUDIO && o + plan[e].nTicks * dim <= MAX_OUT))) {
                a += plan[e].srcLen; o += plan[e].nTicks * dim; e++;
            }
            const res = await this.batch(plan.slice(i, e), cfg, a, o);
            res.forEach((r, k) => { out[i + k] = r; });
            done += e - i;
            onProgress?.(done);
            i = e;
        }
        return out;
    }

    private async batch(plan: { jb: FeatJob; nOut: number; nTicks: number; srcLen: number; si: number; fs: number }[], cfg: FeatureConfig, nAudio: number, nOutF: number) {
        const dev = this.dev, dim = dimOf(cfg), hop = hopOf(cfg);
        const audio = new Float32Array(Math.max(4, nAudio));
        const jobs = new Uint32Array(plan.length * JOB_U32);
        let a = 0, o = 0, pairs = 0;
        plan.forEach((p, k) => {
            audio.set(p.jb.x.subarray(0, p.srcLen), a);
            const nFrames = p.nTicks * cfg.sub;
            jobs.set([a, p.srcLen, p.si, p.fs, p.nOut, nFrames, o, winOf(cfg) / 2 + p.jb.pre * cfg.tick, pairs], k * JOB_U32);
            a += p.srcLen; o += p.nTicks * dim; pairs += Math.ceil(nFrames / 2);
        });
        const outs = plan.map((p, k) => ({ off: jobs[k * JOB_U32 + 6], len: p.nTicks * dim }));
        if (!pairs) return outs.map((x) => new Float32Array(x.len));
        const { buf: tab, scale } = this.table(cfg);
        const mk = (data: ArrayBufferView) => {
            checkSize(dev, data.byteLength);
            const b = dev.createBuffer({ size: Math.max(16, Math.ceil(data.byteLength / 4) * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
            dev.queue.writeBuffer(b, 0, data as BufferSource);
            return b;
        };
        const bAudio = mk(audio), bJobs = mk(jobs);
        const outBytes = Math.max(16, nOutF * 4);
        checkSize(dev, outBytes);
        const bOut = dev.createBuffer({ size: outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const bRead = dev.createBuffer({ size: outBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const params = new ArrayBuffer(32), pu = new Uint32Array(params), pf = new Float32Array(params);
        pu[0] = plan.length; pu[1] = pairs; pu[2] = cfg.bands; pu[3] = hop; pf[4] = scale;
        const bParams = dev.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        dev.queue.writeBuffer(bParams, 0, params);
        const bind = dev.createBindGroup({
            layout: this.pipe.getBindGroupLayout(0),
            entries: [bAudio, bJobs, tab, bOut, bParams].map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
        const enc = dev.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(this.pipe);
        pass.setBindGroup(0, bind);
        const gx = Math.min(pairs, 32768);
        pass.dispatchWorkgroups(gx, Math.ceil(pairs / gx));
        pass.end();
        enc.copyBufferToBuffer(bOut, 0, bRead, 0, outBytes);
        dev.queue.submit([enc.finish()]);
        await this.mapRead(bRead);
        const all = new Float32Array(bRead.getMappedRange().slice(0));
        bRead.unmap();
        for (const b of [bAudio, bJobs, bOut, bRead, bParams]) b.destroy();
        return outs.map((x) => all.slice(x.off, x.off + x.len));
    }

    /** mapAsync with empty submits so Firefox notices the finished work sooner (see engine.ts). */
    private async mapRead(buf: GPUBuffer) {
        let done = false;
        const p = buf.mapAsync(GPUMapMode.READ).finally(() => { done = true; });
        const nudge = () => {
            if (done) return;
            this.dev.queue.submit([this.dev.createCommandEncoder().finish()]);
            setTimeout(nudge, 1);
        };
        setTimeout(nudge, 0);
        try { await p; } finally { this.guard.check(); }
    }

    destroy() { this.tabs.forEach((t) => t.buf.destroy()); this.tabs.clear(); this.dev.destroy(); }
}
