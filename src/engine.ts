// Compute engine for the planner: WebGPU kernels with an identical CPU fallback.
//
// Resident data: target Yc (R x D, quarter power), the model M (R x D power,
// re-uploaded when it changes), template head power (K x W x D), prefilter
// vectors (K x P) and an arena of full-length template features.
//
// Kernels
//   prefilter : score[s][k] = pre[k] . rv[s]
//   coarse    : value / committed stop of starting template k at tick t with
//               gain g, over the horizon rows (head power, rows-limited)
//   rowLoss   : sum_d loss(M[mRow+r] + amp * F[fRow+r]) for packed items/amps
//
// loss(m, y) = e^2 * (over if e > 0 else 1), e = max(m, 0)^(1/4) - y

import { t } from "./i18n";
import { yieldIfDue } from "./util";
import { checkSize, watchDevice } from "./gpuguard";

export interface CoarseItem { t: number; k: number; rows: number; maxCommit: number; cap: number }
/** fused candidate search: per tick the N best prefilter templates, each with its best coarse gain */
export interface CandResult { k: Int32Array; val: Float32Array; gain: Uint32Array; commit: Uint32Array }
export interface RowItem { fRow: number; mRow: number; nRows: number; ampOff: number; nAmps: number; outOff: number }
export interface CoarseParams { H: number; over: number; playCost: number; stopCost: number }

export interface Engine {
    readonly kind: "webgpu" | "cpu" | "hybrid";
    readonly label: string;
    /** planner batch sizes suited to this engine (stale ticks / fine-valued ticks per call) */
    batchHint?: { batch: number; fineBatch: number };
    /** what the engine decided while running (e.g. which GPU kernel it kept) */
    readonly note?: string;
    init(Yc: Float32Array, R: number, D: number, headPow: Float32Array, K: number, W: number, pre: Float32Array, P: number): Promise<void>;
    setM(M: Float32Array): void;
    prefilter(rv: Float32Array, S: number): Promise<Float32Array>;
    coarse(items: CoarseItem[], gains: Float32Array, p: CoarseParams): Promise<{ val: Float32Array; commit: Uint32Array }>;
    /** Store full features (nRows x D power); returns the arena row of row 0. */
    putFeats(rows: Float32Array): number;
    rowLoss(items: RowItem[], amps: Float32Array, outLen: number, over: number): Promise<Float32Array>;
    /** Template metadata for the fused search: natural length, group index, volume cap. */
    setTemplates?(nat: Int32Array, gi: Int32Array, caps: Float32Array, nGroups: number): void;
    /** Fused prefilter + top-N + coarse scoring (+ best gain) for ticks; alias = per (tick, group) [lim or -1, clean].
     * Resolves to null when the engine prefers the step-by-step path. */
    candidates?(ticks: Int32Array, rv: Float32Array, alias: Int32Array, N: number, gains: Float32Array, p: CoarseParams & { T: number }): Promise<CandResult | null>;
    destroy(): void;
    /** the GPU behind it is lost or reported an error (a new engine is needed) */
    readonly failed?: boolean;
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------

function loss(m: number, y: number, over: number): number {
    const e = Math.sqrt(Math.sqrt(m > 0 ? m : 0)) - y;
    return e > 0 ? e * e * over : e * e;
}

/** The CPU engine computes synchronously, so the planner's awaits alone never let the page
 * paint or take input (a call can take seconds on a large dictionary): pause now and then. */
const pause = () => yieldIfDue() ?? Promise.resolve();

export class CpuEngine implements Engine {
    readonly kind = "cpu" as const;
    readonly label = "CPU (JavaScript)";
    private Yc!: Float32Array; private M!: Float32Array; private head!: Float32Array; private pre!: Float32Array;
    private R = 0; private D = 0; private K = 0; private W = 0; private P = 0;
    private arena = new Float32Array(0); private arenaRows = 0;

    async init(Yc: Float32Array, R: number, D: number, headPow: Float32Array, K: number, W: number, pre: Float32Array, P: number) {
        Object.assign(this, { Yc, R, D, head: headPow, K, W, pre, P });
        this.M = new Float32Array(R * D);
        this.arena = new Float32Array(0); this.arenaRows = 0;
    }
    setM(M: Float32Array) { this.M = M; }

    async prefilter(rv: Float32Array, S: number) {
        const { K, P, pre } = this;
        const out = new Float32Array(S * K);
        for (let s = 0; s < S; s++) {
            await pause();
            for (let k = 0; k < K; k++) {
                let acc = 0;
                const a = k * P, b = s * P;
                for (let p = 0; p < P; p++) acc += pre[a + p] * rv[b + p];
                out[s * K + k] = acc;
            }
        }
        return out;
    }

    async coarse(items: CoarseItem[], gains: Float32Array, p: CoarseParams) {
        // M as of this call: the planner updates it in place while a call can be paused
        const G = gains.length, { D, R, W, Yc, head } = this, M = this.M.slice();
        const val = new Float32Array(items.length * G), commit = new Uint32Array(items.length * G);
        const cum = new Float64Array(p.H);
        // per-element base loss of each row, shared by all items / gains of a tick
        const l0 = new Map<number, Float64Array>();
        const base = (t: number) => {
            let v = l0.get(t);
            if (!v) {
                v = new Float64Array(Math.min(p.H, R - t) * D);
                for (let i = 0; i < v.length; i++) v[i] = loss(M[t * D + i], Yc[t * D + i], p.over);
                l0.set(t, v);
            }
            return v;
        };
        for (let i = 0; i < items.length; i++) {
            await pause();
            const it = items[i];
            const w = Math.min(p.H, R - it.t), b0 = base(it.t), live = Math.min(w, it.rows);
            for (let g = 0; g < G; g++) {
                const A = (it.cap * gains[g]) ** 2;
                let acc = 0;
                for (let r = 0; r < w; r++) {
                    if (r < live) {                    // rows past the voice's end add nothing
                        let rd = 0;
                        const mo = (it.t + r) * D, ho = (it.k * W + r) * D, bo = r * D;
                        for (let d = 0; d < D; d++) rd += b0[bo + d] - loss(M[mo + d] + A * head[ho + d], Yc[mo + d], p.over);
                        acc += rd;
                    }
                    cum[r] = acc;
                }
                const mc = Math.min(it.maxCommit, w - 1);
                let best = -Infinity, bc = 0;
                for (let c = 1; c <= mc; c++) if (cum[c] > best) { best = cum[c]; bc = c; }
                const pref = best - p.stopCost;
                if (pref > acc) { val[i * G + g] = pref - p.playCost; commit[i * G + g] = bc; }
                else { val[i * G + g] = acc - p.playCost; commit[i * G + g] = 0; }
            }
        }
        return { val, commit };
    }

    putFeats(rows: Float32Array) {
        const n = rows.length / this.D;
        const need = (this.arenaRows + n) * this.D;
        if (need > this.arena.length) {
            const grown = new Float32Array(Math.max(need, this.arena.length * 2, 1 << 20));
            grown.set(this.arena.subarray(0, this.arenaRows * this.D));
            this.arena = grown;
        }
        this.arena.set(rows, this.arenaRows * this.D);
        const at = this.arenaRows;
        this.arenaRows += n;
        return at;
    }

    async rowLoss(items: RowItem[], amps: Float32Array, outLen: number, over: number) {
        const { D, Yc, arena } = this, M = this.M.slice();          // M as of this call (see coarse)
        const out = new Float32Array(outLen);
        for (const it of items) {
            await pause();
            for (let a = 0; a < it.nAmps; a++) {
                const A = amps[it.ampOff + a];
                for (let r = 0; r < it.nRows; r++) {
                    const mo = (it.mRow + r) * D, fo = (it.fRow + r) * D;
                    let s = 0;
                    for (let d = 0; d < D; d++) s += loss(M[mo + d] + A * arena[fo + d], Yc[mo + d], over);
                    out[it.outOff + a * it.nRows + r] = s;
                }
            }
        }
        return out;
    }
    destroy() {}
}

// ---------------------------------------------------------------------------
// WebGPU
// ---------------------------------------------------------------------------

const WG = 64;
const MAX_H = 64;

const LOSS_WGSL = /* wgsl */ `
fn lossf(m: f32, y: f32, over: f32) -> f32 {
  // m^(1/4) as (m^-1/2)^-1/2: two reciprocal square roots instead of two square roots
  // (sqrt may be lowered to 1/inverseSqrt).  inverseSqrt is undefined at 0 (and
  // denormals may flush to 0): below 1e-30, m^(1/4) < 4e-8 is taken as 0.
  let e = select(0.0, inverseSqrt(inverseSqrt(m)), m > 1e-30) - y;
  return select(e * e, e * e * over, e > 0.0);
}
fn lin(wid: vec3<u32>, nwg: vec3<u32>, lid: vec3<u32>) -> u32 {
  return (wid.y * nwg.x + wid.x) * ${WG}u + lid.x;
}
`;

// scores (S x K) = rv (S x P) . pre (K x P)^T as a tiled product: a workgroup
// takes 64 templates x 8 ticks and walks P in chunks of 32 through workgroup
// memory (coalesced loads; every template row is read S/8 times, not S times).
const PRE_TK = 64, PRE_TS = 8, PRE_TP = 32;
const PREFILTER_WGSL = /* wgsl */ `
struct P { S: u32, K: u32, P: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> pre: array<f32>;
@group(0) @binding(1) var<storage, read> rv: array<f32>;
@group(0) @binding(2) var<storage, read_write> outv: array<f32>;
@group(0) @binding(3) var<uniform> prm: P;
var<workgroup> tk: array<f32, ${PRE_TK * (PRE_TP + 1)}>;
var<workgroup> ts: array<f32, ${PRE_TS * PRE_TP}>;
@compute @workgroup_size(${PRE_TK})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid3: vec3<u32>) {
  let lid = lid3.x;
  let k0 = wid.x * ${PRE_TK}u; let s0 = wid.y * ${PRE_TS}u;
${Array.from({ length: PRE_TS }, (_, i) => `  var a${i} = 0.0;`).join("\n")}
  for (var p0 = 0u; p0 < prm.P; p0 += ${PRE_TP}u) {
    for (var e = lid; e < ${PRE_TK * PRE_TP}u; e += ${PRE_TK}u) {
      let kk = e / ${PRE_TP}u; let pp = e % ${PRE_TP}u;
      let k = k0 + kk; let p = p0 + pp;
      tk[kk * ${PRE_TP + 1}u + pp] = select(0.0, pre[k * prm.P + p], k < prm.K && p < prm.P);
    }
    for (var e = lid; e < ${PRE_TS * PRE_TP}u; e += ${PRE_TK}u) {
      let ss = e / ${PRE_TP}u; let pp = e % ${PRE_TP}u;
      let s = s0 + ss; let p = p0 + pp;
      ts[e] = select(0.0, rv[s * prm.P + p], s < prm.S && p < prm.P);
    }
    workgroupBarrier();
    for (var pp = 0u; pp < ${PRE_TP}u; pp++) {
      let v = tk[lid * ${PRE_TP + 1}u + pp];
${Array.from({ length: PRE_TS }, (_, i) => `      a${i} += v * ts[${i * PRE_TP}u + pp];`).join("\n")}
    }
    workgroupBarrier();
  }
  let k = k0 + lid;
  if (k >= prm.K) { return; }
${Array.from({ length: PRE_TS }, (_, i) => `  if (s0 + ${i}u < prm.S) { outv[(s0 + ${i}u) * prm.K + k] = a${i}; }`).join("\n")}
}`;

const COARSE_WGSL = /* wgsl */ `
${LOSS_WGSL}
struct P { R: u32, D: u32, W: u32, H: u32, G: u32, n: u32, over: f32, playCost: f32, stopCost: f32, p0: u32, p1: u32, p2: u32 }
struct Item { t: u32, k: u32, rows: u32, maxCommit: u32 }
@group(0) @binding(0) var<storage, read> yc: array<f32>;
@group(0) @binding(1) var<storage, read> mm: array<f32>;
@group(0) @binding(2) var<storage, read> head: array<f32>;
@group(0) @binding(3) var<storage, read> items: array<Item>;
@group(0) @binding(4) var<storage, read> caps: array<f32>;
@group(0) @binding(5) var<storage, read> gains: array<f32>;
@group(0) @binding(6) var<storage, read_write> outv: array<f32>;
@group(0) @binding(7) var<uniform> prm: P;
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = lin(wid, nwg, lid);
  if (i >= prm.n * prm.G) { return; }
  let ii = i / prm.G; let g = i % prm.G;
  let it = items[ii];
  let w = min(prm.H, prm.R - it.t);
  let a = caps[ii] * gains[g];
  let A = a * a;
  var cum: array<f32, ${MAX_H}>;
  var acc = 0.0;
  for (var r = 0u; r < w; r++) {
    var rd = 0.0;
    let mo = (it.t + r) * prm.D;
    let ho = (it.k * prm.W + r) * prm.D;
    let live = r < it.rows;
    for (var d = 0u; d < prm.D; d++) {
      let m = mm[mo + d]; let y = yc[mo + d];
      let h = select(0.0, head[ho + d], live);
      rd += lossf(m, y, prm.over) - lossf(m + A * h, y, prm.over);
    }
    acc += rd; cum[r] = acc;
  }
  let mc = min(it.maxCommit, w - 1u);
  var best = -3.4e38; var bc = 0u;
  for (var c = 1u; c <= mc; c++) { if (cum[c] > best) { best = cum[c]; bc = c; } }
  let pref = best - prm.stopCost;
  if (mc >= 1u && pref > acc) { outv[2u * i] = pref - prm.playCost; outv[2u * i + 1u] = f32(bc); }
  else { outv[2u * i] = acc - prm.playCost; outv[2u * i + 1u] = 0.0; }
}`;

const ROWLOSS_WGSL = /* wgsl */ `
${LOSS_WGSL}
struct P { D: u32, nItems: u32, maxAmps: u32, maxRows: u32, over: f32, p0: u32, p1: u32, p2: u32 }
struct Item { fRow: u32, mRow: u32, nRows: u32, ampOff: u32, nAmps: u32, outOff: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<storage, read> yc: array<f32>;
@group(0) @binding(1) var<storage, read> mm: array<f32>;
@group(0) @binding(2) var<storage, read> arena: array<f32>;
@group(0) @binding(3) var<storage, read> items: array<Item>;
@group(0) @binding(4) var<storage, read> amps: array<f32>;
@group(0) @binding(5) var<storage, read_write> outv: array<f32>;
@group(0) @binding(6) var<uniform> prm: P;
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = lin(wid, nwg, lid);
  let per = prm.maxAmps * prm.maxRows;
  if (i >= prm.nItems * per) { return; }
  let ii = i / per; let rem = i % per; let a = rem / prm.maxRows; let r = rem % prm.maxRows;
  let it = items[ii];
  if (a >= it.nAmps || r >= it.nRows) { return; }
  let A = amps[it.ampOff + a];
  let mo = (it.mRow + r) * prm.D;
  let fo = (it.fRow + r) * prm.D;
  var s = 0.0;
  for (var d = 0u; d < prm.D; d++) { s += lossf(mm[mo + d] + A * arena[fo + d], yc[mo + d], prm.over); }
  outv[it.outOff + a * it.nRows + r] = s;
}`;

const TOPN_WGSL = /* wgsl */ `
struct P { S: u32, K: u32, N: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> scores: array<f32>;
@group(0) @binding(1) var<storage, read_write> cand: array<u32>;
@group(0) @binding(2) var<storage, read_write> counts: array<u32>;
@group(0) @binding(3) var<uniform> prm: P;
var<workgroup> hist: array<atomic<u32>, 256>;
var<workgroup> sh: array<u32, 4>;
var<workgroup> c1: atomic<u32>;
var<workgroup> c2: atomic<u32>;
fn key(f: f32) -> u32 {          // order-preserving float -> uint
  let b = bitcast<u32>(f);
  return select(b ^ 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid3: vec3<u32>) {
  let s = wid.x; let lid = lid3.x;
  let K = prm.K; let N = prm.N; let base = s * K;
  if (K <= N) {
    for (var i = lid; i < K; i += 256u) { cand[s * N + i] = i; }
    if (lid == 0u) { counts[s] = K; }
    return;
  }
  if (lid == 0u) { sh[0] = 0u; sh[1] = 0u; sh[2] = N; atomicStore(&c1, 0u); atomicStore(&c2, 0u); }
  workgroupBarrier();
  // radix select of the N-th largest key, 8 bits per pass
  for (var step = 0u; step < 4u; step++) {
    let shift = 24u - 8u * step;
    atomicStore(&hist[lid], 0u);
    workgroupBarrier();
    let prefix = sh[0]; let mask = sh[1];
    for (var i = lid; i < K; i += 256u) {
      let k = key(scores[base + i]);
      if ((k & mask) == prefix) { atomicAdd(&hist[(k >> shift) & 255u], 1u); }
    }
    workgroupBarrier();
    if (lid == 0u) {
      let need = sh[2];
      var cum = 0u; var d = 255u;
      loop {
        let h = atomicLoad(&hist[d]);
        if (cum + h >= need || d == 0u) { break; }
        cum += h; d -= 1u;
      }
      sh[2] = need - cum;
      sh[0] = prefix | (d << shift);
      sh[1] = mask | (255u << shift);
    }
    workgroupBarrier();
  }
  let thr = sh[0]; let needEq = sh[2]; let nGt = N - needEq;
  for (var i = lid; i < K; i += 256u) {
    let k = key(scores[base + i]);
    if (k > thr) { let j = atomicAdd(&c1, 1u); cand[s * N + j] = i; }
    else if (k == thr) { let e = atomicAdd(&c2, 1u); if (e < needEq) { cand[s * N + nGt + e] = i; } }
  }
  if (lid == 0u) { counts[s] = N; }
}`;

const MAX_G = 64;

// One thread per (tick, candidate, slice of GS gains): reads every element once,
// computes the base loss once and the loss of its gains from it, keeps per gain
// the running sum and the best committed-stop prefix, and writes (k, value, gain,
// commit) of its best gain; the slices of a candidate are merged on readback.
// The gains are unrolled into plain variables: per-gain arrays indexed in the
// inner loop end up in (slow) scratch memory on some GPUs.
function coarse2Wgsl(GS: number) {
    const each = (f: (g: number) => string) => Array.from({ length: GS }, (_, g) => f(g)).join("\n");
    return /* wgsl */ `
${LOSS_WGSL}
struct P { R: u32, D: u32, W: u32, H: u32, G: u32, S: u32, N: u32, Gu: u32, T: u32, over: f32, playCost: f32, stopCost: f32, split: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<storage, read> yc: array<f32>;
@group(0) @binding(1) var<storage, read> mm: array<f32>;
@group(0) @binding(2) var<storage, read> head: array<f32>;
@group(0) @binding(3) var<storage, read> cand: array<u32>;
@group(0) @binding(4) var<storage, read> counts: array<u32>;
// info = [ticks (S) | gain bits (G) | per (tick, group): lim or -1, clean]  (one buffer: the
// default limit is 8 storage buffers per stage)
@group(0) @binding(5) var<storage, read> info: array<i32>;
@group(0) @binding(6) var<storage, read> tpl: array<vec4<u32>>;     // nat, gi, cap bits, 0
@group(0) @binding(7) var<storage, read_write> outv: array<f32>;
@group(0) @binding(8) var<uniform> prm: P;
fn gainPow(g: u32, cap: f32) -> f32 {
  if (g >= prm.G) { return 0.0; }
  let a = cap * bitcast<f32>(info[prm.S + g]);
  return a * a;
}
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let id = lin(wid, nwg, lid);
  if (id >= prm.S * prm.N * prm.split) { return; }
  let sj = id / prm.split; let g0 = (id % prm.split) * ${GS}u;
  let s = sj / prm.N; let j = sj % prm.N;
  if (j >= counts[s]) { outv[4u * id] = -1.0; return; }
  let k = cand[sj];
  let t = u32(info[s]);
  let tp = tpl[k];
  let nat = tp.x;
  let ao = prm.S + prm.G + 2u * (s * prm.Gu + tp.y);
  let lim = info[ao];
  let clean = info[ao + 1u];
  var natTicks = min(nat, prm.T - t);
  var rows = nat + 2u;
  if (lim >= 0 && u32(lim) < nat) { rows = u32(lim) + 1u; natTicks = min(natTicks, u32(lim)); }
  if (t + nat > prm.T) { rows = min(rows, prm.T - t + 1u); }
  let maxCommit = select(0u, max(natTicks, 1u) - 1u, clean != 0);
  let w = min(prm.H, prm.R - t);
  let mc = min(maxCommit, w - 1u);
  let cap = bitcast<f32>(tp.z);
  let over = prm.over;
${each((g) => `  let A${g} = gainPow(g0 + ${g}u, cap); var acc${g} = 0.0; var best${g} = -3.4e38; var bc${g} = 0u;`)}
  let live = min(w, rows);
  for (var r = 0u; r < w; r++) {
    if (r < live) {
${each((g) => `      var rd${g} = 0.0;`)}
      let mo = (t + r) * prm.D;
      let ho = (k * prm.W + r) * prm.D;
      for (var d = 0u; d < prm.D; d++) {
        let m = mm[mo + d]; let y = yc[mo + d]; let h = head[ho + d];
        let l0 = lossf(m, y, over);
${each((g) => `        rd${g} += l0 - lossf(m + A${g} * h, y, over);`)}
      }
${each((g) => `      acc${g} += rd${g};`)}
    }
    if (r >= 1u && r <= mc) {
${each((g) => `      if (acc${g} > best${g}) { best${g} = acc${g}; bc${g} = r; }`)}
    }
  }
  var bv = -3.4e38; var bg = 0u; var bcm = 0u;
${each((g) => `  if (g0 + ${g}u < prm.G) {
    var v = acc${g} - prm.playCost; var cm = 0u;
    if (mc >= 1u && best${g} - prm.stopCost > acc${g}) { v = best${g} - prm.stopCost - prm.playCost; cm = bc${g}; }
    if (v > bv) { bv = v; bg = g0 + ${g}u; bcm = cm; }
  }`)}
  outv[4u * id] = f32(k);
  outv[4u * id + 1u] = bv;
  outv[4u * id + 2u] = f32(bg);
  outv[4u * id + 3u] = f32(bcm);
}`;
}

// Same result as coarse2Wgsl, with LANES threads per (tick, candidate), each
// summing every LANES-th feature dimension (adjacent threads read adjacent
// floats); per row the lanes' partial sums meet in workgroup memory and lane 0
// keeps the running sums and best stop prefixes of all G gains.  More threads
// in flight, for GPUs that are latency- rather than math-bound.
const LANES = 8;
function coarseLanesWgsl(G: number) {
    const each = (f: (g: number) => string) => Array.from({ length: G }, (_, g) => f(g)).join("\n");
    return /* wgsl */ `
${LOSS_WGSL}
struct P { R: u32, D: u32, W: u32, H: u32, G: u32, S: u32, N: u32, Gu: u32, T: u32, over: f32, playCost: f32, stopCost: f32, split: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<storage, read> yc: array<f32>;
@group(0) @binding(1) var<storage, read> mm: array<f32>;
@group(0) @binding(2) var<storage, read> head: array<f32>;
@group(0) @binding(3) var<storage, read> cand: array<u32>;
@group(0) @binding(4) var<storage, read> counts: array<u32>;
@group(0) @binding(5) var<storage, read> info: array<i32>;
@group(0) @binding(6) var<storage, read> tpl: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read_write> outv: array<f32>;
@group(0) @binding(8) var<uniform> prm: P;
var<workgroup> part: array<f32, ${WG * G}>;
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let id = lin(wid, nwg, lid);
  let lane = lid.x % ${LANES}u;
  let sj = id / ${LANES}u;
  let inRange = sj < prm.S * prm.N;
  var s = 0u; var j = 0u;
  if (inRange) { s = sj / prm.N; j = sj % prm.N; }
  let ok = inRange && j < counts[s];
  var k = 0u; var t = 0u; var w = 0u; var live = 0u; var mc = 0u; var cap = 0.0;
  if (ok) {
    k = cand[sj];
    t = u32(info[s]);
    let tp = tpl[k];
    let nat = tp.x;
    let ao = prm.S + prm.G + 2u * (s * prm.Gu + tp.y);
    let lim = info[ao];
    let clean = info[ao + 1u];
    var natTicks = min(nat, prm.T - t);
    var rows = nat + 2u;
    if (lim >= 0 && u32(lim) < nat) { rows = u32(lim) + 1u; natTicks = min(natTicks, u32(lim)); }
    if (t + nat > prm.T) { rows = min(rows, prm.T - t + 1u); }
    let maxCommit = select(0u, max(natTicks, 1u) - 1u, clean != 0);
    w = min(prm.H, prm.R - t);
    mc = min(maxCommit, w - 1u);
    live = min(w, rows);
    cap = bitcast<f32>(tp.z);
  }
  let over = prm.over;
${each((g) => `  let a${g} = cap * bitcast<f32>(info[prm.S + ${g}u]); let A${g} = a${g} * a${g}; var acc${g} = 0.0; var best${g} = -3.4e38; var bc${g} = 0u;`)}
  let base = (lid.x - lane) * ${G}u;
  for (var r = 0u; r < prm.H; r++) {
${each((g) => `    var rd${g} = 0.0;`)}
    if (r < live) {
      let mo = (t + r) * prm.D;
      let ho = (k * prm.W + r) * prm.D;
      for (var d = lane; d < prm.D; d += ${LANES}u) {
        let m = mm[mo + d]; let y = yc[mo + d]; let h = head[ho + d];
        let l0 = lossf(m, y, over);
${each((g) => `        rd${g} += l0 - lossf(m + A${g} * h, y, over);`)}
      }
    }
${each((g) => `    part[lid.x * ${G}u + ${g}u] = rd${g};`)}
    workgroupBarrier();
    if (lane == 0u && r < w) {
      for (var q = 0u; q < ${LANES}u; q++) {
${each((g) => `        acc${g} += part[base + q * ${G}u + ${g}u];`)}
      }
      if (r >= 1u && r <= mc) {
${each((g) => `        if (acc${g} > best${g}) { best${g} = acc${g}; bc${g} = r; }`)}
      }
    }
    workgroupBarrier();
  }
  if (lane != 0u || !inRange) { return; }
  if (!ok) { outv[4u * sj] = -1.0; return; }
  var bv = -3.4e38; var bg = 0u; var bcm = 0u;
${each((g) => `  {
    var v = acc${g} - prm.playCost; var cm = 0u;
    if (mc >= 1u && best${g} - prm.stopCost > acc${g}) { v = best${g} - prm.stopCost - prm.playCost; cm = bc${g}; }
    if (v > bv) { bv = v; bg = ${g}u; bcm = cm; }
  }`)}
  outv[4u * sj] = f32(k);
  outv[4u * sj + 1u] = bv;
  outv[4u * sj + 2u] = f32(bg);
  outv[4u * sj + 3u] = f32(bcm);
}`;
}


export class GpuEngine implements Engine {
    readonly kind = "webgpu" as const;
    label = "WebGPU";
    private dev!: GPUDevice;
    private pipes!: { pre: GPUComputePipeline; coarse: GPUComputePipeline; row: GPUComputePipeline; topn: GPUComputePipeline };
    private coarse2 = new Map<string, GPUComputePipeline>();
    // the fused search has two equivalent scoring kernels; the first calls time both
    // (per tick, median of three after a warm-up call) and the faster one is kept
    kPick: "regs" | "lanes" | null = null;              // set to force a kernel (tests)
    private kTimes: Record<"regs" | "lanes", number[]> = { regs: [], lanes: [] };
    private pickNote = "";
    // GPU time per kernel of the fused search (timestamp queries, when the adapter has them)
    private ts: { set: GPUQuerySet; resolve: GPUBuffer } | null = null;
    private kMs = { pre: 0, topn: 0, score: 0, calls: 0 };
    get note() {
        const k = this.kMs, times = k.calls ? t(", 후보 탐색 GPU 시간: 사전 필터 {pre}s + 상위 N {topn}s + 점수 {score}s ({n}회)",
            { pre: (k.pre / 1000).toFixed(1), topn: (k.topn / 1000).toFixed(1), score: (k.score / 1000).toFixed(1), n: k.calls }) : "";
        return this.pickNote + times;
    }
    private mk!: (code: string) => GPUComputePipeline;
    private guard!: ReturnType<typeof watchDevice>;
    /** the device is lost or reported an error: make a new engine */
    get failed() { return this.guard.failed; }
    private tplBuf: GPUBuffer | null = null; private nGroups = 0;
    private yc!: GPUBuffer; private mm!: GPUBuffer; private head!: GPUBuffer; private pre!: GPUBuffer;
    private arena!: GPUBuffer; private arenaRows = 0; private arenaCap = 0;
    private R = 0; private D = 0; private K = 0; private W = 0; private P = 0;
    private mDirty: Float32Array | null = null;
    private scratch = new Map<string, GPUBuffer>();
    // Calls are not serialized: each one encodes and submits right away and the GPU
    // queue runs them back to back in call order.  GPU-side scratch buffers can be
    // shared (queue writes and dispatches are ordered), only the buffers mapped for
    // reading back are per call (a pool), so a call can be submitted while the
    // previous one is still being read back.
    private readPool: GPUBuffer[] = [];
    private takeRead(size: number): GPUBuffer {
        size = Math.max(16, Math.ceil(size / 4) * 4);
        let best = -1;
        this.readPool.forEach((b, i) => { if (b.size >= size && (best < 0 || b.size < this.readPool[best].size)) best = i; });
        if (best >= 0) return this.readPool.splice(best, 1)[0];
        return this.dev.createBuffer({ size: 1 << Math.ceil(Math.log2(size)), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    }
    private giveRead(b: GPUBuffer) {
        this.readPool.push(b);
        if (this.readPool.length > 8) { this.readPool.sort((x, y) => y.size - x.size); this.readPool.pop()!.destroy(); }
    }

    /** A reusable buffer of at least `size` bytes (grown by doubling). */
    private sbuf(name: string, size: number, usage: number): GPUBuffer {
        size = Math.max(16, Math.ceil(size / 4) * 4);
        let b = this.scratch.get(name);
        if (!b || b.size < size) {
            if (usage & GPUBufferUsage.STORAGE) checkSize(this.dev, size);
            b?.destroy();
            b = this.dev.createBuffer({ size: Math.max(size, (b?.size ?? 0) * 2), usage });
            this.scratch.set(name, b);
        }
        return b;
    }
    private upload(name: string, data: ArrayBufferView, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST): GPUBuffer {
        const b = this.sbuf(name, data.byteLength, usage);
        this.dev.queue.writeBuffer(b, 0, data.buffer, data.byteOffset, data.byteLength);
        return b;
    }
    /** mapAsync, nudging browsers that only notice finished GPU work on a timer:
     * Firefox polls the device every 100 ms unless something is submitted
     * (bugzilla 1870699), so submit empty command buffers while the map is
     * pending.  Harmless elsewhere (Chrome resolves maps right away). */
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

    static async create(): Promise<GpuEngine | null> {
        if (typeof navigator === "undefined" || !("gpu" in navigator)) return null;
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
        if (!adapter) return null;
        const e = new GpuEngine();
        const lim = adapter.limits;
        const tsOk = adapter.features.has("timestamp-query");
        e.dev = await adapter.requestDevice({
            requiredFeatures: tsOk ? ["timestamp-query"] : [],
            requiredLimits: {
                maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
                maxBufferSize: lim.maxBufferSize,
                maxComputeWorkgroupsPerDimension: lim.maxComputeWorkgroupsPerDimension,
            },
        });
        e.guard = watchDevice(e.dev);
        const info = (adapter as GPUAdapter & { info?: GPUAdapterInfo }).info;
        e.label = `WebGPU (${[info?.vendor, info?.architecture || info?.device].filter(Boolean).join(" ") || "GPU"})`;
        const mk = (code: string) => {
            const module = e.dev.createShaderModule({ code });
            void module.getCompilationInfo?.().then((ci) => ci.messages.filter((m) => m.type === "error")
                .forEach((m) => console.error(`WGSL ${m.lineNum}:${m.linePos} ${m.message}`)));
            e.dev.pushErrorScope("validation");
            const pipe = e.dev.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main" } });
            void e.dev.popErrorScope().then((err) => { if (err) console.error(`WebGPU pipeline error: ${err.message}`); });
            return pipe;
        };
        e.pipes = { pre: mk(PREFILTER_WGSL), coarse: mk(COARSE_WGSL), row: mk(ROWLOSS_WGSL), topn: mk(TOPN_WGSL) };
        e.mk = mk;
        if (tsOk) {
            e.ts = {
                set: e.dev.createQuerySet({ type: "timestamp", count: 6 }),
                resolve: e.dev.createBuffer({ size: 48, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
            };
        }
        return e;
    }

    private buf(data: ArrayBufferView | number, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST): GPUBuffer {
        const size = typeof data === "number" ? data : data.byteLength;
        if (usage & GPUBufferUsage.STORAGE) checkSize(this.dev, size);
        const b = this.dev.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage });
        if (typeof data !== "number") this.dev.queue.writeBuffer(b, 0, data.buffer, data.byteOffset, data.byteLength);
        return b;
    }

    async init(Yc: Float32Array, R: number, D: number, headPow: Float32Array, K: number, W: number, pre: Float32Array, P: number) {
        for (const b of [this.yc, this.mm, this.head, this.pre, this.arena]) b?.destroy();
        if (W > MAX_H) throw new Error(`horizon > ${MAX_H}`);
        Object.assign(this, { R, D, K, W, P });
        this.kMs = { pre: 0, topn: 0, score: 0, calls: 0 };      // per clip
        this.yc = this.buf(Yc);
        this.mm = this.buf(R * D * 4);
        this.head = this.buf(headPow);
        this.pre = this.buf(pre);
        this.arenaCap = 1 << 14;                       // rows, grows on demand
        this.arena = this.buf(this.arenaCap * D * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
        this.arenaRows = 0;
    }

    setM(M: Float32Array) { this.mDirty = M; }
    private flushM() {
        if (this.mDirty) { this.dev.queue.writeBuffer(this.mm, 0, this.mDirty.buffer, this.mDirty.byteOffset, this.mDirty.byteLength); this.mDirty = null; }
    }

    private dispatch(pass: GPUComputePassEncoder, threads: number) {
        const groups = Math.max(1, Math.ceil(threads / WG));
        const x = Math.min(groups, 65535), y = Math.ceil(groups / x);
        pass.dispatchWorkgroups(x, y);
    }

    private async run(pipe: GPUComputePipeline, entries: GPUBuffer[], threads: number | [number, number], out: GPUBuffer, outBytes: number): Promise<ArrayBuffer> {
        const bg = this.dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: entries.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
        const read = this.takeRead(outBytes);
        const enc = this.dev.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe);
        pass.setBindGroup(0, bg);
        if (typeof threads === "number") this.dispatch(pass, threads); else pass.dispatchWorkgroups(...threads);
        pass.end();
        enc.copyBufferToBuffer(out, 0, read, 0, Math.max(16, outBytes));
        this.dev.queue.submit([enc.finish()]);
        await this.mapRead(read);
        const res = read.getMappedRange(0, Math.max(16, Math.ceil(outBytes / 4) * 4)).slice(0, outBytes);
        read.unmap();
        this.giveRead(read);
        return res;
    }

    prefilter(rv: Float32Array, S: number) {
        return (async () => {
            const { K, P } = this;
            const rvb = this.upload("pre.rv", rv);
            const out = this.sbuf("pre.out", S * K * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
            const prm = this.upload("pre.prm", new Uint32Array([S, K, P, 0]), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
            return new Float32Array(await this.run(this.pipes.pre, [this.pre, rvb, out, prm], [Math.ceil(K / PRE_TK), Math.ceil(S / PRE_TS)], out, S * K * 4));
        })();
    }

    coarse(items: CoarseItem[], gains: Float32Array, p: CoarseParams) {
        return this.coarse0(items, gains, p);
    }
    private async coarse0(items: CoarseItem[], gains: Float32Array, p: CoarseParams) {
        if (p.H > MAX_H) throw new Error(`horizon > ${MAX_H}`);
        this.flushM();
        const n = items.length, G = gains.length;
        if (!n) return { val: new Float32Array(0), commit: new Uint32Array(0) };
        const it = new Uint32Array(n * 4), caps = new Float32Array(n);
        items.forEach((x, i) => { it.set([x.t, x.k, x.rows, x.maxCommit], i * 4); caps[i] = x.cap; });
        const itb = this.upload("c.items", it), capb = this.upload("c.caps", caps), gb = this.upload("c.gains", gains);
        const out = this.sbuf("c.out", n * G * 8, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
        const pr = new ArrayBuffer(48), u = new Uint32Array(pr), f = new Float32Array(pr);
        u.set([this.R, this.D, this.W, p.H, G, n]); f[6] = p.over; f[7] = p.playCost; f[8] = p.stopCost;
        const prm = this.upload("c.prm", new Uint8Array(pr), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
        const res = new Float32Array(await this.run(this.pipes.coarse, [this.yc, this.mm, this.head, itb, capb, gb, out, prm], n * G, out, n * G * 8));
        const val = new Float32Array(n * G), commit = new Uint32Array(n * G);
        for (let i = 0; i < n * G; i++) { val[i] = res[2 * i]; commit[i] = res[2 * i + 1]; }
        return { val, commit };
    }

    putFeats(rows: Float32Array) {
        const n = rows.length / this.D;
        if (this.arenaRows + n > this.arenaCap) {
            let cap = this.arenaCap;
            while (this.arenaRows + n > cap) cap *= 2;
            const grown = this.buf(cap * this.D * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
            const enc = this.dev.createCommandEncoder();
            enc.copyBufferToBuffer(this.arena, 0, grown, 0, this.arenaRows * this.D * 4);
            this.dev.queue.submit([enc.finish()]);
            this.arena.destroy();
            this.arena = grown; this.arenaCap = cap;
        }
        this.dev.queue.writeBuffer(this.arena, this.arenaRows * this.D * 4, rows.buffer, rows.byteOffset, rows.byteLength);
        const at = this.arenaRows;
        this.arenaRows += n;
        return at;
    }

    rowLoss(items: RowItem[], amps: Float32Array, outLen: number, over: number) {
        return this.rowLoss0(items, amps, outLen, over);
    }

    setTemplates(nat: Int32Array, gi: Int32Array, caps: Float32Array, nGroups: number) {
        const t = new Uint32Array(nat.length * 4), f = new Float32Array(t.buffer);
        for (let k = 0; k < nat.length; k++) { t[4 * k] = nat[k]; t[4 * k + 1] = gi[k]; f[4 * k + 2] = caps[k]; }
        this.tplBuf?.destroy();
        this.tplBuf = this.buf(t);
        this.nGroups = nGroups;
    }

    candidates(ticks: Int32Array, rv: Float32Array, alias: Int32Array, N: number, gains: Float32Array, p: CoarseParams & { T: number }) {
        return (async (): Promise<CandResult | null> => {
            if (!this.tplBuf) return null;
            if (p.H > MAX_H) throw new Error(`horizon > ${MAX_H}`);
            this.flushM();
            const S = ticks.length, K = this.K, G = gains.length;
            N = Math.min(N, K);
            const st = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, sto = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;
            const uni = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
            const meta = new Int32Array(S + G + alias.length);
            meta.set(ticks); new Float32Array(meta.buffer, S * 4, G).set(gains); meta.set(alias, S + G);
            const rvb = this.upload("f.rv", rv), mb = this.upload("f.meta", meta);
            const scores = this.sbuf("f.scores", S * K * 4, st | GPUBufferUsage.STORAGE);
            const cand = this.sbuf("f.cand", S * N * 4, st), counts = this.sbuf("f.counts", S * 4, st);
            if (G > MAX_G) throw new Error(`more than ${MAX_G} coarse gains`);
            const mode = G > 16 ? "regs" : this.kPick ?? (this.kTimes.regs.length <= this.kTimes.lanes.length ? "regs" : "lanes");
            // regs: at most 5 gains per thread, split evenly over the threads of a candidate;
            // lanes: LANES threads per candidate, all gains each
            const split = mode === "regs" ? Math.ceil(G / 5) : 1, GS = Math.ceil(G / split);
            const pkey = `${mode}${mode === "regs" ? GS : G}`;
            let pipe = this.coarse2.get(pkey);
            if (!pipe) { pipe = this.mk(mode === "regs" ? coarse2Wgsl(GS) : coarseLanesWgsl(G)); this.coarse2.set(pkey, pipe); }
            const tK = performance.now();
            const out = this.sbuf("f.out", S * N * split * 16, sto);
            const p1 = this.upload("f.p1", new Uint32Array([S, K, this.P, 0]), uni);
            const p2 = this.upload("f.p2", new Uint32Array([S, K, N, 0]), uni);
            const pr = new ArrayBuffer(64), u = new Uint32Array(pr), f = new Float32Array(pr);
            u.set([this.R, this.D, this.W, p.H, G, S, N, this.nGroups, p.T]); f[9] = p.over; f[10] = p.playCost; f[11] = p.stopCost; u[12] = split;
            const p3 = this.upload("f.p3", new Uint8Array(pr), uni);
            const bind = (pipe: GPUComputePipeline, bufs: GPUBuffer[]) => this.dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
            const enc = this.dev.createCommandEncoder();
            const ts = this.ts;
            // one pass per kernel when timing them, else a single pass
            let pass = enc.beginComputePass(ts ? { timestampWrites: { querySet: ts.set, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined);
            const next = (i: number) => { if (ts) { pass.end(); pass = enc.beginComputePass({ timestampWrites: { querySet: ts.set, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } }); } };
            pass.setPipeline(this.pipes.pre); pass.setBindGroup(0, bind(this.pipes.pre, [this.pre, rvb, scores, p1])); pass.dispatchWorkgroups(Math.ceil(K / PRE_TK), Math.ceil(S / PRE_TS));
            next(1);
            pass.setPipeline(this.pipes.topn); pass.setBindGroup(0, bind(this.pipes.topn, [scores, cand, counts, p2])); pass.dispatchWorkgroups(S);
            next(2);
            pass.setPipeline(pipe);
            pass.setBindGroup(0, bind(pipe, [this.yc, this.mm, this.head, cand, counts, mb, this.tplBuf, out, p3])); this.dispatch(pass, S * N * (mode === "regs" ? split : LANES));
            pass.end();
            // results and (when timing) the 6 timestamps come back in one buffer: one map, one round trip
            const bytes = S * N * split * 16, all = bytes + (ts ? 48 : 0);
            const read = this.takeRead(all);
            enc.copyBufferToBuffer(out, 0, read, 0, bytes);
            if (ts) { enc.resolveQuerySet(ts.set, 0, 6, ts.resolve, 0); enc.copyBufferToBuffer(ts.resolve, 0, read, bytes, 48); }
            this.dev.queue.submit([enc.finish()]);
            await this.mapRead(read);
            const mapped = read.getMappedRange(0, all).slice(0);
            read.unmap();
            this.giveRead(read);
            const res = new Float32Array(mapped, 0, bytes / 4);
            // kernel choice: GPU time of the scoring pass when timestamps exist (calls
            // overlap, so wall time includes waiting behind earlier calls)
            let scoreMs = performance.now() - tK;
            if (ts) {
                const q = new BigUint64Array(mapped, bytes, 6);
                const ms = (i: number) => (q[2 * i + 1] > q[2 * i] ? Number(q[2 * i + 1] - q[2 * i]) / 1e6 : 0);
                this.kMs.pre += ms(0); this.kMs.topn += ms(1); this.kMs.score += ms(2); this.kMs.calls++;
                scoreMs = ms(2);
            }
            if (!this.kPick && G <= 16) this.timeKernel(mode, scoreMs / S);
            const n = S * N, r: CandResult = { k: new Int32Array(n), val: new Float32Array(n), gain: new Uint32Array(n), commit: new Uint32Array(n) };
            for (let i = 0; i < n; i++) {
                let b = i * split;                                // best slice of this candidate
                for (let q = b + 1; q < (i + 1) * split; q++) if (res[4 * q + 1] > res[4 * b + 1]) b = q;
                r.k[i] = res[4 * b]; r.val[i] = res[4 * b + 1]; r.gain[i] = res[4 * b + 2]; r.commit[i] = res[4 * b + 3];
            }
            return r;
        })();
    }
    private timeKernel(mode: "regs" | "lanes", msPerTick: number) {
        const ts = this.kTimes[mode];
        ts.push(msPerTick);
        const { regs, lanes } = this.kTimes;
        if (regs.length < 4 || lanes.length < 4) return;              // first call of each = warm-up
        const med = (a: number[]) => a.slice(1).sort((x, y) => x - y)[1];
        const r = med(regs), l = med(lanes);
        this.kPick = l < r ? "lanes" : "regs";
        this.pickNote = t("후보 커널 {k} (틱당 regs {r} ms, lanes {l} ms)", { k: this.kPick, r: r.toFixed(2), l: l.toFixed(2) });
    }
    private async rowLoss0(items: RowItem[], amps: Float32Array, outLen: number, over: number) {
        this.flushM();
        if (!items.length) return new Float32Array(outLen);
        let maxAmps = 1, maxRows = 1;
        const it = new Uint32Array(items.length * 8);
        items.forEach((x, i) => {
            it.set([x.fRow, x.mRow, x.nRows, x.ampOff, x.nAmps, x.outOff, 0, 0], i * 8);
            maxAmps = Math.max(maxAmps, x.nAmps); maxRows = Math.max(maxRows, x.nRows);
        });
        const itb = this.upload("r.items", it), ab = this.upload("r.amps", amps);
        const out = this.sbuf("r.out", outLen * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
        const pr = new ArrayBuffer(32), u = new Uint32Array(pr), f = new Float32Array(pr);
        u.set([this.D, items.length, maxAmps, maxRows]); f[4] = over;
        const prm = this.upload("r.prm", new Uint8Array(pr), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
        const res = await this.run(this.pipes.row, [this.yc, this.mm, this.arena, itb, ab, out, prm], items.length * maxAmps * maxRows, out, outLen * 4);
        return new Float32Array(res);
    }

    destroy() {
        for (const b of [this.yc, this.mm, this.head, this.pre, this.arena, this.tplBuf, ...this.scratch.values(), ...this.readPool]) b?.destroy();
        this.scratch.clear(); this.readPool = [];
        this.dev?.destroy();
    }
}

// ---------------------------------------------------------------------------
// Hybrid: measure the GPU round trip and both throughputs once, then run every
// call where it is expected to finish first.  Some browsers deliver WebGPU
// results with a large fixed delay (tens of ms), which makes the many small
// calls of the planner faster on the CPU while big batches still win on the GPU.
// ---------------------------------------------------------------------------

export class HybridEngine implements Engine {
    readonly kind = "hybrid" as const;
    label = "WebGPU + CPU";
    batchHint = { batch: 16, fineBatch: 4 };
    get failed() { return this.gpu.failed; }
    private cal: { lat: number; gpuOp: number; cpuOp: number; cpuMac: number } | null = null;
    private K = 0; private P = 0; private D = 0; private R = 0;
    /** calls and wall time (ms) spent waiting for each device */
    stats = { gpu: 0, cpu: 0, gpuMs: 0, cpuMs: 0 };

    constructor(private gpu: GpuEngine, private cpu: CpuEngine) {}

    // GPU calls may overlap: gpuMs is the wall time with at least one of them in flight
    private gpuActive = 0; private gpuSince = 0;
    private async timed<T>(onGpu: boolean, f: () => Promise<T>): Promise<T> {
        const t0 = performance.now();
        if (onGpu && this.gpuActive++ === 0) this.gpuSince = t0;
        try { return await f(); }
        finally {
            const t1 = performance.now();
            if (!onGpu) this.stats.cpuMs += t1 - t0;
            else if (--this.gpuActive === 0) this.stats.gpuMs += t1 - this.gpuSince;
        }
    }

    async init(Yc: Float32Array, R: number, D: number, headPow: Float32Array, K: number, W: number, pre: Float32Array, P: number) {
        Object.assign(this, { K, P, D, R });
        await Promise.all([this.gpu.init(Yc, R, D, headPow, K, W, pre, P), this.cpu.init(Yc, R, D, headPow, K, W, pre, P)]);
        if (!this.cal) await this.calibrate(K, W);
    }

    private async calibrate(K: number, W: number) {
        let seed = 1;
        const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x80000000; };
        const T = Math.max(1, this.R - 2);
        const mk = (n: number) => Array.from({ length: n }, () => ({ t: Math.floor(rnd() * T), k: Math.floor(rnd() * K), rows: W, maxCommit: W - 1, cap: 1 }));
        const gains = Float32Array.from({ length: 10 }, (_, i) => 10 ** (-4 * i / 20));
        const p = { H: W, over: 2, playCost: 0, stopCost: 0 };
        const time = async (f: () => Promise<unknown>) => { const t0 = performance.now(); await f(); return performance.now() - t0; };
        const small = mk(1);
        await this.gpu.coarse(small, gains, p);                       // warm-up (pipeline compile)
        const lats: number[] = [];
        for (let i = 0; i < 4; i++) lats.push(await time(() => this.gpu.coarse(small, gains, p)));
        const lat = lats.sort((a, b) => a - b)[1];
        const big = mk(4096), opsBig = big.length * gains.length * W * this.D;
        const tg = await time(() => this.gpu.coarse(big, gains, p));
        const cpuItems = mk(48), opsCpu = cpuItems.length * gains.length * W * this.D;
        const tc = await time(() => this.cpu.coarse(cpuItems, gains, p));
        const rv = new Float32Array(this.P).fill(0.1);
        const tm = await time(() => this.cpu.prefilter(rv, 1));
        this.cal = { lat, gpuOp: Math.max(0, tg - lat) / opsBig, cpuOp: tc / opsCpu, cpuMac: tm / (this.K * this.P) };
        // batch sizes: low latency -> big GPU batches; high latency -> CPU-style small batches
        this.batchHint = lat < 8 ? { batch: 64, fineBatch: 16 } : lat < 30 ? { batch: 24, fineBatch: 6 } : { batch: 8, fineBatch: 2 };
        const gpuX = this.cal.cpuOp / Math.max(1e-12, this.cal.gpuOp);
        this.label = t("WebGPU + CPU 자동 (GPU 왕복 {lat} ms, 대량 계산 GPU {x}배 빠름, {gpu})", { lat: lat.toFixed(1), x: gpuX.toFixed(0), gpu: this.gpu.label });
    }

    /** true when the GPU is expected to finish `ops` loss-sized operations first */
    private useGpu(ops: number, perCpuOp: number): boolean {
        const c = this.cal!;
        const g = ops * perCpuOp > c.lat + ops * c.gpuOp;
        g ? this.stats.gpu++ : this.stats.cpu++;
        return g;
    }

    setM(M: Float32Array) { this.gpu.setM(M); this.cpu.setM(M); }

    setTemplates(nat: Int32Array, gi: Int32Array, caps: Float32Array, nGroups: number) { this.gpu.setTemplates(nat, gi, caps, nGroups); }
    get note() { return this.gpu.note; }

    candidates(ticks: Int32Array, rv: Float32Array, alias: Int32Array, N: number, gains: Float32Array, p: CoarseParams & { T: number }) {
        const ops = ticks.length * (this.K * this.P / 4 + Math.min(N, this.K) * gains.length * p.H * this.D);
        const g = this.useGpu(ops, this.cal!.cpuOp);
        if (!g) return Promise.resolve(null);
        return this.timed(true, () => this.gpu.candidates(ticks, rv, alias, N, gains, p));
    }

    prefilter(rv: Float32Array, S: number) {
        const g = this.useGpu(S * this.K * this.P / 4, this.cal!.cpuMac * 4);
        return this.timed(g, () => (g ? this.gpu.prefilter(rv, S) : this.cpu.prefilter(rv, S)));
    }
    coarse(items: CoarseItem[], gains: Float32Array, p: CoarseParams) {
        let ops = 0;
        for (const it of items) ops += Math.min(p.H, it.rows) * gains.length * this.D;
        const g = this.useGpu(ops, this.cal!.cpuOp);
        return this.timed(g, () => (g ? this.gpu.coarse(items, gains, p) : this.cpu.coarse(items, gains, p)));
    }
    putFeats(rows: Float32Array) {
        const a = this.gpu.putFeats(rows), b = this.cpu.putFeats(rows);
        if (a !== b) throw new Error("feature arenas out of sync");
        return a;
    }
    rowLoss(items: RowItem[], amps: Float32Array, outLen: number, over: number) {
        let ops = 0;
        for (const it of items) ops += it.nAmps * it.nRows * this.D;
        const g = this.useGpu(ops, this.cal!.cpuOp);
        return this.timed(g, () => (g ? this.gpu.rowLoss(items, amps, outLen, over) : this.cpu.rowLoss(items, amps, outLen, over)));
    }
    destroy() { this.gpu.destroy(); this.cpu.destroy(); }
}

export async function createEngine(preferGpu = true): Promise<Engine> {
    if (preferGpu) {
        try {
            const g = await GpuEngine.create();
            if (g) return new HybridEngine(g, new CpuEngine());
        } catch (e) {
            console.warn("WebGPU unavailable, falling back to CPU", e);
        }
    }
    return new CpuEngine();
}
