// Audio DSP shared by the main thread and the feature workers: Minecraft-style
// pitch resampling and per-tick mel band power features.
//
// Every signal is analysed on the game tick grid: one tick = SR / tps samples
// (20 TPS: 2205 at 44.1 kHz).  Each tick is split into `sub` frames (hop = tick/sub); each frame
// is a Hann-windowed FFT whose power is pooled into `bands` triangular mel
// bands (a partition of unity, so total power is preserved).  A signal becomes
// a (nTicks, sub*bands) array of *power* values.

export const SR = 44100;
export const TICK = 2205;  // samples per tick at the default 20 TPS
export const PRE = 1;      // leading pre-roll row (row = tick + 1)
export const Q = 0.25;     // compression exponent (power**Q)

export interface FeatureConfig {
    /** samples per game tick (SR / tps) */
    tick: number;
    sub: number;
    bands: number;
    fmin: number;
    fmax: number;
    minWin: number;
}

/** Ticks per second whose tick is a whole number of samples (and splits into `sub` frames). */
export function tpsError(tps: number, sub = 1): string | null {
    if (!Number.isInteger(tps) || tps < 1 || SR % tps) return `TPS must divide ${SR} (20, 25, 30, 50, 60, 100, ...)`;
    if ((SR / tps) % sub) return `sub (${sub}) must divide the ${SR / tps} samples of a tick at ${tps} TPS`;
    return null;
}

export function featureConfig(sub = 3, bands = 64, tps = 20): FeatureConfig {
    const err = tpsError(tps, sub);
    if (err) throw new Error(err);
    return { tick: SR / tps, sub, bands, fmin: 30, fmax: 20000, minWin: 2048 };
}

export const hopOf = (c: FeatureConfig) => c.tick / c.sub;
export const winOf = (c: FeatureConfig) => Math.max(c.minWin, 2 * hopOf(c));
export const nfftOf = (c: FeatureConfig) => 1 << Math.ceil(Math.log2(winOf(c)));
export const dimOf = (c: FeatureConfig) => c.sub * c.bands;

export function nTicksFor(nSamples: number, tick = TICK): number {
    return Math.max(1, Math.ceil(nSamples / tick));
}

/** What OpenAL does to a voice: read the source at step pitch*srcSr/SR with
 * linear interpolation (speed and pitch change together). */
export function playResample(x: Float32Array, srcSr: number, pitch: number, maxLen?: number): Float32Array {
    const step = (pitch * srcSr) / SR;
    if (Math.abs(step - 1) < 1e-9) return maxLen !== undefined ? x.subarray(0, Math.min(maxLen, x.length)) : x;
    let nOut = x.length ? Math.floor((x.length - 1) / step) + 1 : 0;
    if (maxLen !== undefined) nOut = Math.min(nOut, maxLen);
    const y = new Float32Array(nOut);
    const last = x.length - 1;
    for (let i = 0; i < nOut; i++) {
        const pos = i * step;
        const i0 = Math.floor(pos);
        if (i0 >= last) { y[i] = x[last]; continue; }
        const f = pos - i0;
        y[i] = x[i0] + (x[i0 + 1] - x[i0]) * f;
    }
    return y;
}

export function outLength(nSrc: number, srcSr: number, pitch: number): number {
    const step = (pitch * srcSr) / SR;
    if (Math.abs(step - 1) < 1e-9) return nSrc;
    return nSrc ? Math.floor((nSrc - 1) / step) + 1 : 0;
}

// ---------------------------------------------------------------------------
// FFT (iterative radix-2, complex, in place), with a two-real-frames-per-call trick
// ---------------------------------------------------------------------------

interface FFTPlan { n: number; rev: Uint32Array; cos: Float64Array; sin: Float64Array }
const PLANS = new Map<number, FFTPlan>();

function plan(n: number): FFTPlan {
    let p = PLANS.get(n);
    if (p) return p;
    const bits = Math.log2(n);
    const rev = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
        let r = 0;
        for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
        rev[i] = r;
    }
    const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2);
    for (let k = 0; k < n / 2; k++) {
        cos[k] = Math.cos((2 * Math.PI * k) / n);
        sin[k] = -Math.sin((2 * Math.PI * k) / n);
    }
    p = { n, rev, cos, sin };
    PLANS.set(n, p);
    return p;
}

export function fft(re: Float64Array, im: Float64Array): void {
    const n = re.length;
    const { rev, cos, sin } = plan(n);
    for (let i = 0; i < n; i++) {
        const j = rev[i];
        if (j > i) {
            let t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (let size = 2; size <= n; size <<= 1) {
        const half = size >> 1, step = n / size;
        for (let start = 0; start < n; start += size) {
            for (let k = 0; k < half; k++) {
                const wr = cos[k * step], wi = sin[k * step];
                const a = start + k, b = a + half;
                const xr = re[b] * wr - im[b] * wi;
                const xi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - xr; im[b] = im[a] - xi;
                re[a] += xr; im[a] += xi;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// mel filterbank as per-bin (band, weight) pairs (each bin feeds <= 2 bands)
// ---------------------------------------------------------------------------

interface Bank { b0: Int32Array; w0: Float32Array; b1: Int32Array; w1: Float32Array }
const BANKS = new Map<string, Bank>();

const hzToMel = (f: number) => 2595 * Math.log10(1 + f / 700);
const melToHz = (m: number) => 700 * (10 ** (m / 2595) - 1);

export function filterbank(c: FeatureConfig): Bank {
    const n = nfftOf(c);
    const key = `${n}|${c.bands}|${c.fmin}|${c.fmax}`;
    const hit = BANKS.get(key);
    if (hit) return hit;
    const nb = n / 2 + 1;
    const freqs = new Float64Array(nb);
    for (let i = 0; i < nb; i++) freqs[i] = (i * SR) / n;
    const m0 = hzToMel(c.fmin), m1 = hzToMel(c.fmax);
    const centers = new Float64Array(c.bands);
    for (let b = 0; b < c.bands; b++) centers[b] = melToHz(c.bands === 1 ? m0 : m0 + ((m1 - m0) * b) / (c.bands - 1));
    const b0 = new Int32Array(nb).fill(-1), b1 = new Int32Array(nb).fill(-1);
    const w0 = new Float32Array(nb), w1 = new Float32Array(nb);
    const put = (i: number, b: number, w: number) => {
        if (w === 0) return;
        if (b0[i] < 0) { b0[i] = b; w0[i] = w; }
        else if (b1[i] < 0) { b1[i] = b; w1[i] = w; }
        else throw new Error("filterbank: more than two bands per bin");
    };
    for (let b = 0; b < c.bands; b++) {
        const cc = centers[b];
        for (let i = 0; i < nb; i++) {
            const f = freqs[i];
            let w = 0;
            if (b > 0) { const lo = centers[b - 1]; if (f >= lo && f <= cc) w = (f - lo) / (cc - lo); }
            else if (f <= cc) w = 1;
            if (b < c.bands - 1) { const hi = centers[b + 1]; if (f > cc && f < hi) w = (hi - f) / (hi - cc); }
            else if (f > cc) w = 1;
            put(i, b, w);
        }
    }
    const bank = { b0, w0, b1, w1 };
    BANKS.set(key, bank);
    return bank;
}

const WINDOWS = new Map<string, { w: Float64Array; scale: number }>();
function windowOf(c: FeatureConfig) {
    const win = winOf(c), n = nfftOf(c), key = `${win}|${n}`;
    let r = WINDOWS.get(key);
    if (!r) {
        // Hann window of win + 2 points without its two zero ends
        const w = new Float64Array(win);
        let s2 = 0;
        for (let i = 0; i < win; i++) { w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * (i + 1)) / (win + 1)); s2 += w[i] * w[i]; }
        // band power == mean-square power of the signal (one-sided spectrum -> x2)
        r = { w, scale: 2 / (n * s2) };
        WINDOWS.set(key, r);
    }
    return r;
}

/** Power features of x: Float32Array (nTicks * sub * bands), row-major.
 * x starts at tick `pre` of the returned grid; frame j of row r is centred at
 * sample (r - pre)*tick + j*hop + hop/2. */
export function bandFeatures(x: Float32Array, c: FeatureConfig, nTicks?: number, pre = 0): Float32Array {
    if (nTicks === undefined) nTicks = nTicksFor(x.length, c.tick) + pre;
    const hop = hopOf(c), win = winOf(c), n = nfftOf(c), dim = dimOf(c);
    const nFrames = nTicks * c.sub;
    const half = win >> 1;
    const off = half + pre * c.tick;             // x[0] sits at xp[off]
    const { w, scale } = windowOf(c);
    const { b0, w0, b1, w1 } = filterbank(c);
    const nb = n / 2 + 1;
    const out = new Float32Array(nTicks * dim);
    const re = new Float64Array(n), im = new Float64Array(n);
    const sample = (p: number) => { const k = p - off; return k >= 0 && k < x.length ? x[k] : 0; };
    for (let f = 0; f < nFrames; f += 2) {
        const two = f + 1 < nFrames;
        const sA = f * hop + (hop >> 1), sB = (f + 1) * hop + (hop >> 1);
        re.fill(0); im.fill(0);
        for (let i = 0; i < win; i++) {
            re[i] = sample(sA + i) * w[i];
            if (two) im[i] = sample(sB + i) * w[i];
        }
        fft(re, im);
        const baseA = f * c.bands, baseB = (f + 1) * c.bands;
        for (let k = 0; k < nb; k++) {
            const k2 = (n - k) % n;
            // A = (Z[k] + conj Z[n-k]) / 2 ; B = (Z[k] - conj Z[n-k]) / 2i
            const ar = (re[k] + re[k2]) / 2, ai = (im[k] - im[k2]) / 2;
            const pa = (ar * ar + ai * ai) * scale;
            out[baseA + b0[k]] += w0[k] * pa;
            if (b1[k] >= 0) out[baseA + b1[k]] += w1[k] * pa;
            if (two) {
                const br = (im[k] + im[k2]) / 2, bi = -(re[k] - re[k2]) / 2;
                const pb = (br * br + bi * bi) * scale;
                out[baseB + b0[k]] += w0[k] * pb;
                if (b1[k] >= 0) out[baseB + b1[k]] += w1[k] * pb;
            }
        }
    }
    return out;
}

/** Distance between two random-sound variants' compressed feature sequences:
 * the worst normalized squared difference over growing prefixes (a voice is often
 * cut after a few ticks) and the whole sound.  Zero padding past both ends adds
 * nothing, so the pair's own longer length stands in for the whole sound. */
export function variantDistance(a: Float32Array, b: Float32Array, dim: number): number {
    const L = Math.max(a.length, b.length) / dim;
    let worst = 0;
    for (const n of new Set([2, 3, 5, 9, 17, L].map((n) => Math.min(L, n)))) {
        const len = n * dim;
        let na = 0, nb = 0, s = 0;
        for (let k = 0; k < len; k++) {
            const p = k < a.length ? a[k] : 0, q = k < b.length ? b[k] : 0;
            na += p * p; nb += q * q; s += (p - q) * (p - q);
        }
        if (na + nb > 0) worst = Math.max(worst, s / (na + nb));
    }
    return worst;
}
