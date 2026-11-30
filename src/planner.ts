// Planner: lazy-greedy matching pursuit over (sound, pitch, volume, start tick,
// optional stop tick) atoms + stop / volume / replace refinement passes
// (the candidate scoring runs on the Engine).
//
// M (R x D) is the predicted power features of the mix, R = T + 2 rows
// (row = tick + 1).  An atom started at tick s occupies rows [s, rhi) where
// its feature row r describes tick s-1+r.
// Loss per element: e = M^(1/4) - Y^(1/4); e^2 * (over if e > 0 else 1).
//
// Minecraft semantics enforced: a stopsound of an event cuts every instance
// started before it; aliases (events with identical audio) let a new voice be
// stopped on its own; the same template never starts twice on one tick; voice
// cap and plays-per-tick cap.  Batching: all stale start ticks are scored in
// one engine call ("coarse" over the horizon, coarse gain grid); the best few
// candidates of a tick are then valued over their whole life ("fine").
import type { Engine, CoarseItem, RowItem } from "./engine";
import type { SoundGroup } from "./catalog";
import { t as tr } from "./i18n";

export interface Template { tid: number; gid: number; cmdPitch: number; ampCap: number; natTicks: number }

export interface Atom {
    tid: number; gid: number; event: string; start: number; amp: number;
    natEnd: number; end: number; stopped: boolean;
    feats: Float32Array; nRows: number; fRow: number;
}

export interface PlanConfig {
    horizon: number; prefilterTicks: number; nCandidates: number; nFine: number; over: number;
    maxVoices: number; maxPlaysPerTick: number; playCost: number; stopCost: number;
    gainDbMin: number; coarseDbStep: number; fineDbStep: number; rounds: number; replacePasses: number; seed: number;
}

export const defaultPlanConfig: PlanConfig = {
    horizon: 12, prefilterTicks: 4, nCandidates: 256, nFine: 10, over: 2, maxVoices: 32, maxPlaysPerTick: 8,
    playCost: 0.004, stopCost: 0.002, gainDbMin: -36, coarseDbStep: 4, fineDbStep: 0.5, rounds: 2, replacePasses: 1, seed: 0,
};

export type FeatFn = (tid: number) => Promise<{ feats: Float32Array; nRows: number; fRow: number }>;

const A = (a: Atom) => a.amp * a.amp;
const live = (a: Atom) => a.amp > 0 && a.end > a.start;
function rhi(a: Atom): number {
    if (a.end < a.natEnd) return Math.min(a.start + a.nRows, a.end + 1);
    return a.start + a.nRows;
}

function mulberry32(seed: number) {
    let s = seed >>> 0;
    return () => {
        s = (s + 0x6d2b79f5) >>> 0;
        let t = s;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

/** Indices of the n largest values (unordered). */
function topN(vals: Float32Array, n: number): Int32Array {
    const idx = Int32Array.from({ length: vals.length }, (_, i) => i);
    if (n >= idx.length) return idx;
    let lo = 0, hi = idx.length - 1;
    const k = n - 1;
    while (lo < hi) {
        const pv = vals[idx[(lo + hi) >> 1]];
        let i = lo, j = hi;
        while (i <= j) {
            while (vals[idx[i]] > pv) i++;
            while (vals[idx[j]] < pv) j--;
            if (i <= j) { const t = idx[i]; idx[i] = idx[j]; idx[j] = t; i++; j--; }
        }
        if (k <= j) hi = j; else if (k >= i) lo = i; else break;
    }
    return idx.slice(0, n);
}

class MaxHeap {
    private v: number[] = []; private t: number[] = [];
    get size() { return this.v.length; }
    push(val: number, t: number) {
        this.v.push(val); this.t.push(t);
        let i = this.v.length - 1;
        while (i > 0) {
            const p = (i - 1) >> 1;
            if (this.v[p] >= this.v[i]) break;
            [this.v[p], this.v[i]] = [this.v[i], this.v[p]]; [this.t[p], this.t[i]] = [this.t[i], this.t[p]];
            i = p;
        }
    }
    pop(): [number, number] {
        const top: [number, number] = [this.v[0], this.t[0]];
        const lv = this.v.pop()!, lt = this.t.pop()!;
        if (this.v.length) {
            this.v[0] = lv; this.t[0] = lt;
            let i = 0;
            for (;;) {
                const l = 2 * i + 1, r = l + 1;
                let m = i;
                if (l < this.v.length && this.v[l] > this.v[m]) m = l;
                if (r < this.v.length && this.v[r] > this.v[m]) m = r;
                if (m === i) break;
                [this.v[m], this.v[i]] = [this.v[i], this.v[m]]; [this.t[m], this.t[i]] = [this.t[i], this.t[m]];
                i = m;
            }
        }
        return top;
    }
}

interface Coarse { top: { k: number; baseAmp: number; cap: number }[]; value: number }
interface Best { tid: number; amp: number; commit: number; event: string; value: number }

export class Planner {
    readonly R: number; readonly D: number; readonly T: number;
    readonly M: Float32Array; readonly Yc: Float32Array;
    atoms: Atom[] = [];
    private eventAtoms = new Map<string, number[]>();
    private E: number; private playCost: number; private stopCost: number;
    private coarseGains: Float32Array;
    private H: number; private Wp: number; private B: number; private sub: number; private P: number;
    private caps: Float32Array; private nat: Int32Array;
    private t0 = 0;
    /** stale start ticks re-scored per engine call (GPU calls are latency-bound) */
    batch: number;
    /** start ticks valued over the whole life per engine call */
    fineBatch: number;
    /** progress of the long passes (phase, done, total) */
    progress?: (phase: string, done: number, total: number) => void;
    private maxRows: number;
    private giGid: number[] = [];
    private eventGid = new Map<string, number>();
    private tplGi: Int32Array;
    /** wall time (ms) per planner step, for the timing log */
    prof: Record<string, number> = {};
    profN: Record<string, number> = {};
    private pt(name: string, t0: number) { this.prof[name] = (this.prof[name] ?? 0) + performance.now() - t0; this.profN[name] = (this.profN[name] ?? 0) + 1; }
    stats = { pursuitAdds: 0, committedStops: 0, stopPassStops: 0, replaced: 0, waveRollbacks: 0, lookaheadUsed: 0, lookaheadDropped: 0 };
    /** score the next stale batch while the CPU works on the current one (default: engines with a batch hint) */
    lookahead: boolean;
    /** voices re-decided together per replace wave (default: the stale batch on engines with a batch hint, else the fine batch) */
    replaceWave: number | null = null;

    constructor(Y: Float32Array, R: number, D: number, private tpl: Template[], private groups: SoundGroup[],
                            private eng: Engine, private feat: FeatFn, private cfg: PlanConfig, bands: number,
                            private log: (s: string) => void = console.log, private abort?: AbortSignal) {
        this.R = R; this.D = D; this.T = R - 2;
        this.Yc = new Float32Array(Y.length);
        for (let i = 0; i < Y.length; i++) this.Yc[i] = Math.sqrt(Math.sqrt(Y[i]));
        this.M = new Float32Array(R * D);
        let e = 0;
        for (let i = 0; i < Y.length; i++) e += this.Yc[i] * this.Yc[i];
        this.E = e / R + 1e-12;
        this.playCost = cfg.playCost * this.E; this.stopCost = cfg.stopCost * this.E;
        const g: number[] = [];
        for (let db = 0; db > cfg.gainDbMin - 1e-9; db -= cfg.coarseDbStep) g.push(10 ** (db / 20));
        this.coarseGains = Float32Array.from(g);
        this.H = cfg.horizon; this.Wp = cfg.prefilterTicks; this.B = bands; this.sub = D / bands; this.P = this.Wp * bands;
        this.caps = Float32Array.from(tpl.map((t) => t.ampCap));
        this.nat = Int32Array.from(tpl.map((t) => t.natTicks));
        this.batch = eng.batchHint?.batch ?? (eng.kind === "webgpu" ? 64 : 6);
        this.fineBatch = eng.batchHint?.fineBatch ?? (eng.kind === "webgpu" ? 16 : 1);
        this.lookahead = !!eng.batchHint;
        this.maxRows = Math.max(1, ...tpl.map((t) => t.natTicks + 2));
        // compact group index for the fused GPU candidate search
        const gis = new Map<number, number>();
        for (const t of tpl) if (!gis.has(t.gid)) gis.set(t.gid, gis.size);
        this.giGid = [...gis.keys()];
        for (const g of groups) for (const e of g.events) this.eventGid.set(e, g.gid);
        this.tplGi = Int32Array.from(tpl.map((t) => gis.get(t.gid)!));
        eng.setTemplates?.(this.nat, this.tplGi, this.caps, this.giGid.length);
    }

    private checkAbort() { if (this.abort?.aborted) throw new DOMException("cancelled", "AbortError"); }
    private dirty() { this.eng.setM(this.M); }

    /** rows of M changed since tracking started (replace waves), or null */
    private rowsTouched: Uint8Array | null = null;
    /** loss of the marked rows for a given M (the current one by default) */
    private lossMarked(marked: Uint8Array, M = this.M): number {
        const { Yc, D } = this, over = this.cfg.over;
        let s = 0;
        for (let r = 0; r < this.R; r++) {
            if (!marked[r]) continue;
            for (let i = r * D; i < (r + 1) * D; i++) {
                const e = Math.sqrt(Math.sqrt(M[i] > 0 ? M[i] : 0)) - Yc[i];
                s += e > 0 ? e * e * over : e * e;
            }
        }
        return s;
    }
    lossRow(r0: number, r1: number): number {
        const { M, Yc } = this, over = this.cfg.over;
        let s = 0;
        for (let i = r0 * this.D; i < r1 * this.D; i++) {
            const e = Math.sqrt(Math.sqrt(M[i] > 0 ? M[i] : 0)) - Yc[i];
            s += e > 0 ? e * e * over : e * e;
        }
        return s;
    }
    totalLoss() { return this.lossRow(0, this.R); }
    normLoss() { return this.totalLoss() / (this.E * this.R); }
    liveAtoms() { return this.atoms.reduce((n, a) => n + (live(a) ? 1 : 0), 0); }

    private applyRows(a: Atom, sign: number, lo: number, hi: number) {
        lo = Math.max(lo, a.start); hi = Math.min(hi, a.start + a.nRows);
        if (hi <= lo || a.amp <= 0) return;
        const w = sign * A(a), D = this.D, M = this.M, f = a.feats;
        if (this.rowsTouched) this.rowsTouched.fill(1, lo, hi);
        for (let r = lo; r < hi; r++) {
            const mo = r * D, fo = (r - a.start) * D;
            for (let d = 0; d < D; d++) {
                const v = M[mo + d] + w * f[fo + d];
                M[mo + d] = sign < 0 && v < 0 ? 0 : v;
            }
        }
        this.dirty();
    }
    private apply(a: Atom, sign: number) { this.applyRows(a, sign, a.start, rhi(a)); }

    private voicesOk(lo: number, hi: number): boolean {
        const cnt = new Int32Array(this.T + 1);
        for (const a of this.atoms)
            if (live(a) && a.end > lo && a.start < hi)
                for (let t = Math.max(lo, a.start); t < Math.min(hi, a.end); t++) if (++cnt[t] > this.cfg.maxVoices) return false;
        return true;
    }

    // ---------------------------------------------------------------- aliases
    private aliasState(gid: number, t: number, horizonEnd: number): { ev: string; clean: boolean; lim: number | null } {
        let best: { key: [number, number]; ev: string; lim: number | null } | null = null;
        for (const ev of this.groups[gid].events) {
            let busy = false, firstStop: number | null = null;
            for (const i of this.eventAtoms.get(ev) ?? []) {
                const a = this.atoms[i];
                if (!live(a)) continue;
                if (a.end > t && a.start < horizonEnd) busy = true;
                if (a.stopped && a.end > t) firstStop = firstStop === null ? a.end : Math.min(firstStop, a.end);
            }
            const lim = firstStop === null ? null : firstStop - t;
            if (!busy && (firstStop === null || firstStop > horizonEnd)) return { ev, clean: true, lim };
            const key: [number, number] = [lim === null ? 1 : 0, lim ?? 0];
            if (!best || key[0] > best.key[0] || (key[0] === best.key[0] && key[1] > best.key[1])) best = { key, ev, lim };
        }
        return { ev: best!.ev, clean: false, lim: best!.lim };
    }

    private aliasOptions(gid: number, t: number, nat: number): { ev: string; lim: number | null; allowed: Uint8Array }[] {
        const out = [];
        for (const ev of this.groups[gid].events) {
            const allowed = new Uint8Array(nat + 1);
            for (let c = 1; c < nat; c++) allowed[c] = 1;
            let lim: number | null = null;
            for (const i of this.eventAtoms.get(ev) ?? []) {
                const b = this.atoms[i];
                if (!live(b)) continue;
                const lo = b.start - t, hi = b.end - t;
                if (hi > 0) for (let c = Math.max(lo + 1, 0); c < Math.max(Math.min(hi, nat + 1), 0); c++) allowed[c] = 0;
                if (b.stopped && b.end > t && b.end - t < nat) lim = lim === null ? b.end - t : Math.min(lim, b.end - t);
            }
            if (lim !== null) for (let c = lim; c <= nat; c++) allowed[c] = 0;
            out.push({ ev, lim, allowed });
            let free = lim === null;
            for (let c = 1; c < nat && free; c++) if (!allowed[c]) free = false;
            if (free) break;
        }
        return out;
    }

    // ---------------------------------------------------------------- scoring
    /** Coarse candidates for several start ticks in one batch. */
    private async coarseBatch(ticks: number[]): Promise<Map<number, Coarse | null>> {
        const res = new Map<number, Coarse | null>();
        const tr = performance.now();
        const { D, P, Wp, B, sub, Yc, M } = this;
        const act: number[] = [];
        const rv = new Float32Array(ticks.length * P);
        for (const t of ticks) {
            const w = Math.min(this.H, this.R - t), wp = Math.min(Wp, w);
            const s = act.length;
            let any = false;
            for (let r = 0; r < wp; r++)
                for (let b = 0; b < B; b++) {
                    let acc = 0;
                    for (let j = 0; j < sub; j++) {
                        const i = (t + r) * D + j * B + b;
                        const v = Yc[i] - Math.sqrt(Math.sqrt(M[i]));
                        if (v > 0) acc += v;
                    }
                    rv[s * P + r * B + b] = acc / sub;
                    if (acc > 0) any = true;
                }
            if (!any) { res.set(t, null); for (let i = 0; i < P; i++) rv[s * P + i] = 0; continue; }
            act.push(t);
        }
        this.pt("cpu.residual", tr);
        if (!act.length) return res;
        const K = this.tpl.length;
        let t0 = performance.now();
        if (this.eng.candidates) {
            const fused = await this.fusedCoarse(act, rv.subarray(0, act.length * P));
            if (fused) { for (const [t, c] of fused) res.set(t, c); return res; }
        }
        const scores = await this.eng.prefilter(rv.subarray(0, act.length * P), act.length);
        this.pt("eng.prefilter", t0); t0 = performance.now();
        const items: CoarseItem[] = [];
        const spans: [number, number][] = [];
        for (let s = 0; s < act.length; s++) {
            const t = act[s];
            const w = Math.min(this.H, this.R - t);
            let cand = topN(scores.subarray(s * K, (s + 1) * K), Math.min(this.cfg.nCandidates, K));
            const dup = new Set(this.atoms.filter((a) => live(a) && a.start === t).map((a) => a.tid));
            if (dup.size) cand = cand.filter((k) => !dup.has(k));
            const first = items.length;
            const gstate = new Map<number, ReturnType<Planner["aliasState"]>>();
            for (const k of cand) {
                const gid = this.tpl[k].gid;
                let st = gstate.get(gid);
                if (!st) { st = this.aliasState(gid, t, t + w); gstate.set(gid, st); }
                const nat = this.nat[k];
                let natTicks = Math.min(nat, this.T - t), r = nat + 2;
                if (st.lim !== null && st.lim < nat) { r = st.lim + 1; natTicks = Math.min(natTicks, st.lim); }
                if (t + nat > this.T) r = Math.min(r, this.T - t + 1);
                items.push({ t, k, rows: r, maxCommit: st.clean ? Math.max(0, natTicks - 1) : 0, cap: this.caps[k] });
            }
            spans.push([first, items.length]);
        }
        this.pt("cpu.coarsePrep(topN+alias)", t0); t0 = performance.now();
        const G = this.coarseGains.length;
        const { val } = await this.eng.coarse(items, this.coarseGains, { H: this.H, over: this.cfg.over, playCost: this.playCost, stopCost: this.stopCost });
        this.pt("eng.coarse", t0); t0 = performance.now();
        for (let s = 0; s < act.length; s++) {
            const [a, b] = spans[s];
            const vb: { j: number; v: number; g: number }[] = [];
            for (let j = a; j < b; j++) {
                let bv = -Infinity, bg = 0;
                for (let g = 0; g < G; g++) if (val[j * G + g] > bv) { bv = val[j * G + g]; bg = g; }
                if (bv > 0) vb.push({ j, v: bv, g: bg });
            }
            vb.sort((x, y) => y.v - x.v);
            const top = vb.slice(0, this.cfg.nFine).map(({ j, g }) => ({ k: items[j].k, baseAmp: items[j].cap * this.coarseGains[g], cap: items[j].cap }));
            res.set(act[s], top.length ? { top, value: vb[0].v } : null);
            // start computing the whole-life features of these candidates now (all
            // feature workers in parallel) so the fine stage does not wait for them
            for (const x of top) void this.feat(x.k).catch(() => undefined);
        }
        this.pt("cpu.coarsePost", t0);
        return res;
    }

    /** Coarse stage on the engine in one call: prefilter, top-N, scoring and best gain. */
    private async fusedCoarse(act: number[], rv: Float32Array): Promise<Map<number, Coarse | null> | null> {
        const tp = performance.now();
        const S = act.length, Gu = this.giGid.length;
        const alias = new Int32Array(S * Gu * 2);
        const busyGid = new Set<number>();
        for (const [ev, idx] of this.eventAtoms) if (idx.some((i) => live(this.atoms[i]))) busyGid.add(this.eventGid.get(ev)!);
        act.forEach((t, s) => {
            const w = Math.min(this.H, this.R - t);
            for (let gi = 0; gi < Gu; gi++) {
                const gid = this.giGid[gi];
                let lim = -1, clean = 1;
                if (busyGid.has(gid)) { const st = this.aliasState(gid, t, t + w); lim = st.lim ?? -1; clean = st.clean ? 1 : 0; }
                alias[2 * (s * Gu + gi)] = lim; alias[2 * (s * Gu + gi) + 1] = clean;
            }
        });
        const N = Math.min(this.cfg.nCandidates, this.tpl.length);
        this.pt("cpu.fusedPrep(alias)", tp);
        const te = performance.now();
        const r = await this.eng.candidates!(Int32Array.from(act), rv, alias, N, this.coarseGains,
            { H: this.H, over: this.cfg.over, playCost: this.playCost, stopCost: this.stopCost, T: this.T });
        if (!r) return null;
        this.pt("eng.candidates(fused)", te);
        const tq = performance.now();
        const res = new Map<number, Coarse | null>();
        // templates already playing from each tick (one scan of the atoms, not one per tick)
        const dups = new Map<number, Set<number>>(act.map((t) => [t, new Set<number>()]));
        for (const a of this.atoms) if (live(a)) dups.get(a.start)?.add(a.tid);
        act.forEach((t, s) => {
            const dup = dups.get(t)!;
            const vb: { k: number; v: number; g: number }[] = [];
            for (let j = 0; j < N; j++) {
                const i = s * N + j, k = r.k[i];
                if (k < 0 || dup.has(k) || !(r.val[i] > 0)) continue;
                vb.push({ k, v: r.val[i], g: r.gain[i] });
            }
            vb.sort((x, y) => y.v - x.v);
            const top = vb.slice(0, this.cfg.nFine).map(({ k, g }) => ({ k, baseAmp: this.caps[k] * this.coarseGains[g], cap: this.caps[k] }));
            res.set(t, top.length ? { top, value: vb[0].v } : null);
            for (const x of top) void this.feat(x.k).catch(() => undefined);
        });
        this.pt("cpu.fusedPost", tq);
        return res;
    }

    /** Exact whole-life value of the coarse candidates of several ticks (best alias, gain, stop), one engine call. */
    private async fineMany(list: [number, Coarse][]): Promise<Map<number, Best | null>> {
        const cfg = this.cfg;
        const offs: number[] = [];
        for (let db = -cfg.coarseDbStep; db <= cfg.coarseDbStep + 1e-9; db += cfg.fineDbStep) offs.push(10 ** (db / 20));
        const items: RowItem[] = [];
        const amps: number[] = [];
        let out = 0;
        const meta: { t: number; k: number; nat: number; nRows: number; ampList: number[]; item: number }[] = [];
        let tWait = 0;
        const tPrep = performance.now();
        for (const [t, c] of list) {
            const tf = performance.now();
            const ents = await Promise.all(c.top.map(async (x) => ({ ...x, f: await this.feat(x.k) })));
            this.pt("wait.features", tf);
            tWait += performance.now() - tf;
            for (const x of ents) {
                const nat = this.nat[x.k];
                const nAll = Math.min(x.f.nRows, this.R - t);
                const nRows = t + nat > this.T ? Math.min(nAll, this.T - t + 1) : nAll;
                const ampList = offs.map((o) => Math.min(x.baseAmp * o, x.cap));
                const ampOff = amps.length;
                amps.push(0, ...ampList.map((a) => a * a));
                items.push({ fRow: x.f.fRow, mRow: t, nRows, ampOff, nAmps: ampList.length + 1, outOff: out });
                out += (ampList.length + 1) * nRows;
                meta.push({ t, k: x.k, nat, nRows, ampList, item: items.length - 1 });
            }
        }
        this.checkAbort();
        this.pt("cpu.finePrep", tPrep + tWait);
        let t1 = performance.now();
        const L = await this.eng.rowLoss(items, Float32Array.from(amps), out, cfg.over);
        this.pt("eng.rowLoss(fine)", t1); t1 = performance.now();
        const bestOf = new Map<number, Best | null>(list.map(([t]) => [t, null]));
        for (const m of meta) {
            const t = m.t;
            let best = bestOf.get(t) ?? null;
            const it = items[m.item], G = m.ampList.length, n = m.nRows;
            const cum = new Float64Array(G * n);
            for (let g = 0; g < G; g++) {
                let acc = 0;
                for (let r = 0; r < n; r++) {
                    acc += L[it.outOff + r] - L[it.outOff + (g + 1) * n + r];
                    cum[g * n + r] = acc;
                }
            }
            for (const { ev, lim, allowed } of this.aliasOptions(this.tpl[m.k].gid, t, m.nat)) {
                const rowsFull = lim === null ? n : Math.min(n, lim + 1);
                const cmax = Math.min(m.nat - 1, n - 1, this.T - t - 1);
                for (let g = 0; g < G; g++) {
                    const full = cum[g * n + rowsFull - 1];
                    let pref = -Infinity, cb = -1;
                    for (let cc = 1; cc <= cmax; cc++)
                        if (allowed[cc] && cum[g * n + cc] > pref) { pref = cum[g * n + cc]; cb = cc; }
                    pref -= this.stopCost;
                    const use = cb >= 0 && pref > full;
                    const v = (use ? pref : full) - this.playCost;
                    if (!best || v > best.value) best = { tid: m.k, amp: m.ampList[g], commit: use ? cb : 0, event: ev, value: v };
                }
            }
            bestOf.set(t, best);
        }
        for (const [t, b] of bestOf) if (b && b.value <= 0) bestOf.set(t, null);
        this.pt("cpu.finePost(alias)", t1);
        return bestOf;
    }

    // ---------------------------------------------------------------- atoms
    private async addAtom(tid: number, t: number, amp: number, ev: string, commit = 0): Promise<Atom> {
        const tp = this.tpl[tid];
        const tf = performance.now();
        const f = await this.feat(tid);
        this.pt("wait.features", tf);
        const nRows = Math.min(f.nRows, this.R - t);
        const natEnd = t + tp.natTicks;
        let end = Math.min(this.T, natEnd), stopped = false;
        for (const i of this.eventAtoms.get(ev) ?? []) {
            const a = this.atoms[i];
            if (live(a) && a.stopped && t < a.end && a.end < end) { end = a.end; stopped = true; }
        }
        if (commit && t + commit < end) { end = t + commit; stopped = true; this.stats.committedStops++; }
        const a: Atom = { tid, gid: tp.gid, event: ev, start: t, amp, natEnd, end, stopped, feats: f.feats, nRows, fRow: f.fRow };
        this.atoms.push(a);
        if (!this.eventAtoms.has(ev)) this.eventAtoms.set(ev, []);
        this.eventAtoms.get(ev)!.push(this.atoms.length - 1);
        this.apply(a, +1);
        if (stopped && commit) {
            const others = this.eventAtoms.get(ev)!.filter((i) => this.atoms[i] !== a && live(this.atoms[i]) && this.atoms[i].start < end && end < this.atoms[i].end);
            if (others.length) this.stopEvent(ev, end, others);
        }
        return a;
    }

    private removeLast(a: Atom) {
        this.apply(a, -1);
        this.atoms.pop();
        this.eventAtoms.get(a.event)!.pop();
    }

    private stopEvent(ev: string, e: number, act?: number[]) {
        act ??= (this.eventAtoms.get(ev) ?? []).filter((i) => live(this.atoms[i]) && this.atoms[i].start < e && e < this.atoms[i].end);
        for (const i of act) {
            const a = this.atoms[i];
            const oldHi = rhi(a);
            a.end = e; a.stopped = true;
            this.applyRows(a, -1, rhi(a), oldHi);
        }
    }

    // ---------------------------------------------------------------- passes
    async run(): Promise<this> {
        this.t0 = performance.now();
        this.dirty();
        for (let r = 0; r < this.cfg.rounds; r++) {
            const tq = performance.now();
            const n = await this.globalMp();
            this.pt("pass.pursuit", tq);
            const la = this.stats.lookaheadUsed + this.stats.lookaheadDropped;
            this.logState(`round ${r + 1}: pursuit +${n}${la ? ` (look-ahead ticks used ${this.stats.lookaheadUsed}, redone ${this.stats.lookaheadDropped})` : ""}`);
            if (n === 0 && r > 0) break;
            const ns = await this.stopPass();
            const g = await this.refineGains();
            this.logState(`round ${r + 1}: stops +${ns}, volume changes ${g}`);
        }
        for (let p = 0; p < this.cfg.replacePasses; p++) {
            const ch = await this.replacePass();
            const g = await this.refineGains();
            this.logState(`replace pass ${p + 1}: replaced ${ch}${this.stats.waveRollbacks ? ` (${this.stats.waveRollbacks} waves redone)` : ""}, volume changes ${g}`);
        }
        const ns = await this.stopPass();
        const g = await this.refineGains();
        this.logState(`final: stops +${ns}, volume changes ${g}`);
        return this;
    }

    /** "step 1.2s, step 0.8s, ..." sorted by time */
    profile(): string {
        return Object.entries(this.prof).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${(v / 1000).toFixed(2)}s/${this.profN[k]}`).join(", ");
    }

    private logState(what: string) {
        this.log(`[plan] ${what}: voices=${this.liveAtoms()} loss=${this.normLoss().toFixed(4)} (${((performance.now() - this.t0) / 1000).toFixed(1)}s)`);
    }

    /** Lazy greedy over all start ticks; stale ticks are re-scored in batches. */
    async globalMp(): Promise<number> {
        const T = this.T, cfg = this.cfg;
        const playsAt = new Int32Array(T);
        for (const a of this.atoms) if (live(a)) playsAt[a.start]++;
        const STALE = 0, COARSE = 1, FRESH = 2;
        const state = new Uint8Array(T);                    // all stale
        const coarse = new Map<number, Coarse | null>();
        const fresh = new Map<number, Best | null>();
        const blocked = new Uint8Array(T);
        const heap = new MaxHeap();
        for (let t = 0; t < T; t++) heap.push(Infinity, t);
        let added = 0, lastLog = performance.now();
        // Waves: ticks invalidated by an add of the current wave are set aside, so
        // fresh (exact) candidates elsewhere - independent of those adds - are added
        // first; the set-aside ticks are re-scored together when the wave ends.
        let wave = 1;
        const stamp = new Int32Array(T);
        let deferred: [number, number][] = [];
        // Look-ahead (engines with a batch hint, i.e. GPU): while the CPU works on one
        // batch, the engine already scores the next most promising stale ticks.  Ticks
        // invalidated by an add made after that call was issued (touched > at) get
        // their result thrown away and are re-scored later, like any stale tick.
        const ahead = this.lookahead && this.batch > 1;
        let adds = 0;
        const touched = new Int32Array(T);
        let spec: { ticks: number[]; prio: Map<number, number>; at: number; p: Promise<Map<number, Coarse | null>> } | null = null;
        const inFlight = new Set<number>();
        /** up to `size` stale ticks (best first) taken off the heap, after `first` */
        const gather = (first: number[], size: number) => {
            const todo = [...first], seen = new Set(first), back: [number, number][] = [], prio = new Map<number, number>();
            while (heap.size && todo.length < size) {
                const [v2, u] = heap.pop();
                back.push([v2, u]);
                if (!seen.has(u) && !inFlight.has(u) && state[u] === STALE && !blocked[u] && playsAt[u] < cfg.maxPlaysPerTick) { todo.push(u); seen.add(u); prio.set(u, v2); }
            }
            for (const [v2, u] of back) if (!seen.has(u)) heap.push(v2, u);
            return { todo, prio };
        };
        const issueSpec = () => {
            if (!ahead || spec) return;
            const { todo, prio } = gather([], this.batch);
            if (!todo.length) return;
            todo.forEach((u) => inFlight.add(u));
            spec = { ticks: todo, prio, at: adds, p: this.coarseBatch(todo) };
        };
        const consumeSpec = async () => {
            const sp = spec!;
            spec = null;
            const tw = performance.now();
            const got = await sp.p;
            this.pt("wait.lookahead", tw);
            for (const u of sp.ticks) {
                inFlight.delete(u);
                if (touched[u] > sp.at || state[u] !== STALE) { heap.push(sp.prio.get(u)!, u); this.stats.lookaheadDropped++; continue; }
                const c = got.get(u) ?? null;
                coarse.set(u, c);
                state[u] = COARSE;
                if (c) heap.push(c.value, u);
                this.stats.lookaheadUsed++;
            }
            issueSpec();
        };
        while (heap.size || deferred.length || spec) {
            this.checkAbort();
            if (!heap.size && !deferred.length) { await consumeSpec(); continue; }
            if (!heap.size) { for (const [dv, du] of deferred) heap.push(dv, du); deferred = []; wave++; continue; }
            const [v, t] = heap.pop();
            if (blocked[t] || playsAt[t] >= cfg.maxPlaysPerTick) continue;
            if (state[t] !== FRESH && stamp[t] === wave) { deferred.push([v, t]); continue; }
            if (state[t] !== FRESH && deferred.length) {
                for (const [dv, du] of deferred) heap.push(dv, du);
                deferred = [];
                wave++;
                heap.push(v, t);
                continue;
            }
            if (state[t] === STALE) {
                // the look-ahead batch first (it may hold this tick); then this tick
                // together with the next most promising stale ticks
                if (spec) { heap.push(v, t); await consumeSpec(); continue; }
                const { todo } = gather([t], this.batch);
                const pending = this.coarseBatch(todo);
                issueSpec();
                const got = await pending;
                for (const u of todo) {
                    const c = got.get(u) ?? null;
                    coarse.set(u, c);
                    state[u] = COARSE;
                    if (c) heap.push(c.value, u);
                }
                continue;
            }
            if (state[t] === COARSE) {
                // value this tick together with the next most promising coarse ticks
                const todo: number[] = [t], seen = new Set([t]), back: [number, number][] = [];
                while (heap.size && todo.length < this.fineBatch) {
                    const [v2, u] = heap.pop();
                    back.push([v2, u]);
                    if (!seen.has(u) && state[u] === COARSE && !blocked[u] && playsAt[u] < cfg.maxPlaysPerTick) { todo.push(u); seen.add(u); }
                }
                for (const [v2, u] of back) if (!seen.has(u)) heap.push(v2, u);
                const withC = todo.filter((u) => coarse.get(u));
                const got = withC.length ? await this.fineMany(withC.map((u) => [u, coarse.get(u)!])) : new Map<number, Best | null>();
                for (const u of todo) {
                    const b = got.get(u) ?? null;
                    fresh.set(u, b);
                    state[u] = FRESH;
                    if (b) heap.push(b.value, u);
                }
                continue;
            }
            const b = fresh.get(t);
            if (!b) continue;
            const a = await this.addAtom(b.tid, t, b.amp, b.event, b.commit);
            const tv = performance.now();
            const vok = this.voicesOk(a.start, a.end);
            this.pt("cpu.voicesOk", tv);
            if (!vok) { this.removeLast(a); blocked[t] = 1; continue; }
            added++;
            playsAt[t]++;
            adds++;
            for (let u = Math.max(0, t - this.H + 1); u < Math.min(T, rhi(a)); u++) {
                stamp[u] = wave;
                touched[u] = adds;
                if (state[u] !== STALE) {
                    const old = state[u] === FRESH ? fresh.get(u)?.value : coarse.get(u)?.value;
                    state[u] = STALE;
                    heap.push(old ?? 0, u);
                }
            }
            state[t] = STALE;
            stamp[t] = wave;
            heap.push(v, t);
            if (performance.now() - lastLog > 10000) { lastLog = performance.now(); this.logState(`  pursuit +${added}`); }
            this.progress?.(tr("사운드 배치"), added, 0);
        }
        this.stats.pursuitAdds += added;
        return added;
    }

    /** Gains of a stopsound of each event at each tick (batched row losses). */
    private async eventGains(events: string[]): Promise<Map<string, Float64Array>> {
        const items: RowItem[] = [];
        const owners: { ev: string; a: Atom; lo: number; hi: number }[] = [];
        const amps: number[] = [];
        let out = 0;
        for (const ev of events)
            for (const i of this.eventAtoms.get(ev) ?? []) {
                const a = this.atoms[i];
                if (!live(a) || a.end - a.start < 2) continue;
                const lo = a.start + 2, hi = rhi(a);
                if (hi <= lo) continue;
                const ampOff = amps.length;
                amps.push(0, -A(a));
                items.push({ fRow: a.fRow + (lo - a.start), mRow: lo, nRows: hi - lo, ampOff, nAmps: 2, outOff: out });
                out += 2 * (hi - lo);
                owners.push({ ev, a, lo, hi });
            }
        const tq = performance.now();
        const L = items.length ? await this.eng.rowLoss(items, Float32Array.from(amps), out, this.cfg.over) : new Float32Array(0);
        this.pt("eng.rowLoss(stops)", tq);
        const res = new Map<string, Float64Array>(events.map((e) => [e, new Float64Array(this.T + 1)]));
        owners.forEach(({ ev, a, lo, hi }, j) => {
            const it = items[j], n = hi - lo;
            const suf = new Float64Array(n + 1);
            for (let r = n - 1; r >= 0; r--) suf[r] = suf[r + 1] + (L[it.outOff + r] - L[it.outOff + n + r]);
            const g = res.get(ev)!;
            for (let e = a.start + 1; e < a.end; e++) {
                const row = e + 1;
                if (row < hi) g[e] += suf[row - lo];
            }
        });
        return res;
    }

    async stopPass(): Promise<number> {
        let n = 0;
        const evSet = new Set([...this.eventAtoms.entries()].filter(([, idx]) => idx.some((i) => live(this.atoms[i]))).map(([e]) => e));
        const gains = await this.eventGains([...evSet]);
        let lastLog = performance.now();
        for (;;) {
            this.checkAbort();
            let best: { g: number; ev: string; s: number } | null = null;
            for (const ev of [...evSet]) {
                const g = gains.get(ev)!;
                let s = 0;
                for (let i = 1; i < g.length; i++) if (g[i] > g[s]) s = i;
                if (g[s] <= this.stopCost) { evSet.delete(ev); continue; }
                if (!best || g[s] > best.g) best = { g: g[s], ev, s };
            }
            if (!best) break;
            this.progress?.(tr("정지 위치"), n, 0);
            if (performance.now() - lastLog > 10000) { lastLog = performance.now(); this.logState(`  stops +${n} (${evSet.size} events left)`); }
            const { ev, s } = best;
            const before = this.totalLoss();
            const act = this.eventAtoms.get(ev)!.filter((i) => live(this.atoms[i]) && this.atoms[i].start < s && s < this.atoms[i].end);
            const saved = act.map((i) => ({ i, end: this.atoms[i].end, stopped: this.atoms[i].stopped, hi: rhi(this.atoms[i]) }));
            this.stopEvent(ev, s, act);
            let lo = Infinity, hi = -Infinity;
            for (const x of saved) { lo = Math.min(lo, rhi(this.atoms[x.i])); hi = Math.max(hi, x.hi); }
            if (this.totalLoss() > before - this.stopCost) {
                for (const x of saved) {
                    const a = this.atoms[x.i];
                    const from = rhi(a);
                    a.end = x.end; a.stopped = x.stopped;
                    this.applyRows(a, +1, from, x.hi);
                }
                evSet.delete(ev);
                continue;
            }
            n++;
            // re-score every event whose removable rows overlap the changed rows
            const touched = [...evSet].filter((e) => e === ev || (this.eventAtoms.get(e) ?? []).some((i) => {
                const a = this.atoms[i];
                return live(a) && a.start + 2 < hi && rhi(a) > lo;
            }));
            const upd = await this.eventGains(touched);
            for (const [e, g] of upd) gains.set(e, g);
        }
        this.stats.stopPassStops += n;
        return n;
    }

    /** Coordinate descent on every voice's volume (batches of row-disjoint voices). */
    async refineGains(): Promise<number> {
        const rnd = mulberry32(this.cfg.seed + 17);
        const order = Array.from({ length: this.atoms.length }, (_, i) => i);
        for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
        let changed = 0;
        const steps: number[] = [];
        for (let db = 0; db > this.cfg.gainDbMin - 1e-9; db -= 0.5) steps.push(10 ** (db / 20));
        let batch: Atom[] = [];
        // coarse-to-fine: 0, the current volume and a 4 dB grid first, then the
        // 0.5 dB grid within +-3.5 dB of the best grid level (instead of all 73 steps)
        const evalLists = async (lists: number[][]) => {
            const items: RowItem[] = [], amps: number[] = [];
            let out = 0;
            batch.forEach((a, j) => {
                const ampOff = amps.length, n = rhi(a) - a.start;
                amps.push(...lists[j].map((x) => x * x - A(a)));
                items.push({ fRow: a.fRow, mRow: a.start, nRows: n, ampOff, nAmps: lists[j].length, outOff: out });
                out += lists[j].length * n;
            });
            const tq = performance.now();
            const L = await this.eng.rowLoss(items, Float32Array.from(amps), out, this.cfg.over);
            this.pt("eng.rowLoss(volume)", tq);
            return lists.map((list, j) => list.map((x, g) => {
                let s = 0;
                const it = items[j];
                for (let r = 0; r < it.nRows; r++) s += L[it.outOff + g * it.nRows + r];
                return x > 0 ? s + this.playCost : s;
            }));
        };
        const coarseSteps = steps.filter((_, i) => i % 8 === 0);          // 0, -4, ..., -36 dB
        const flush = async () => {
            if (!batch.length) return;
            const l1 = batch.map((a) => [0, a.amp, ...coarseSteps.map((s) => this.caps[a.tid] * s)]);
            const L1 = await evalLists(l1);
            const l2 = batch.map((a, j) => {
                let bi = 2;
                for (let g = 3; g < l1[j].length; g++) if (L1[j][g] < L1[j][bi]) bi = g;
                const c = (bi - 2) * 8;
                return steps.slice(Math.max(0, c - 7), Math.min(steps.length, c + 8)).filter((_, i, arr) => arr[i] !== steps[c])
                    .map((s) => this.caps[a.tid] * s);
            });
            const L2 = await evalLists(l2);
            batch.forEach((a, j) => {
                const list = [...l1[j], ...l2[j]], Ls = [...L1[j], ...L2[j]];
                let k = 0;
                for (let g = 1; g < Ls.length; g++) if (Ls[g] < Ls[k]) k = g;
                if (Ls[k] < Ls[1] - 1e-6 * this.E) {                             // index 1 = current volume
                    const lo = a.start, hi = rhi(a), D = this.D, oldA = A(a), newA = list[k] * list[k];
                    for (let r = lo; r < hi; r++)
                        for (let d = 0; d < D; d++) {
                            const i = r * D + d, f = a.feats[(r - lo) * D + d];
                            const v = this.M[i] - oldA * f + newA * f;
                            this.M[i] = v > 0 ? v : 0;
                        }
                    a.amp = list[k];
                    changed++;
                }
            });
            this.dirty();
            batch = [];
        };
        // Voices whose rows do not overlap are independent: refit each colour
        // class (row-disjoint set, greedy in the shuffled order) in one call.
        let todo = order.filter((i) => live(this.atoms[i]));
        const used = new Uint8Array(this.R + 1);
        let done = 0;
        while (todo.length) {
            this.checkAbort();
            used.fill(0);
            const rest: number[] = [];
            for (const i of todo) {
                const a = this.atoms[i], hi = rhi(a);
                let free = true;
                for (let r = a.start; r < hi && free; r++) if (used[r]) free = false;
                if (!free) { rest.push(i); continue; }
                for (let r = a.start; r < hi; r++) used[r] = 1;
                batch.push(a);
            }
            done += batch.length;
            this.progress?.(tr("음량 조정"), done, order.length);
            await flush();
            todo = rest;
        }
        return changed;
    }

    /** Best replacement candidates for several start ticks (one coarse + one fine engine call). */
    private async bestMany(ticks: number[]): Promise<Map<number, Best | null>> {
        const coarse = await this.coarseBatch(ticks);
        const withC = ticks.filter((t) => coarse.get(t));
        return withC.length ? this.fineMany(withC.map((t) => [t, coarse.get(t)!])) : new Map<number, Best | null>();
    }

    /** Every voice ends where Minecraft would end it: at its natural end, the clip
     * end, or the first stopsound of its event after it started. */
    private semanticsOk(): boolean {
        const stops = new Map<string, number[]>();
        for (const a of this.atoms) if (live(a) && a.stopped && a.end < this.T) {
            if (!stops.has(a.event)) stops.set(a.event, []);
            stops.get(a.event)!.push(a.end);
        }
        for (const a of this.atoms) {
            if (!live(a)) continue;
            let end = Math.min(a.natEnd, this.T);
            for (const s of stops.get(a.event) ?? []) if (a.start < s && s < end) end = s;
            if (end !== a.end) return false;
        }
        return true;
    }

    /** Remove voice a and keep the best replacement for its start tick if it lowers the
     * loss of its window (rows [t, t + maxRows) hold every change). Returns true if replaced. */
    private async decide(a: Atom, b: Best | null, hiR: number, before: number, amp0: number): Promise<boolean> {
        if (b && b.tid === a.tid && b.commit === 0 && Math.abs(b.amp - amp0) < 1e-6) b = null;
        if (b) {
            const nw = await this.addAtom(b.tid, a.start, b.amp, b.event, b.commit);
            if (this.lossRow(a.start, hiR) < before - 1e-6 * this.E && this.voicesOk(nw.start, nw.end)) return true;
            this.removeLast(nw);
        }
        a.amp = amp0;
        this.apply(a, +1);
        return false;
    }

    /** Re-decide every voice given all others: remove it and pick the best voice
     * for its start tick (another sound / pitch / volume / stop).
     * GPU engines: voices at least `horizon` ticks apart are re-scored together
     * (one wave = one coarse and one fine call) and decided one after another with
     * an exact local loss test; a wave that raises the total loss or breaks a game
     * rule is rolled back and redone voice by voice. */
    async replacePass(): Promise<number> {
        let n = 0;
        let todo = Array.from({ length: this.atoms.length }, (_, i) => i).filter((i) => live(this.atoms[i]))
            .sort((x, y) => this.atoms[x].start - this.atoms[y].start);
        const total = todo.length, maxWave = Math.max(1, this.replaceWave ?? (this.eng.batchHint ? this.batch : this.fineBatch));
        let done = 0, lastLog = performance.now();
        const sequential = async (idx: number[]) => {
            for (const i of idx) {
                const a = this.atoms[i];
                if (!live(a)) continue;
                const t = a.start, hiR = Math.min(this.R, t + this.maxRows), before = this.lossRow(t, hiR), amp0 = a.amp;
                this.apply(a, -1);
                a.amp = 0;
                const b = (await this.bestMany([t])).get(t) ?? null;
                if (await this.decide(a, b, hiR, before, amp0)) n++;
            }
        };
        // a wave that raises the loss or breaks a game rule is rolled back and its
        // halves are redone as waves of their own (down to single voices)
        const runWave = async (wave: number[]): Promise<void> => {
            if (wave.length === 1) { await sequential(wave); return; }
            const Msave = this.M.slice(), nAtoms = this.atoms.length;
            const saved = this.atoms.map((a) => [a.amp, a.end, a.stopped] as const);
            const touched = new Uint8Array(this.R);
            this.rowsTouched = touched;
            let k = 0;
            try {
                const ctx = wave.map((i) => ({ a: this.atoms[i], amp0: this.atoms[i].amp }));
                for (const c of ctx) { this.apply(c.a, -1); c.a.amp = 0; }
                const best = await this.bestMany(ctx.map((c) => c.a.start));
                for (const { a, amp0 } of ctx) {
                    const t = a.start, hiR = Math.min(this.R, t + this.maxRows);
                    a.amp = amp0; this.apply(a, +1);
                    const before = this.lossRow(t, hiR);
                    this.apply(a, -1); a.amp = 0;
                    if (await this.decide(a, best.get(t) ?? null, hiR, before, amp0)) k++;
                }
            } finally { this.rowsTouched = null; }
            // only the rows the wave changed can differ from the snapshot
            const tc = performance.now();
            const ok = this.lossMarked(touched) <= this.lossMarked(touched, Msave) + 1e-9 * this.E && this.semanticsOk() && this.voicesOk(0, this.T);
            this.pt("cpu.waveCheck", tc);
            if (ok) { n += k; return; }
            this.M.set(Msave);
            while (this.atoms.length > nAtoms) { const x = this.atoms.pop()!; this.eventAtoms.get(x.event)!.pop(); }
            saved.forEach(([amp, end, stopped], i) => { const a = this.atoms[i]; a.amp = amp; a.end = end; a.stopped = stopped; });
            this.dirty();
            this.stats.waveRollbacks++;
            const h = wave.length >> 1;
            await runWave(wave.slice(0, h));
            await runWave(wave.slice(h));
        };
        while (todo.length) {
            this.checkAbort();
            const wave: number[] = [], rest: number[] = [];
            let next = -Infinity;
            for (const i of todo) {
                if (wave.length < maxWave && this.atoms[i].start >= next) { wave.push(i); next = this.atoms[i].start + this.H; }
                else rest.push(i);
            }
            const tq = performance.now();
            await runWave(wave);
            this.pt("replace.wave", tq);
            done += wave.length;
            this.progress?.(tr("사운드 교체"), done, total);
            if (performance.now() - lastLog > 10000) { lastLog = performance.now(); this.logState(`  replace ${done}/${total}, replaced ${n}`); }
            todo = rest;
        }
        this.stats.replaced += n;
        return n;
    }
}
