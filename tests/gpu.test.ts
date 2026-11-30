// WebGPU kernels vs the CPU engine, on the local GPU through Dawn (npm "webgpu").
// Skipped when Dawn or a GPU adapter is not available.
import { describe, expect, it } from "vitest";
import { createRequire } from "node:module";

async function setupGpu(): Promise<boolean> {
    try {
        const require = createRequire(import.meta.url);
        const { create, globals } = require("webgpu");
        Object.assign(globalThis, globals);
        const gpu = create([]);
        Object.defineProperty(globalThis.navigator, "gpu", { value: gpu, configurable: true });
        return !!(await gpu.requestAdapter());
    } catch {
        return false;
    }
}

describe("WebGPU engine", async () => {
    const ok = await setupGpu();
    it.skipIf(!ok)("matches the CPU engine on every kernel", async () => {
        const { selftest } = await import("../src/selftest");
        const lines: string[] = [];
        await selftest((s) => { lines.push(s); console.log(s); });
        expect(lines.some((l) => l.includes("ALL OK"))).toBe(true);
        expect(lines.filter((l) => l.includes("MISMATCH"))).toEqual([]);
    }, 120000);
});

describe("hybrid engine", async () => {
    const ok = await setupGpu();
    it.skipIf(!ok)("routes calls by measured cost and returns the CPU engine's numbers", async () => {
        const { GpuEngine, CpuEngine, HybridEngine } = await import("../src/engine");
        const gpu = await GpuEngine.create();
        const hy = new HybridEngine(gpu!, new CpuEngine()), ref = new CpuEngine();
        let seed = 3;
        const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x80000000; };
        const R = 60, D = 192, K = 200, W = 12, P = 256;
        const Yc = Float32Array.from({ length: R * D }, () => rnd() * 0.3);
        const head = Float32Array.from({ length: K * W * D }, () => rnd() * 0.003);
        const pre = Float32Array.from({ length: K * P }, () => rnd() - 0.5);
        const M = Float32Array.from({ length: R * D }, () => rnd() * 0.002);
        for (const e of [hy, ref]) { await e.init(Yc, R, D, head, K, W, pre, P); e.setM(M); }
        console.log(hy.label, hy.batchHint);
        const close = (a: Float32Array, b: Float32Array) => { let n = 0, d = 0; for (let i = 0; i < a.length; i++) { n += (a[i] - b[i]) ** 2; d += b[i] ** 2; } return Math.sqrt(n / (d || 1)); };
        const gains = Float32Array.from([1, 0.5, 0.25]);
        const p = { H: W, over: 2, playCost: 0.01, stopCost: 0.005 };
        for (const n of [1, 3000]) {
            const items = Array.from({ length: n }, () => ({ t: Math.floor(rnd() * (R - 2)), k: Math.floor(rnd() * K), rows: 1 + Math.floor(rnd() * 13), maxCommit: Math.floor(rnd() * 8), cap: 0.5 + rnd() / 2 }));
            expect(close((await hy.coarse(items, gains, p)).val, (await ref.coarse(items, gains, p)).val)).toBeLessThan(1e-4);
        }
        const f = Float32Array.from({ length: 30 * D }, () => rnd() * 0.004);
        expect(hy.putFeats(f)).toBe(ref.putFeats(f));
        const items = [{ fRow: 0, mRow: 4, nRows: 25, ampOff: 0, nAmps: 2, outOff: 0 }];
        const amps = Float32Array.from([0, 0.7]);
        expect(close(await hy.rowLoss(items, amps, 50, 2), await ref.rowLoss(items, amps, 50, 2))).toBeLessThan(1e-4);
        expect(hy.stats.gpu + hy.stats.cpu).toBe(3);
        hy.destroy();
    }, 120000);
});

describe("fused GPU candidate search", async () => {
    const ok = await setupGpu();
    it.skipIf(!ok)("returns the same top-N candidates and coarse values as the step-by-step CPU path", async () => {
        const { GpuEngine, CpuEngine } = await import("../src/engine");
        const gpu = (await GpuEngine.create())!, cpu = new CpuEngine();
        let seed = 11;
        const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x80000000; };
        const R = 50, D = 192, K = 900, W = 12, P = 256, T = R - 2, Gu = 40, N = 128;
        const Yc = Float32Array.from({ length: R * D }, () => rnd() * 0.3);
        const head = Float32Array.from({ length: K * W * D }, () => rnd() * 0.003);
        const pre = Float32Array.from({ length: K * P }, () => rnd() - 0.5);
        const M = Float32Array.from({ length: R * D }, () => rnd() * 0.002);
        for (const e of [gpu, cpu]) { await e.init(Yc, R, D, head, K, W, pre, P); e.setM(M); }
        const nat = Int32Array.from({ length: K }, () => 1 + Math.floor(rnd() * 30));
        const gi = Int32Array.from({ length: K }, () => Math.floor(rnd() * Gu));
        const caps = Float32Array.from({ length: K }, () => 0.4 + rnd() * 0.6);
        gpu.setTemplates(nat, gi, caps, Gu);
        const ticks = Int32Array.from([0, 7, 20, 41, 47]), S = ticks.length;
        const rv = Float32Array.from({ length: S * P }, () => rnd());
        const alias = new Int32Array(S * Gu * 2);
        for (let i = 0; i < S * Gu; i++) { alias[2 * i] = rnd() < 0.3 ? Math.floor(rnd() * 12) : -1; alias[2 * i + 1] = rnd() < 0.7 ? 1 : 0; }
        let maxErr = 0;
        for (const mode of ["regs", "lanes"] as const) for (const nG of [10, 7, 3]) {
        gpu.kPick = mode;
        const gains = Float32Array.from({ length: nG }, (_, i) => 10 ** (-4 * i / 20));
        const p = { H: W, over: 2, playCost: 0.001, stopCost: 0.0005, T };
        const r = (await gpu.candidates(ticks, rv, alias, N, gains, p))!;
        const scores = await cpu.prefilter(rv, S);
        for (let s = 0; s < S; s++) {
            const t = ticks[s];
            const want = [...scores.subarray(s * K, (s + 1) * K)].map((v, k) => [v, k]).sort((a, b) => b[0] - a[0]).slice(0, N).map((x) => x[1]).sort((a, b) => a - b);
            const got = [...r.k.subarray(s * N, (s + 1) * N)].sort((a, b) => a - b);
            expect(got).toEqual(want);
            const items = got.map((k) => {
                const lim = alias[2 * (s * Gu + gi[k])], clean = alias[2 * (s * Gu + gi[k]) + 1];
                let natTicks = Math.min(nat[k], T - t), rows = nat[k] + 2;
                if (lim >= 0 && lim < nat[k]) { rows = lim + 1; natTicks = Math.min(natTicks, lim); }
                if (t + nat[k] > T) rows = Math.min(rows, T - t + 1);
                return { t, k, rows, maxCommit: clean ? Math.max(natTicks, 1) - 1 : 0, cap: caps[k] };
            });
            const c = await cpu.coarse(items, gains, p);
            items.forEach((it, j) => {
                let bv = -Infinity;
                for (let g = 0; g < gains.length; g++) bv = Math.max(bv, c.val[j * gains.length + g]);
                const i = s * N + r.k.subarray(s * N, (s + 1) * N).indexOf(it.k);
                maxErr = Math.max(maxErr, Math.abs(r.val[i] - bv) / (Math.abs(bv) + 1e-3));
            });
        }
        }
        console.log(`[fused] regs + lanes kernels, max rel err ${maxErr.toExponential(2)}`);
        expect(maxErr).toBeLessThan(1e-3);
        // automatic choice: both kernels timed on the first calls, then one is kept
        gpu.kPick = null;
        const gains = Float32Array.from({ length: 10 }, (_, i) => 10 ** (-4 * i / 20)), p = { H: W, over: 2, playCost: 0.001, stopCost: 0.0005, T };
        for (let i = 0; i < 8; i++) await gpu.candidates(ticks, rv, alias, N, gains, p);
        console.log(`[fused] ${gpu.note}`);
        expect(gpu.kPick).not.toBeNull();
        // overlapping calls (submitted back to back, read back concurrently): each sees the M of its call time
        const M2 = M.map((v) => v * 3);
        for (const mode of ["regs", "lanes"] as const) {
            gpu.kPick = mode;
            gpu.setM(M); const pa = gpu.candidates(ticks, rv, alias, N, gains, p);
            gpu.setM(M2); const pb = gpu.candidates(ticks, rv, alias, N, gains, p);
            gpu.setM(M); const pc = gpu.candidates(ticks, rv, alias, N, gains, p);
            const [ra, rb, rc] = await Promise.all([pa, pb, pc]);
            gpu.setM(M2); const rb1 = await gpu.candidates(ticks, rv, alias, N, gains, p);
            gpu.setM(M); const ra1 = await gpu.candidates(ticks, rv, alias, N, gains, p);
            expect(ra!.val).toEqual(ra1!.val); expect(rc!.val).toEqual(ra1!.val); expect(rb!.val).toEqual(rb1!.val);
            expect(ra!.val).not.toEqual(rb!.val);
        }
        gpu.destroy();
    }, 120000);
});

describe("GPU band features", async () => {
    const ok = await setupGpu();
    it.skipIf(!ok)("match bandFeatures(playResample(...)) from dsp.ts", async () => {
        const { GpuFeatures } = await import("../src/gpufeat");
        const { bandFeatures, featureConfig, playResample, winOf } = await import("../src/dsp");
        const g = (await GpuFeatures.create())!;
        expect(g).not.toBeNull();
        let seed = 5;
        const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x80000000; };
        const sig = (n: number, sr: number) => Float32Array.from({ length: n }, (_, i) =>
            0.5 * Math.sin(2 * Math.PI * 440 * i / sr) + 0.2 * Math.sin(2 * Math.PI * 5300 * i / sr) * Math.exp(-i / sr * 3) + 0.05 * (rnd() - 0.5));
        for (const [sub, bands, tps] of [[3, 64, 20], [5, 32, 20], [9, 96, 20], [3, 64, 60], [7, 48, 25]]) {
            const cfg = featureConfig(sub, bands, tps), TICK = cfg.tick;
            const jobs = [
                { x: sig(30000, 44100), sr: 44100, pitch: 1, pre: 1 },
                { x: sig(50000, 48000), sr: 48000, pitch: 0.5, pre: 1, maxLen: 12 * TICK + winOf(cfg), nTicks: 12 },
                { x: sig(90000, 44100), sr: 44100, pitch: 2 ** (7 / 12), pre: 1, maxLen: 100 * TICK },
                { x: sig(20, 22050), sr: 22050, pitch: 1.3, pre: 1 },
                { x: new Float32Array(0), sr: 44100, pitch: 1, pre: 1 },
                { x: sig(300000, 44100), sr: 44100, pitch: 2, pre: 0, maxLen: 30 * TICK, nTicks: 7 },
            ];
            const got = await g.run(jobs, cfg);
            jobs.forEach((jb, k) => {
                const want = bandFeatures(playResample(jb.x, jb.sr, jb.pitch, jb.maxLen), cfg, jb.nTicks, jb.pre);
                expect(got[k].length).toBe(want.length);
                let n = 0, d = 0, worst = 0;
                for (let i = 0; i < want.length; i++) {
                    n += (got[k][i] - want[i]) ** 2; d += want[i] ** 2;
                    // compressed values are what the planner compares
                    worst = Math.max(worst, Math.abs(got[k][i] ** 0.25 - want[i] ** 0.25));
                }
                const rel = Math.sqrt(n / (d || 1));
                console.log(`[gpufeat] ${tps} TPS sub ${sub} bands ${bands} job ${k}: rel ${rel.toExponential(2)}, max |dQ| ${worst.toExponential(2)}`);
                expect(rel).toBeLessThan(1e-4);
                expect(worst).toBeLessThan(2e-3);
            });
        }
        // many jobs: split over several dispatches, results stay in order
        const cfg = featureConfig(3, 64), many = Array.from({ length: 2000 }, (_, i) => ({ x: sig(2000 + (i % 37) * 300, 44100), sr: 44100, pitch: 0.5 + (i % 13) / 8, pre: 1, maxLen: 12 * cfg.tick + winOf(cfg), nTicks: 12 }));
        let batches = 0;
        const res = await g.run(many, cfg, () => batches++);
        expect(batches).toBeGreaterThan(1);
        for (const i of [0, 777, 1999]) {
            const jb = many[i], want = bandFeatures(playResample(jb.x, jb.sr, jb.pitch, jb.maxLen), cfg, jb.nTicks, jb.pre);
            let n = 0, d = 0;
            for (let k = 0; k < want.length; k++) { n += (res[i][k] - want[k]) ** 2; d += want[k] ** 2; }
            expect(Math.sqrt(n / d)).toBeLessThan(1e-4);
        }
        g.destroy();
    }, 120000);
});
