// ?selftest: run every engine kernel on random data with WebGPU and the CPU
// engine and compare the results.
import { CpuEngine, GpuEngine, CoarseItem, RowItem } from "./engine";

export async function selftest(log: (s: string) => void) {
    const gpu = await GpuEngine.create();
    if (!gpu) { log("[selftest] WebGPU not available"); return; }
    const cpu = new CpuEngine();
    let seed = 7;
    const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x80000000; };
    const R = 90, D = 192, K = 300, W = 12, P = 256;
    const Yc = Float32Array.from({ length: R * D }, () => rnd() * 0.3);
    const M = Float32Array.from({ length: R * D }, () => rnd() * 0.002);
    const head = Float32Array.from({ length: K * W * D }, () => rnd() * 0.003);
    const pre = Float32Array.from({ length: K * P }, () => rnd() - 0.5);
    for (const e of [gpu, cpu]) { await e.init(Yc, R, D, head, K, W, pre, P); e.setM(M); }
    const cmp = (name: string, a: Float32Array, b: Float32Array) => {
        let num = 0, den = 0, worst = 0;
        for (let i = 0; i < a.length; i++) { num += (a[i] - b[i]) ** 2; den += b[i] ** 2; worst = Math.max(worst, Math.abs(a[i] - b[i])); }
        const rel = Math.sqrt(num / (den || 1));
        log(`[selftest] ${name}: n=${a.length} rel.err=${rel.toExponential(2)} max.abs=${worst.toExponential(2)} ${rel < 1e-4 ? "OK" : "MISMATCH"}`);
        return rel < 1e-4;
    };
    let ok = true;
    const rv = Float32Array.from({ length: 5 * P }, () => rnd());
    ok = cmp("prefilter", await gpu.prefilter(rv, 5), await cpu.prefilter(rv, 5)) && ok;
    const items: CoarseItem[] = Array.from({ length: 400 }, () => ({ t: Math.floor(rnd() * (R - 2)), k: Math.floor(rnd() * K), rows: 2 + Math.floor(rnd() * 14), maxCommit: Math.floor(rnd() * 10), cap: 0.3 + rnd() * 0.7 }));
    const gains = Float32Array.from({ length: 10 }, (_, i) => 10 ** (-4 * i / 20));
    const p = { H: W, over: 2, playCost: 0.01, stopCost: 0.005 };
    const g = await gpu.coarse(items, gains, p), c = await cpu.coarse(items, gains, p);
    ok = cmp("coarse values", g.val, c.val) && ok;
    let cm = 0;
    for (let i = 0; i < g.commit.length; i++) if (g.commit[i] !== c.commit[i]) cm++;
    log(`[selftest] coarse commits: ${cm} of ${g.commit.length} differ ${cm <= g.commit.length * 0.01 ? "OK" : "MISMATCH"}`);
    const feats = Float32Array.from({ length: 40 * D }, () => rnd() * 0.004);
    const fg = gpu.putFeats(feats), fc = cpu.putFeats(feats);
    const amps = Float32Array.from([0, 0.5, 1, -0.3, 0.2]);
    const ri: RowItem[] = [{ fRow: fg, mRow: 3, nRows: 30, ampOff: 0, nAmps: 3, outOff: 0 }, { fRow: fg + 5, mRow: 50, nRows: 35, ampOff: 2, nAmps: 3, outOff: 90 }];
    const rc: RowItem[] = ri.map((x) => ({ ...x, fRow: x.fRow - fg + fc }));
    ok = cmp("rowLoss", await gpu.rowLoss(ri, amps, 195, 2), await cpu.rowLoss(rc, amps, 195, 2)) && ok;
    // timing
    const big: CoarseItem[] = Array.from({ length: 40 * 256 }, () => ({ t: Math.floor(rnd() * (R - 2)), k: Math.floor(rnd() * K), rows: 14, maxCommit: 9, cap: 1 }));
    let t0 = performance.now();
    await gpu.coarse(big, gains, p);
    const tg = performance.now() - t0;
    t0 = performance.now();
    await cpu.coarse(big.slice(0, 1024), gains, p);
    const tc = (performance.now() - t0) * (big.length / 1024);
    log(`[selftest] coarse ${big.length} items x 10 gains: WebGPU ${tg.toFixed(1)} ms, CPU ~${tc.toFixed(0)} ms (x${(tc / tg).toFixed(0)})`);
    log(`[selftest] ${ok ? "ALL OK" : "FAILED"} (${gpu.label})`);
    gpu.destroy();
}
