// Feature worker: FFT band features off the main thread.
import { bandFeatures, dimOf, FeatureConfig, nTicksFor, outLength, playResample, PRE, Q, winOf } from "./dsp";

export type WorkerReq =
    | { id: number; type: "heads"; x: Float32Array; sr: number; pitches: number[]; cfg: FeatureConfig; W: number }
    | { id: number; type: "full"; x: Float32Array; sr: number; pitch: number; maxTicks: number; cfg: FeatureConfig }
    | { id: number; type: "randfeat"; variant: { x: Float32Array; sr: number; gainPow: number; pitch: number }; cfg: FeatureConfig; tmax: number }
    | { id: number; type: "features"; x: Float32Array; cfg: FeatureConfig; nTicks: number; pre: number };

export type HeadResult = { pitch: number; pow: Float32Array; outLen: number };

function heads(x: Float32Array, sr: number, pitches: number[], cfg: FeatureConfig, W: number): HeadResult[] {
    const dim = dimOf(cfg), out: HeadResult[] = [];
    for (const p of pitches) {
        const nOut = outLength(x.length, sr, p);
        const y = playResample(x, sr, p, W * cfg.tick + winOf(cfg));
        const nt = Math.min(W, nTicksFor(nOut, cfg.tick) + 2);          // pre + natural ticks + post
        const pow = new Float32Array(W * dim);
        pow.set(bandFeatures(y, cfg, nt, PRE));
        out.push({ pitch: p, pow, outLen: nOut });
    }
    return out;
}

function full(x: Float32Array, sr: number, p: number, maxTicks: number, cfg: FeatureConfig): Float32Array {
    const nOut = outLength(x.length, sr, p);
    const nt = Math.min(maxTicks, nTicksFor(nOut, cfg.tick)) + 2;
    const y = playResample(x, sr, p, nt * cfg.tick + winOf(cfg));
    return bandFeatures(y, cfg, nt, PRE);
}

/** Compressed features of one random-sound variant as played (first tmax ticks). */
function randfeat(v: { x: Float32Array; sr: number; gainPow: number; pitch: number }, cfg: FeatureConfig, tmax: number): Float32Array {
    const y = playResample(v.x, v.sr, v.pitch, tmax * cfg.tick);
    const f = bandFeatures(y, cfg, undefined, PRE);
    for (let i = 0; i < f.length; i++) f[i] = (f[i] * v.gainPow) ** Q;
    return f;
}

const ctx = self as unknown as { onmessage: ((e: MessageEvent<WorkerReq>) => void) | null; postMessage: (m: unknown, t?: Transferable[]) => void };

ctx.onmessage = (e) => {
    const m = e.data;
    try {
        if (m.type === "heads") {
            const r = heads(m.x, m.sr, m.pitches, m.cfg, m.W);
            ctx.postMessage({ id: m.id, ok: true, result: r }, r.map((h) => h.pow.buffer));
        } else if (m.type === "full") {
            const r = full(m.x, m.sr, m.pitch, m.maxTicks, m.cfg);
            ctx.postMessage({ id: m.id, ok: true, result: r }, [r.buffer]);
        } else if (m.type === "randfeat") {
            const r = randfeat(m.variant, m.cfg, m.tmax);
            ctx.postMessage({ id: m.id, ok: true, result: r }, [r.buffer]);
        } else if (m.type === "features") {
            const r = bandFeatures(m.x, m.cfg, m.nTicks, m.pre);
            ctx.postMessage({ id: m.id, ok: true, result: r }, [r.buffer]);
        }
    } catch (err) {
        ctx.postMessage({ id: m.id, ok: false, error: String(err) });
    }
};
