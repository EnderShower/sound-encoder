// Time-domain preview (what the client would mix) and metrics.
import { playResample, Q, TICK } from "./dsp";
import { clampPitch, SoundGroup } from "./catalog";

export interface PreviewAtom { gid: number; cmdPitch: number; amp: number; start: number; end: number }

/** Mix the chosen oggs as scheduled: random events draw a weighted variant per
 * play; resample at clamp(cmd_pitch * entry_pitch); gain min(1, cmd_vol * entry_vol);
 * truncated at the stop tick (or the final stop-all at nTicks). */
export function renderPreview(atoms: PreviewAtom[], groups: SoundGroup[], audio: (file: string) => { x: Float32Array; sr: number },
                                                            nTicks: number, rnd: () => number, tick = TICK): Float32Array {
    const out = new Float64Array(nTicks * tick);
    for (const a of atoms) {
        if (a.amp <= 0 || a.end <= a.start) continue;
        const g = groups[a.gid];
        let k = 0;
        if (g.variants.length > 1) {
            const tot = g.variants.reduce((s, v) => s + v.prob, 0);
            let r = rnd() * tot;
            for (k = 0; k < g.variants.length - 1; k++) { r -= g.variants[k].prob; if (r < 0) break; }
        }
        const v = g.variants[k];
        const { x, sr } = audio(v.file);
        const s0 = a.start * tick, s1 = a.end * tick;
        const y = playResample(x, sr, clampPitch(a.cmdPitch * v.pitch), s1 - s0);
        const gain = Math.min(1, a.amp * v.volume);
        for (let i = 0; i < y.length && s0 + i < out.length; i++) out[s0 + i] += gain * y[i];
    }
    return Float32Array.from(out);
}

function lsdDb(P: ArrayLike<number>, R: ArrayLike<number>, rows: number, cols: number, floor: number): number {
    let tot = 0, n = 0;
    for (let r = 0; r < rows; r++) {
        let s = 0;
        for (let c = 0; c < cols; c++) {
            const a = 10 * Math.log10(Math.max(P[r * cols + c], floor)), b = 10 * Math.log10(Math.max(R[r * cols + c], floor));
            s += (a - b) ** 2;
        }
        tot += Math.sqrt(s / cols); n++;
    }
    return n ? tot / n : NaN;
}

export interface BandMetrics { lsd_db: number; spectral_convergence: number; compressed_loss: number; envelope_db_corr: number }

export function bandMetrics(Y: Float32Array, P: Float32Array, rows: number, cols: number, over = 2): BandMetrics {
    let ymax = 0;
    for (const v of Y) ymax = Math.max(ymax, v);
    const floor = ymax * 1e-8 + 1e-20;
    let nd = 0, ny = 0, lnum = 0, lden = 0;
    for (let i = 0; i < Y.length; i++) {
        const my = Math.sqrt(Y[i]), mp = Math.sqrt(P[i]);
        nd += (my - mp) ** 2; ny += my * my;
        const yc = Y[i] ** Q, pc = P[i] ** Q, e = pc - yc;
        lnum += e > 0 ? over * e * e : e * e; lden += yc * yc;
    }
    const ly: number[] = [], lp: number[] = [];
    for (let r = 0; r < rows; r++) {
        let sy = 0, sp = 0;
        for (let c = 0; c < cols; c++) { sy += Y[r * cols + c]; sp += P[r * cols + c]; }
        ly.push(10 * Math.log10(sy + floor)); lp.push(10 * Math.log10(sp + floor));
    }
    const corr = (a: number[], b: number[]) => {
        const ma = a.reduce((s, v) => s + v, 0) / a.length, mb = b.reduce((s, v) => s + v, 0) / b.length;
        let sab = 0, saa = 0, sbb = 0;
        for (let i = 0; i < a.length; i++) { sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma) ** 2; sbb += (b[i] - mb) ** 2; }
        return saa > 1e-9 && sbb > 1e-9 ? sab / Math.sqrt(saa * sbb) : 0;
    };
    return {
        lsd_db: lsdDb(Y, P, rows, cols, floor),
        spectral_convergence: Math.sqrt(nd) / (Math.sqrt(ny) + 1e-20),
        compressed_loss: lnum / (lden + 1e-20),
        envelope_db_corr: rows > 2 ? corr(ly, lp) : 0,
    };
}

/** 16-bit PCM WAV for the audio players / downloads. */
export function wav(x: Float32Array, sr = 44100): Blob {
    const buf = new ArrayBuffer(44 + x.length * 2), dv = new DataView(buf);
    const s = (o: number, t: string) => { for (let i = 0; i < t.length; i++) dv.setUint8(o + i, t.charCodeAt(i)); };
    s(0, "RIFF"); dv.setUint32(4, 36 + x.length * 2, true); s(8, "WAVE"); s(12, "fmt ");
    dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true); dv.setUint32(24, sr, true);
    dv.setUint32(28, sr * 2, true); dv.setUint16(32, 2, true); dv.setUint16(34, 16, true); s(36, "data"); dv.setUint32(40, x.length * 2, true);
    let peak = 0;
    for (const v of x) peak = Math.max(peak, Math.abs(v));
    const g = peak > 1 ? 1 / peak : 1;
    for (let i = 0; i < x.length; i++) dv.setInt16(44 + i * 2, Math.max(-32768, Math.min(32767, Math.round(x[i] * g * 32767))), true);
    return new Blob([buf], { type: "audio/wav" });
}
