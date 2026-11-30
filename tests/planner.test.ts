// Planner on a synthetic dictionary with the CPU engine: the target is a mix of
// dictionary sounds, so the plan must explain most of it and obey the game rules.
import { describe, expect, it } from "vitest";
import { bandFeatures, dimOf, featureConfig, nTicksFor, PRE, TICK } from "../src/dsp";
import { CpuEngine } from "../src/engine";
import { Planner, defaultPlanConfig, Template } from "../src/planner";
import type { SoundGroup } from "../src/catalog";
import { buildTimeline } from "../src/datapack";

function tone(f: number, sec: number, decay: number) {
    const n = Math.round(sec * 44100), x = new Float32Array(n);
    for (let i = 0; i < n; i++) x[i] = 0.5 * Math.sin((2 * Math.PI * f * i) / 44100) * Math.exp(-decay * i / 44100);
    return x;
}

describe("planner (CPU engine)", () => {
    it("reconstructs a mix of dictionary sounds and keeps Minecraft semantics", async () => {
        const cfg = featureConfig(3, 32), D = dimOf(cfg), H = 8;
        const sounds = [tone(220, 0.6, 3), tone(660, 0.3, 8), tone(1500, 1.0, 1.5), tone(330, 0.5, 4)];
        const groups: SoundGroup[] = sounds.map((_, i) => ({ gid: i, variants: [{ file: `s${i}`, volume: 1, pitch: 1, prob: 1, stream: false }], events: [`ev.s${i}.a`, `ev.s${i}.b`], randomScore: 0 }));
        const templates: Template[] = sounds.map((x, i) => ({ tid: i, gid: i, cmdPitch: 1, ampCap: 1, natTicks: nTicksFor(x.length) }));
        const full = sounds.map((x, i) => bandFeatures(x, cfg, templates[i].natTicks + 2, PRE));
        const headPow = new Float32Array(sounds.length * H * D);
        full.forEach((f, k) => headPow.set(f.subarray(0, Math.min(f.length, H * D)), k * H * D));
        const Wp = 4, P = Wp * cfg.bands, pre = new Float32Array(sounds.length * P);
        for (let k = 0; k < sounds.length; k++) {
            let nrm = 0;
            for (let r = 0; r < Wp; r++) for (let b = 0; b < cfg.bands; b++) {
                let s = 0;
                for (let j = 0; j < cfg.sub; j++) s += headPow[k * H * D + r * D + j * cfg.bands + b] ** 0.25;
                pre[k * P + r * cfg.bands + b] = s / cfg.sub; nrm += (s / cfg.sub) ** 2;
            }
            for (let i = 0; i < P; i++) pre[k * P + i] /= Math.sqrt(nrm) + 1e-12;
        }
        // target: a few placements of the dictionary sounds
        const T = 60, target = new Float32Array(T * TICK);
        for (const [k, t, g] of [[0, 2, 0.8], [1, 10, 0.5], [2, 20, 0.6], [3, 31, 0.9], [1, 40, 0.7], [0, 48, 0.4]] as const)
            sounds[k].forEach((v, i) => { if (t * TICK + i < target.length) target[t * TICK + i] += g * v; });
        const R = T + 2;
        const Y = bandFeatures(target, cfg, R, PRE);
        const eng = new CpuEngine();
        await eng.init(Y.map((v) => Math.sqrt(Math.sqrt(v))), R, D, headPow, sounds.length, H, pre, P);
        const fRows = full.map((f) => eng.putFeats(f));
        for (const lookahead of [false, true]) {
        eng.setM(new Float32Array(R * D));
        const pl = new Planner(Y, R, D, templates, groups, eng, async (tid) => ({ feats: full[tid], nRows: full[tid].length / D, fRow: fRows[tid] }),
            { ...defaultPlanConfig, horizon: H, nCandidates: 4, nFine: 4, maxVoices: 3 }, cfg.bands, () => {});
        pl.batch = 8; pl.fineBatch = 4;              // exercise the batched GPU-style paths
        pl.lookahead = lookahead;
        if (lookahead) pl.replaceWave = 8;           // GPU-style: big replace waves, halved on rollback
        if (lookahead) {
            // the first multi-voice wave check fails once: the wave must be rolled back and redone in halves
            const pa = pl as unknown as { semanticsOk: () => boolean };
            const orig = pa.semanticsOk.bind(pl);
            let failed = false;
            pa.semanticsOk = () => { if (!failed) { failed = true; return false; } return orig(); };
        }
        const silence = pl.normLoss();
        await pl.run();
        expect(pl.normLoss()).toBeLessThan(0.35 * silence);
        const atoms = pl.atoms.filter((a) => a.amp > 0 && a.end > a.start);
        expect(atoms.length).toBeGreaterThan(3);
        // voice cap
        for (let t = 0; t < T; t++) expect(atoms.filter((a) => a.start <= t && t < a.end).length).toBeLessThanOrEqual(3);
        // stopsound semantics: a stop of an event cuts every instance alive at that tick
        const tl = buildTimeline(atoms.map((a) => ({ ...a, cmdPitch: 1 })), T);
        for (const a of atoms) {
            const stops = tl.filter((e) => e.action === "stop" && e.event === "minecraft:" + a.event).map((e) => e.tick);
            const nat = a.start + templates[a.tid].natTicks;
            expect(a.end).toBe(Math.min(nat, T, ...stops.filter((s) => a.start < s && s < nat)));
        }
        // the same template never starts twice on one tick
        const seen = new Set(atoms.map((a) => `${a.tid}@${a.start}`));
        expect(seen.size).toBe(atoms.length);
        if (lookahead) { expect(pl.stats.lookaheadUsed + pl.stats.lookaheadDropped).toBeGreaterThan(0); expect(pl.stats.waveRollbacks).toBe(1); }
        console.log(`[planner] look-ahead ${lookahead}: loss ${(pl.normLoss() / silence).toFixed(4)} of silence, ${atoms.length} voices, look-ahead used ${pl.stats.lookaheadUsed} / redone ${pl.stats.lookaheadDropped}, waves redone ${pl.stats.waveRollbacks}`);
        }
    }, 60000);
});

describe("sound event list", () => {
    it("lists start / end seconds and event ids, sorted", async () => {
        const { soundEvents, eventsCsv } = await import("../src/pipeline");
        const ev = soundEvents([
            { start: 20, end: 31, event: "entity.cat.ambient", amp: 0.5 },
            { start: 3, end: 7, event: "block.note_block.harp", amp: 1 },
            { start: 5, end: 9, event: "random.click", amp: 0 },          // dropped by the planner
        ]);
        expect(ev).toEqual([
            { start: 0.15, end: 0.35, sound: "minecraft:block.note_block.harp" },
            { start: 1, end: 1.55, sound: "minecraft:entity.cat.ambient" },
        ]);
        expect(eventsCsv(ev)).toBe("start,end,sound\n0.15,0.35,minecraft:block.note_block.harp\n1.00,1.55,minecraft:entity.cat.ambient\n");
        // other tick rates: seconds = tick / tps, 4 decimals unless the tick is exact in 2
        const ev60 = soundEvents([{ start: 20, end: 31, event: "entity.cat.ambient", amp: 0.5 }], 60);
        expect(ev60[0].end).toBeCloseTo(31 / 60, 9);
        expect(eventsCsv(ev60, 60)).toBe("start,end,sound\n0.3333,0.5167,minecraft:entity.cat.ambient\n");
        expect(eventsCsv(soundEvents([{ start: 20, end: 31, event: "x", amp: 1 }], 50), 50)).toBe("start,end,sound\n0.40,0.62,minecraft:x\n");
    });
});
