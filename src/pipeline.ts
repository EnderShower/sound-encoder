// End-to-end pipeline: prepare a version's sound dictionary once, then convert
// clips.
import { AssetSource, decodeInput, decodeOgg, Decoded, mapLimit, oggInfo } from "./assets";
import { ampCap, Catalog, CatalogStats, effPitches, isRandom, pitchGrid, pitchKey, SoundGroup } from "./catalog";
import { dimOf, outLength, variantDistance, winOf, featureConfig, FeatureConfig, nTicksFor, PRE, Q, SR, TICK } from "./dsp";
import type { Engine } from "./engine";
import { kvGetMany, kvPutMany } from "./kv";
import { Planner, PlanConfig, defaultPlanConfig, Template, Atom } from "./planner";
import { FeaturePool } from "./pool";
import { maxOf, yieldToPage } from "./util";
import { FeatJob, GpuFeatures } from "./gpufeat";
import { bandMetrics, BandMetrics, renderPreview } from "./render";
import { buildTimeline, chooseSource, fnBase, PackFS, TimelineEvent, validatePack, writeClip, writeMachineFunctions } from "./datapack";
import * as oc from "./onecommand";
import { t } from "./i18n";

export interface Options {
    pitchSteps: string; randomThreshold: number; includeMusic: boolean; includeStreams: boolean; allowStereo: boolean;
    volumeBoost: boolean; maxSoundSeconds: number; sub: number; bands: number; horizon: number;
    /** game ticks per second the playback runs at (the world needs /tick rate <tps>); must divide 44100 */
    tps: number;
    candidates: number; fine: number; over: number;
    /** penalties per playsound / stopsound in COST_UNIT (x the target's mean energy per tick) */
    playCost: number; stopCost: number;
    rounds: number; replacePasses: number;
    maxVoices: number; maxPlaysPerTick: number; targetPeak: number; seed: number;
    format: "datapack" | "onecommand" | "both" | "events"; oneCommandMode: "global" | "item" | "both"; source: string;
    /** give_machine: 0 = every part at once, n = iterator handing out n parts per call */
    machineChunk: number;
    /** machine part items (format "both"): placed one by one, or thrown at an installer built by part 1 */
    installMode: oc.InstallMode;
    /** where the data pack's functions go: "<namespace>:" or "<namespace>:<folder>/" */
    functionPath: string; cooldown: number; reuse: "restart" | "overlap";
}

export const defaultOptions: Options = {
    pitchSteps: "-12:12:1", randomThreshold: 0, includeMusic: false, includeStreams: false, allowStereo: false,
    volumeBoost: true, maxSoundSeconds: 12, sub: 3, bands: 64, horizon: 12, tps: 20,
    candidates: 256, fine: 10, over: 1, playCost: 2, stopCost: 1, rounds: 2, replacePasses: 1,
    maxVoices: 48, maxPlaysPerTick: 12, targetPeak: 0.9, seed: 0,
    format: "datapack", oneCommandMode: "global", machineChunk: 0, installMode: "direct", source: "auto", functionPath: "soundencoder:", cooldown: 10, reuse: "restart",
};

/** playCost / stopCost unit: the stop cost default (1 = 0.001 x mean energy per tick) */
export const COST_UNIT = 0.001;

export { yieldToPage } from "./util";

export type Log = (s: string) => void;
export type Progress = (what: string, done: number, total: number) => void;

export interface Prepared {
    key: string; cfg: FeatureConfig; catalog: Catalog; groups: SoundGroup[]; usable: SoundGroup[]; stats: CatalogStats;
    pitches: number[]; templates: Template[]; parts: { file: string; pitch: number; wgt: number }[][];
    headPow: Float32Array; pre: Float32Array; P: number; H: number;
    audio: Map<string, Decoded>; fullCache: Map<string, Float32Array>; allowed: Map<string, number>; known: Set<string>;
}

/** Feature settings for comparing random-sound variants (fixed, so the cached scores outlive option changes). */
const RAND_CFG = featureConfig(3, 64);

/** Options that change a clip's plan (the rest only shape the outputs written from it). */
export function planKey(o: Options) {
    const { format, oneCommandMode, machineChunk, installMode, source, functionPath, cooldown, reuse, ...plan } = o;
    void [format, oneCommandMode, machineChunk, installMode, source, functionPath, cooldown, reuse];
    return plan;
}

/** Options that change the sound dictionary (a new prepare() is needed when they change). */
export function prepareKey(version: string, o: Options) {
    return JSON.stringify([version, o.pitchSteps, o.randomThreshold, o.includeMusic, o.includeStreams, o.allowStereo, o.volumeBoost, o.maxSoundSeconds, o.sub, o.bands, o.horizon, o.tps]);
}

/** Planner horizon in ticks: the option counts 20 TPS ticks, so it covers the same time at any TPS (GPU limit 64). */
export const horizonTicks = (o: Options) => Math.max(1, Math.min(64, Math.round((o.horizon * o.tps) / 20)));

export async function prepare(version: string, src: AssetSource, o: Options, pool: FeaturePool, log: Log, progress: Progress, signal?: AbortSignal, gpuFeat: GpuFeatures | null = null): Promise<Prepared> {
    const stop = () => { if (signal?.aborted) throw new DOMException("cancelled", "AbortError"); };
    const t0 = performance.now();
    const cfg = featureConfig(o.sub, o.bands, o.tps);
    const D = dimOf(cfg), H = horizonTicks(o);
    log(`[assets] ${src.label}`);
    const sounds = await src.sounds();
    const hasFile = (src as { has?: (r: string) => boolean }).has?.bind(src);
    let catalog = new Catalog(sounds as never, hasFile);
    let { groups, stats } = catalog.buildGroups(o.includeMusic, o.includeStreams);
    log(`[catalog] ${JSON.stringify(stats)}`);

    // random-sound similarity scores, cached per version (fixed feature settings, so
    // changing sub/bands keeps the cache). A negative value -s means "at least s":
    // the comparison stopped once the variants were clearly too different.
    const sigOf = (g: SoundGroup) => g.variants.map((v) => `${v.file}:${v.volume.toFixed(4)}:${v.pitch.toFixed(4)}`).join("|");
    const rkey = (g: SoundGroup) => `randsim2|${version}|${sigOf(g)}`;
    const randomGroups = o.randomThreshold > 0 ? groups.filter(isRandom) : [];
    const cachedRaw = await kvGetMany<number>(randomGroups.map(rkey));
    const cachedScores = new Map([...cachedRaw].filter(([, v]) => v >= 0 || -v > o.randomThreshold).map(([k, v]) => [k, Math.abs(v)]));
    const todoRandom = randomGroups.filter((g) => !cachedScores.has(rkey(g)));
    for (const g of randomGroups) if (cachedScores.has(rkey(g))) g.randomScore = cachedScores.get(rkey(g))!;

    // download (cached in the browser) everything the dictionary may need
    const need = new Set<string>();
    for (const g of groups) {
        if (!isRandom(g) || todoRandom.includes(g) || (o.randomThreshold > 0 && g.randomScore <= o.randomThreshold))
            g.variants.forEach((v) => need.add(v.file));
    }
    const files = [...need].sort();
    const bytes = new Map<string, ArrayBuffer>();
    const missing = new Set<string>();
    const tDl = performance.now();
    let nBytes = 0;
    await mapLimit(files, 16, async (rel) => {
        stop();
        try { const b = await src.ogg(rel); bytes.set(rel, b); nBytes += b.byteLength; } catch { missing.add(rel); }
    }, (d) => progress(t("사운드 다운로드"), d, files.length));
    log(`[assets] ${files.length} sound files (${(nBytes / 1e6).toFixed(1)} MB) in ${((performance.now() - tDl) / 1000).toFixed(1)}s`);
    if (missing.size) {
        log(`[assets] WARNING: ${missing.size} files unavailable, their events are excluded`);
        catalog = new Catalog(sounds as never, (r) => !missing.has(r) && (hasFile ? hasFile(r) : true));
        ({ groups, stats } = catalog.buildGroups(o.includeMusic, o.includeStreams));
        for (const g of groups) if (isRandom(g)) g.randomScore = cachedScores.get(rkey(g)) ?? 0;
    }

    const audio = new Map<string, Decoded>();
    const decode = async (rel: string) => {
        let a = audio.get(rel);
        if (!a) { a = await decodeOgg(bytes.get(rel)!); audio.set(rel, a); }
        return a;
    };

    // GPU band features (same numbers as the workers); any GPU failure falls back to the workers
    let gpu = gpuFeat && GpuFeatures.supports(RAND_CFG) ? gpuFeat : null;
    const onGpu = async <T>(f: () => Promise<T>): Promise<T | null> => {
        try { return await f(); } catch (e) { log(`[gpu] feature extraction failed (${e}); using the CPU workers`); gpu = null; return null; }
    };

    // random groups: decode, score, keep the audio only if the group is usable
    if (o.randomThreshold > 0) {
        const todo = groups.filter((g) => isRandom(g) && !cachedScores.has(rkey(g)));
        const cap = o.randomThreshold;
        const tR = performance.now();
        let tLog = tR, decoded = 0, nVar = 0, nDone = 0;
        if (todo.length) log(`[random] comparing variants of ${todo.length} random sound groups on ${gpu ? "WebGPU" : "CPU workers"} (once per version; saved in the browser) ...`);
        const fresh: [string, number][] = [];
        // only the first TMAX ticks are compared, so only that much audio is decoded into the jobs
        const TMAX = 100, dim = dimOf(RAND_CFG);
        type V = SoundGroup["variants"][number];
        const featMany = async (vs: V[]): Promise<Float32Array[]> => {
            const xs = await Promise.all(vs.map(async (v) => {
                const a = await decodeOgg(bytes.get(v.file)!);
                const pitch = Math.min(2, Math.max(0.5, v.pitch));
                const n = Math.floor((TMAX * RAND_CFG.tick - 1) * (pitch * a.sr) / SR) + 2;
                decoded++;
                return { x: a.x.slice(0, n), sr: a.sr, gainPow: v.volume ** 2, pitch };
            }));
            stop();
            const g = gpu;
            const fs = g && await onGpu(() => g.run(xs.map((v) => ({ x: v.x, sr: v.sr, pitch: v.pitch, maxLen: TMAX * RAND_CFG.tick, pre: PRE })), RAND_CFG));
            if (!fs) return Promise.all(xs.map((v) => pool.randfeat(v, RAND_CFG, TMAX)));
            fs.forEach((f, i) => { const gp = xs[i].gainPow; for (let k = 0; k < f.length; k++) f[k] = (f[k] * gp) ** Q; });
            return fs;
        };
        // groups in chunks, variant by variant: a group stops at the first variant too
        // different from the ones before (most are rejected after two or three decodes);
        // each round's variants of the whole chunk go out as one batch
        const chunks: SoundGroup[][] = [];
        const CH = gpu ? 48 : 8;               // the GPU wants big batches, the workers want many in flight
        for (let i = 0; i < todo.length; i += CH) chunks.push(todo.slice(i, i + CH));
        await mapLimit(chunks, gpu ? 3 : Math.max(4, pool.size * 2), async (gs) => {
            stop();
            const fs = new Map<SoundGroup, Float32Array[]>(), sc = new Map<SoundGroup, number>();
            const first = await featMany(gs.flatMap((g) => g.variants.slice(0, 2)));
            gs.forEach((g, i) => { fs.set(g, [first[2 * i], first[2 * i + 1]]); sc.set(g, variantDistance(first[2 * i], first[2 * i + 1], dim)); });
            for (let r = 2; ; r++) {
                const act = gs.filter((g) => sc.get(g)! <= cap && r < g.variants.length);
                if (!act.length) break;
                const next = await featMany(act.map((g) => g.variants[r]));
                act.forEach((g, i) => {
                    let s = sc.get(g)!;
                    for (const e of fs.get(g)!) s = Math.max(s, variantDistance(e, next[i], dim));
                    fs.get(g)!.push(next[i]); sc.set(g, s);
                });
            }
            for (const g of gs) {
                const s = sc.get(g)!;
                g.randomScore = s;
                nVar += g.variants.length;
                fresh.push([rkey(g), s > cap && fs.get(g)!.length < g.variants.length ? -s : s]);
            }
            if (fresh.length >= 200) await kvPutMany(fresh.splice(0));
            nDone += gs.length;
            const el = (performance.now() - tR) / 1000;
            progress(el > 3 ? t("랜덤 사운드 비교 (남은 시간 약 {s}초)", { s: Math.ceil((el / nDone) * (todo.length - nDone)) }) : t("랜덤 사운드 비교"), nDone, todo.length);
            if (performance.now() - tLog > 5000 && nDone < todo.length) { tLog = performance.now(); log(`[random] ${nDone}/${todo.length} groups, ${el.toFixed(0)}s`); }
        });
        await kvPutMany(fresh);
        if (todo.length) log(`[random] done in ${((performance.now() - tR) / 1000).toFixed(1)}s (decoded ${decoded} of ${nVar} variants)`);
    }
    let usable = groups.filter((g) => !isRandom(g) || (o.randomThreshold > 0 && g.randomScore <= o.randomThreshold));
    if (!o.allowStereo) {
        const n0 = usable.length;
        usable = usable.filter((g) => g.variants.every((v) => (oggInfo(bytes.get(v.file)!)?.channels ?? 1) === 1));
        log(`[catalog] excluded ${n0 - usable.length} groups with stereo files (non-positional in game)`);
    }
    const nRand = usable.filter(isRandom).length;
    log(`[catalog] usable groups: ${usable.length} (${nRand} random groups under threshold ${o.randomThreshold})`);

    // decode the usable files
    const useFiles = [...new Set(usable.flatMap((g) => g.variants.map((v) => v.file)))].sort();
    await mapLimit(useFiles, 8, async (rel) => { stop(); await decode(rel); }, (d) => progress(t("디코딩"), d, useFiles.length));
    bytes.clear();

    // heads of every (file, effective pitch)
    const pitches = pitchGrid(o.pitchSteps);
    const needP = new Map<string, Set<number>>();
    for (const g of usable) for (const c of pitches) g.variants.forEach((v, i) => {
        if (!needP.has(v.file)) needP.set(v.file, new Set());
        needP.get(v.file)!.add(effPitches(g, c)[i]);
    });
    const heads = new Map<string, { pow: Float32Array; outLen: number }>();
    const hfiles = [...needP.keys()];
    const tH = performance.now();
    const hg = gpu && GpuFeatures.supports(cfg) ? gpu : null;
    if (hg) {
        const jobs: FeatJob[] = [], keys: { key: string; outLen: number }[] = [];
        for (const rel of hfiles) {
            const a = audio.get(rel)!;
            for (const p of needP.get(rel)!) {
                const outLen = outLength(a.x.length, a.sr, p);
                jobs.push({ x: a.x, sr: a.sr, pitch: p, maxLen: H * cfg.tick + winOf(cfg), nTicks: Math.min(H, nTicksFor(outLen, cfg.tick) + 2), pre: PRE });
                keys.push({ key: `${rel}|${pitchKey(p)}`, outLen });
            }
        }
        const res = await onGpu(() => hg.run(jobs, cfg, (d) => progress(t("특징 추출 (WebGPU)"), d, jobs.length)));
        res?.forEach((r, i) => { const pow = new Float32Array(H * D); pow.set(r); heads.set(keys[i].key, { pow, outLen: keys[i].outLen }); });
    }
    if (!heads.size) await mapLimit(hfiles, Math.max(2, pool.size * 2), async (rel) => {
        stop();
        const a = audio.get(rel)!;
        const res = await pool.heads(a.x, a.sr, [...needP.get(rel)!], cfg, H);
        for (const h of res) heads.set(`${rel}|${pitchKey(h.pitch)}`, { pow: h.pow, outLen: h.outLen });
    }, (d) => progress(t("특징 추출"), d, hfiles.length));
    log(`[features] ${heads.size} sound heads on ${hg && gpu ? "WebGPU" : "CPU workers"} in ${((performance.now() - tH) / 1000).toFixed(1)}s`);

    // templates: (group, command pitch) -> weighted variant heads
    const maxTicks = Math.round(o.maxSoundSeconds * o.tps);
    const templates: Template[] = [];
    const parts: { file: string; pitch: number; wgt: number }[][] = [];
    for (const g of usable) {
        const cap = ampCap(g, o.volumeBoost);
        if (cap <= 0) continue;
        const seen = new Set<string>();
        for (const c of pitches) {
            const effs = effPitches(g, c);
            const sig = effs.join(",");
            if (seen.has(sig)) continue;
            seen.add(sig);
            let nat = 0, ok = true, anyLen = false;
            const ps: { file: string; pitch: number; wgt: number }[] = [];
            g.variants.forEach((v, i) => {
                const h = heads.get(`${v.file}|${pitchKey(effs[i])}`);
                if (!h) { ok = false; return; }
                ps.push({ file: v.file, pitch: effs[i], wgt: v.prob * v.volume ** 2 });
                nat = Math.max(nat, nTicksFor(h.outLen, cfg.tick));
                if (h.outLen > 0) anyLen = true;
            });
            if (!ok || nat > maxTicks || !anyLen) continue;
            templates.push({ tid: templates.length, gid: g.gid, cmdPitch: c, ampCap: cap, natTicks: nat });
            parts.push(ps);
        }
    }
    const K = templates.length, B = cfg.bands, sub = cfg.sub, Wp = Math.min(4, H), P = Wp * B;
    const headPow = new Float32Array(K * H * D);
    const pre = new Float32Array(K * P);
    parts.forEach((ps, k) => {
        const base = k * H * D;
        for (const p of ps) {
            const h = heads.get(`${p.file}|${pitchKey(p.pitch)}`)!.pow;
            for (let i = 0; i < H * D; i++) headPow[base + i] += p.wgt * h[i];
        }
        let nrm = 0;
        for (let r = 0; r < Wp; r++)
            for (let b = 0; b < B; b++) {
                let s = 0;
                for (let j = 0; j < sub; j++) s += headPow[base + r * D + j * B + b] ** Q;
                pre[k * P + r * B + b] = s / sub;
                nrm += (s / sub) ** 2;
            }
        nrm = Math.sqrt(nrm) + 1e-12;
        for (let i = 0; i < P; i++) pre[k * P + i] /= nrm;
    });
    heads.clear();
    log(`[prepare] done in ${((performance.now() - t0) / 1000).toFixed(1)}s`);
    log(`[dict] ${K} templates (${usable.length} groups x ${pitches.length} pitches), heads ${(headPow.byteLength / 1e6).toFixed(0)} MB`);
    const allowed = new Map<string, number>();
    for (const g of usable) for (const e of g.events) allowed.set(e, ampCap(g, o.volumeBoost));
    return {
        key: prepareKey(version, o), cfg, catalog, groups, usable, stats, pitches, templates, parts, headPow, pre, P, H, audio,
        fullCache: new Map(), allowed, known: new Set(Object.keys(catalog.raw)),
    };
}

// ---------------------------------------------------------------------------

export interface SoundEvent { start: number; end: number; sound: string }

/** Every voice of the plan as start / end time (seconds, on the tps grid) and sound event id. */
export function soundEvents(atoms: { start: number; end: number; event: string; amp: number }[], tps = 20): SoundEvent[] {
    return atoms.filter((a) => a.amp > 0 && a.end > a.start)
        .map((a) => ({ start: a.start / tps, end: a.end / tps, sound: "minecraft:" + a.event }))
        .sort((a, b) => a.start - b.start || a.end - b.end || (a.sound < b.sound ? -1 : a.sound > b.sound ? 1 : 0));
}

export function eventsCsv(ev: SoundEvent[], tps = 20): string {
    const nd = 100 % tps ? 4 : 2;          // ticks of 20 / 25 / 50 / 100 TPS are exact in 2 decimals
    return "start,end,sound\n" + ev.map((e) => `${e.start.toFixed(nd)},${e.end.toFixed(nd)},${e.sound}`).join("\n") + "\n";
}

/** The expensive part of a conversion (decode, plan, preview, metrics); outputs are written from it. */
export interface ClipPlan {
    durationS: number; ticks: number; planS: number;
    metrics: BandMetrics;
    counts: { plays: number; stops: number; uniqueEvents: number; maxVoices: number };
    timeline: TimelineEvent[]; target: Float32Array; preview: Float32Array;
    /** version-independent output: one entry per played sound */
    events: SoundEvent[];
}

export interface ClipResult extends ClipPlan {
    name: string; source: string; timeS: number;
    oneCommand: { mode: string; parts: oc.OCPart[]; info: oc.OCInfo }[]; errors: string[];
    /** true when the plan was reused from an earlier run with the same file and settings */
    reused: boolean;
    /** tick rate it was made for */
    tps: number;
}

/**
 * Convert one clip and write its outputs (data pack / one-command) into `pack`.
 * With `reuse` (the plan of an earlier run with the same file and settings) only the
 * outputs are written again - the data pack is rebuilt on every run.
 */
export async function runClip(pr: Prepared, eng: Engine, pool: FeaturePool, clip: { name: string; data: () => Promise<ArrayBuffer> },
    o: Options, pack: PackFS | null, assigned: Record<string, string>, version: { dp: number; dpMinor: number },
    log: Log, signal?: AbortSignal, progress?: Progress, reuse?: ClipPlan): Promise<ClipResult> {
    const t0 = performance.now();
    if (reuse) log(`[skip] ${t("{c}: 같은 파일 · 같은 설정으로 이미 변환했습니다 - 변환을 건너뛰고 출력만 다시 만듭니다", { c: clip.name })}`);
    const plan = reuse ?? await planClip(pr, eng, pool, clip, o, log, signal, progress);
    const tl = plan.timeline, { metrics } = plan;
    const errors: string[] = [];
    // the outputs take a few seconds for long clips: give the page a frame between steps
    const breathe = (what: string) => { progress?.(`${clip.name}: ${what}`, 0, 0); return yieldToPage(); };
    await breathe(t("출력 생성"));
    const withPack = o.format === "datapack" || o.format === "both";
    if (o.format !== "events" && !tl.some((e) => e.action === "play"))
        throw new Error(t("{c}: 재생할 사운드가 하나도 없습니다 (입력이 무음이거나 너무 작습니다). 데이터팩·원커맨드를 만들 수 없습니다.", { c: clip.name }));
    let source = o.source;
    if (source === "auto") {
        source = chooseSource(withPack ? pack : null, clip.name, assigned, log, o.functionPath);
        log(`[source] clip '${clip.name}' uses sound category '${source}'`);
    }
    assigned[clip.name] = source;
    const ocs: ClipResult["oneCommand"] = [];
    if (o.format === "onecommand" || o.format === "both") {
        for (const mode of o.oneCommandMode === "both" ? ["global", "item"] : [o.oneCommandMode]) {
            // drop install needs the part items of the data pack (give_machine)
            await breathe(t("원커맨드 장치 ({m})", { m: mode }));
            const { parts, info } = oc.build(tl, clip.name, source, mode, o.cooldown, undefined, undefined, undefined, o.format === "both" ? o.installMode : "direct");
            errors.push(...oc.verify(parts).map((e) => `one-command ${mode}: ${e}`));
            ocs.push({ mode, parts, info });
            log(`[one-command] ${mode}${info.install === "drop" ? ` (${t("드롭 설치")})` : ""}: ${parts.length} part(s), ${info.commandBlocksTotal} command blocks, chain ${info.chainDims.x}x${info.chainDims.z}x${info.chainDims.y}, ${info.shellColor} shell ${info.footprint.x}x${info.footprint.z}x${info.footprint.y}`);
        }
    }
    if (o.tps !== 20 && o.format !== "events") log(`[tps] ${t("{tps} TPS용입니다: 재생 전에 월드에서 /tick rate {tps} 를 실행하세요 (되돌리기: /tick rate 20)", { tps: o.tps })}`);
    if (withPack && pack) {
        await breathe(t("데이터팩"));
        writeClip(pack, o.functionPath, { name: clip.name, source, cooldown: o.cooldown, reuse: o.reuse, tps: o.tps }, tl,
            "Sound events made by Sound Encoder for Minecraft (sound-encoder)", version.dp, version.dpMinor);
        if (ocs.length) {
            const gives = ocs.map(({ mode, parts, info }) => oc.giveLines(parts, clip.name, mode, info));
            const modes = new Map(ocs.map(({ mode, info }, i) => [mode, [gives[i], oc.buildLines(info)] as [string[], string[]]]));
            writeMachineFunctions(pack, o.functionPath, clip.name, modes, o.machineChunk);
            await breathe(t("데이터팩 검사"));
            ocs.forEach(({ mode, parts }, i) => errors.push(...oc.verifyGive(gives[i], parts).map((e) => `give ${mode}: ${e}`)));
        }
        const api = (p: string) => `#${fnBase(o.functionPath).R}clips/${clip.name}/${p}`;
        const mApi = !ocs.length ? [] : o.machineChunk ? [api("give_machine/next"), api("give_machine/reset")] : [api("give_machine")];
        log(`[datapack] /function ${[api("play"), api("stop"), api("give_item"), ...mApi, ...(ocs.length ? [api("build_machine")] : [])].join("  ")}`);
        const ve = validatePack(pack, o.functionPath, pr.allowed, pr.known, new Set([clip.name]), o.source === "auto");
        errors.push(...ve);
        log(`[datapack] ${ve.length ? `${ve.length} validation errors, first: ${ve[0]}` : "OK"}`);
    }
    const res: ClipResult = { ...plan, name: clip.name, source, timeS: (performance.now() - t0) / 1000, oneCommand: ocs, errors, reused: !!reuse, tps: o.tps };
    if (!reuse) {
        log(`[result] plays=${plan.counts.plays} stops=${plan.counts.stops} unique_events=${plan.counts.uniqueEvents} max_voices=${plan.counts.maxVoices}`);
        log(`[result] preview vs target: LSD=${metrics.lsd_db.toFixed(2)} dB  SC=${metrics.spectral_convergence.toFixed(3)}  loss=${metrics.compressed_loss.toFixed(3)}  env_corr=${metrics.envelope_db_corr.toFixed(3)}`);
    }
    log(`[done] ${res.timeS.toFixed(1)}s for this clip`);
    return res;
}

/** Decode, plan, render the preview and measure it. */
async function planClip(pr: Prepared, eng: Engine, pool: FeaturePool, clip: { name: string; data: () => Promise<ArrayBuffer> },
    o: Options, log: Log, signal?: AbortSignal, progress?: Progress): Promise<ClipPlan> {
    const t0 = performance.now();
    const cfg = pr.cfg, D = dimOf(cfg);
    let x = await decodeInput(await clip.data());
    let m = 0;
    for (const v of x) m = Math.max(m, Math.abs(v));
    if (m > 0 && o.targetPeak > 0) x = x.map((v) => (v * o.targetPeak) / m);
    const T = nTicksFor(x.length, cfg.tick), R = T + 2;
    const Y = await pool.features(x, cfg, R, PRE);
    log(`[input] ${clip.name}: ${(x.length / SR).toFixed(2)}s -> ${T} ticks at ${SR / cfg.tick} TPS, features (${R}, ${D})`);

    const Yc = Y.map((v) => Math.sqrt(Math.sqrt(v)));
    await eng.init(Yc, R, D, pr.headPow, pr.templates.length, pr.H, pr.pre, pr.P);
    if (eng.kind === "hybrid") log(`[engine] ${eng.label}`);
    const tidCache = new Map<number, Promise<{ feats: Float32Array; nRows: number; fRow: number }>>();
    const maxTicks = Math.round(o.maxSoundSeconds * o.tps);
    const fullOf = async (file: string, pitch: number) => {
        const k = `${file}|${pitchKey(pitch)}`;
        let f = pr.fullCache.get(k);
        if (!f) { const a = pr.audio.get(file)!; f = await pool.full(a.x, a.sr, pitch, maxTicks, cfg); pr.fullCache.set(k, f); }
        return f;
    };
    const feat = (tid: number) => {
        let p = tidCache.get(tid);
        if (!p) {
            p = (async () => {
                const n = pr.templates[tid].natTicks + 2;
                const acc = new Float32Array(n * D);
                for (const part of pr.parts[tid]) {
                    const f = await fullOf(part.file, part.pitch);
                    const len = Math.min(f.length, n * D);
                    for (let i = 0; i < len; i++) acc[i] += part.wgt * f[i];
                }
                return { feats: acc, nRows: n, fRow: eng.putFeats(acc) };
            })();
            tidCache.set(tid, p);
        }
        return p;
    };
    const pcfg: PlanConfig = { ...defaultPlanConfig, horizon: pr.H, prefilterTicks: Math.min(4, pr.H), nCandidates: o.candidates, nFine: o.fine,
        over: o.over, maxVoices: o.maxVoices, maxPlaysPerTick: o.maxPlaysPerTick, playCost: o.playCost * COST_UNIT, stopCost: o.stopCost * COST_UNIT,
        rounds: o.rounds, replacePasses: o.replacePasses, seed: o.seed };
    const planner = new Planner(Y, R, D, pr.templates, pr.groups, eng, feat, pcfg, cfg.bands, log, signal);
    if (progress) planner.progress = (what, done, total) => progress(`${clip.name}: ${what}`, done, total);
    const qb = import.meta.env.DEV && typeof location !== "undefined" ? new URLSearchParams(location.search).get("batch") : null;   // debug: ?batch=64,16
    if (qb) { const [b1, b2] = qb.split(",").map(Number); if (b1 > 0) planner.batch = b1; if (b2 > 0) planner.fineBatch = b2; }
    const ql = import.meta.env.DEV && typeof location !== "undefined" ? new URLSearchParams(location.search).get("lookahead") : null;   // debug: ?lookahead=0|1
    if (ql !== null) planner.lookahead = ql === "1";
    const qw = import.meta.env.DEV && typeof location !== "undefined" ? Number(new URLSearchParams(location.search).get("wave")) : 0;   // debug: ?wave=64
    if (qw > 0) planner.replaceWave = qw;
    const hsAt = (eng as { stats?: { gpu: number; cpu: number; gpuMs: number; cpuMs: number } }).stats;
    const hs0 = hsAt ? { ...hsAt } : { gpu: 0, cpu: 0, gpuMs: 0, cpuMs: 0 };
    const tPlan = performance.now();
    await planner.run();
    if (eng.kind !== "hybrid") log(`[engine] steps: ${planner.profile()}`);
    const hs = (eng as { stats?: { gpu: number; cpu: number; gpuMs: number; cpuMs: number } }).stats;
    if (eng.kind === "hybrid" && hs) {
        const total = (performance.now() - tPlan) / 1000, g = (hs.gpuMs - hs0.gpuMs) / 1000, c = (hs.cpuMs - hs0.cpuMs) / 1000;
        log(`[engine] steps: ${planner.profile()}`);
        if (eng.note) log(`[engine] ${eng.note}`);
        log(`[engine] plan ${total.toFixed(1)}s = GPU calls ${g.toFixed(1)}s (${hs.gpu - hs0.gpu}) + CPU kernel calls ${c.toFixed(1)}s (${hs.cpu - hs0.cpu}) + planner logic ${(total - g - c).toFixed(1)}s`);
    }
    const atoms = planner.atoms.filter((a) => a.amp > 0 && a.end > a.start);
    const tl = buildTimeline(atoms.map((a) => ({ ...a, cmdPitch: pr.templates[a.tid].cmdPitch })), T);
    checkSemantics(tl, atoms, pr.templates, T);
    let seed = o.seed + 1;
    const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x80000000; };
    const preview = renderPreview(atoms.map((a) => ({ gid: a.gid, cmdPitch: pr.templates[a.tid].cmdPitch, amp: a.amp, start: a.start, end: a.end })),
        pr.groups, (f) => pr.audio.get(f)!, T, rnd, cfg.tick);
    // metrics on the fixed 20 TPS / 3 x 64 grid, comparable across settings
    const ecfg = featureConfig(3, 64), Re = nTicksFor(x.length) + 2;
    const [Ye, Pe] = await Promise.all([pool.features(x, ecfg, Re, PRE), pool.features(preview, ecfg, Re, PRE)]);
    const metrics = bandMetrics(Ye, Pe, Re, 192, o.over);
    const conc = new Int32Array(T + 1);
    for (const a of atoms) for (let t = a.start; t < a.end; t++) conc[t]++;
    const plays = tl.filter((e) => e.action === "play").length, stops = tl.filter((e) => e.action === "stop").length;
    return {
        durationS: x.length / SR, ticks: T, planS: (performance.now() - t0) / 1000, metrics,
        counts: { plays, stops, uniqueEvents: new Set(atoms.map((a) => a.event)).size, maxVoices: maxOf(conc) },
        timeline: tl, target: x, preview, events: soundEvents(atoms, o.tps),
    };
}

/** Replay the timeline with Minecraft semantics (stopsound kills every playing
 * instance of the event): every voice must end where the planner assumed. */
function checkSemantics(tl: TimelineEvent[], atoms: Atom[], tpl: Template[], T: number) {
    const stops = new Map<string, number[]>();
    for (const e of tl) if (e.action === "stop") { if (!stops.has(e.event)) stops.set(e.event, []); stops.get(e.event)!.push(e.tick); }
    for (const a of atoms) {
        const ev = "minecraft:" + a.event, nat = a.start + tpl[a.tid].natTicks;
        const later = (stops.get(ev) ?? []).filter((s) => a.start < s && s < nat);
        const end = Math.min(nat, T, ...later);
        if (end !== a.end) throw new Error(`semantic mismatch for ${ev} at ${a.start}: planner end ${a.end}, game end ${end}`);
    }
}

export { TICK };
