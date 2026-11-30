// Timeline -> Minecraft Java data pack (multi-clip, mergeable) + validator,
// on an in-memory file tree.
//
// Everything lives under a function path <base> = "<ns>:" or "<ns>:<dir>/" (fnBase), e.g.
// "soundencoder:" or "my_datapack:soundencoder/"; <c> = clip:
//   pack.mcmeta, <id>_clips.json (manifest: clip -> sound category, machine modes; <id> = "soundencoder",
//     "my_datapack.soundencoder", also the prefix of every scoreboard objective and entity tag)
//   data/minecraft/tags/function/{load,tick}.json -> <base>core/load, <base>core/tick (merged)
//   functions <base>core/{load,tick,used}, <base>stop_all, <base>clips/<c>/... (implementation)
//   <base>clips/<c>/machine/<mode>/{build, give | next, reset, give_<k>}
//
// Public API = function tags only, so "/function #<base>" completes to a short list
// (written for <base> = "<ns>:"):
//   #<ns>:clips/<c>/play            global playback (every player hears it at their ears)
//   #<ns>:clips/<c>/stop            stop the global playback and every item playback
//   #<ns>:clips/<c>/give_item       the carrot on a stick that plays the clip where it is used
//   #<ns>:clips/<c>/give_machine    the one-command machine items, all at once, or
//   #<ns>:clips/<c>/give_machine/{next,reset}   the next n of them per call (iterator)
//   #<ns>:clips/<c>/build_machine   build the machine at the executing position
//   (with both machine modes also .../give_machine/<mode>[/next|/reset], .../build_machine/<mode>)
//   #<ns>:stop_all                  stop every clip of the pack
// Internal tags live under #<ns>:internal/.
import { unzipSync, zip, zipSync, strFromU8, strToU8 } from "fflate";
import { maxOf } from "./util";
import { quote } from "./snbt";
import { t } from "./i18n";

export const SOURCES = new Set(["master", "music", "record", "weather", "block", "hostile", "neutral", "player", "ambient", "voice", "ui"]);
export const SOURCE_POOL = ["record", "voice", "ambient", "weather", "block", "hostile", "neutral", "player"];
export const HEAR_RANGE = 16;

/**
 * A function path: "<ns>:" or "<ns>:<dir>/[<dir>/...]" (a bare "<ns>" or a missing
 * trailing slash is accepted).  R = prefix of function references, I = id for
 * scoreboard objectives / entity tags / the manifest, F / TD = folders of the
 * functions / function tags.
 */
export function fnBase(base: string) {
    const m = /^([a-z0-9_.-]+)(?::((?:[a-z0-9_.-]+\/)*[a-z0-9_.-]*))?$/.exec(base.trim());
    if (!m) throw new Error(`invalid function path "${base}" (expected e.g. soundencoder: or my_datapack:soundencoder/)`);
    let prefix = m[2] ?? "";
    if (prefix && !prefix.endsWith("/")) prefix += "/";
    const N = m[1], dirs = prefix.split("/").filter(Boolean), sub = dirs.map((d) => "/" + d).join("");
    const I = [N, ...dirs].join(".");
    return { N, prefix, R: `${N}:${prefix}`, I, F: `data/${N}/function${sub}`, TD: `data/${N}/tags/function${sub}`, manifest: `${I}_clips.json` };
}
export const functionPathError = (s: string) => { try { fnBase(s); return null; } catch (e) { return (e as Error).message; } };
const CLIP_RE = /^[a-z0-9_]+$/;

export type TimelineEvent =
    | { tick: number; action: "play"; event: string; pitch: number; volume: number }
    | { tick: number; action: "stop"; event: string }
    | { tick: number; action: "end"; stop_events: string[] };

export function fmt(x: number, nd: number): string {
    const s = x.toFixed(nd).replace(/0+$/, "").replace(/\.$/, "");
    return s === "" || s === "-0" ? "0" : s;
}

export function sanitizeClip(name: string): string {
    const s = name.toLowerCase().replace(/[^a-z0-9_]+/g, "_").replace(/^_+|_+$/g, "").replace(/_+/g, "_");
    return s || "clip";
}

/** Files of a merged pack read as text; anything else (pack.png, .nbt structures ...) is kept as bytes. */
const TEXT_FILE = /\.(mcfunction|json|mcmeta|txt|md)$/i;

/** In-memory pack: path -> text (plus untouched binary files of a merged pack). */
export class PackFS {
    files = new Map<string, string>();
    raw = new Map<string, Uint8Array>();
    has(p: string) { return this.files.has(p) || this.raw.has(p); }
    read(p: string) { return this.files.get(p); }
    write(p: string, s: string) { this.raw.delete(p); this.files.set(p, s); }
    lines(p: string, ls: string[]) { this.write(p, ls.join("\n") + "\n"); }
    remove(p: string) { this.files.delete(p); this.raw.delete(p); }
    removeDir(prefix: string) {
        const pre = prefix.endsWith("/") ? prefix : prefix + "/";
        for (const m of [this.files, this.raw]) for (const k of [...m.keys()]) if (k.startsWith(pre)) m.delete(k);
    }
    list(prefix: string) { return [...this.files.keys(), ...this.raw.keys()].filter((k) => k.startsWith(prefix)); }
    private put(n: string, v: Uint8Array) { if (TEXT_FILE.test(n)) this.files.set(n, strFromU8(v)); else this.raw.set(n, v); }

    static fromZip(data: Uint8Array): PackFS {
        const fs = new PackFS();
        const files = unzipSync(data);
        let names = Object.keys(files).filter((n) => !n.endsWith("/"));
        // tolerate a zip that wraps the pack in one top-level folder
        if (!names.includes("pack.mcmeta")) {
            const meta = names.find((n) => /^[^/]+\/pack\.mcmeta$/.test(n));
            if (meta) {
                const pre = meta.slice(0, -"pack.mcmeta".length);
                names = names.filter((n) => n.startsWith(pre));
                for (const n of names) fs.put(n.slice(pre.length), files[n]);
                return fs;
            }
        }
        for (const n of names) fs.put(n, files[n]);
        return fs;
    }

    clone(): PackFS { const fs = new PackFS(); fs.files = new Map(this.files); fs.raw = new Map(this.raw); return fs; }

    private entries() {
        const obj: Record<string, Uint8Array> = {};
        for (const k of [...this.files.keys(), ...this.raw.keys()].sort()) obj[k] = this.raw.get(k) ?? strToU8(this.files.get(k)!);
        return obj;
    }
    toZip(): Uint8Array { return zipSync(this.entries(), { level: 6 }); }
    /** Same zip, compressed off the main thread (fflate workers). */
    toZipAsync(): Promise<Uint8Array> {
        return new Promise((res, rej) => zip(this.entries(), { level: 6 }, (err, data) => (err ? rej(err) : res(data))));
    }
}

export function buildTimeline(atoms: { amp: number; start: number; end: number; natEnd: number; stopped: boolean; event: string; cmdPitch: number }[], nTicks: number): TimelineEvent[] {
    const ev: TimelineEvent[] = [];
    const stops = new Set<string>();
    const aliveAtEnd = new Set<string>();
    for (const a of atoms) {
        if (a.amp <= 0 || a.end <= a.start) continue;
        ev.push({ tick: a.start, action: "play", event: "minecraft:" + a.event, pitch: Math.round(a.cmdPitch * 1e5) / 1e5, volume: Math.round(a.amp * 1e4) / 1e4 });
        if (a.stopped && a.end < nTicks) stops.add(`${a.end}|${a.event}`);
        if (a.end >= nTicks && a.natEnd > nTicks) aliveAtEnd.add("minecraft:" + a.event);
    }
    for (const s of stops) { const [t, e] = s.split("|"); ev.push({ tick: +t, action: "stop", event: "minecraft:" + e }); }
    ev.push({ tick: nTicks, action: "end", stop_events: [...aliveAtEnd].sort() });
    const order = { end: 0, stop: 1, play: 2 } as const;
    const evName = (e: TimelineEvent) => ("event" in e ? e.event : "");
    ev.sort((a, b) => a.tick - b.tick || order[a.action] - order[b.action] || (evName(a) < evName(b) ? -1 : evName(a) > evName(b) ? 1 : 0));
    return ev;
}

function tickCommands(tl: TimelineEvent[], mode: "global" | "positional", source: string, rng = HEAR_RANGE): Map<number, string[]> {
    const per = new Map<number, string[]>();
    const near = `@a[distance=..${rng}]`;
    const add = (t: number, s: string) => { if (!per.has(t)) per.set(t, []); per.get(t)!.push(s); };
    for (const e of tl) {
        if (e.action === "end") for (const evn of e.stop_events) add(e.tick, mode === "global" ? `stopsound @a ${source} ${evn}` : `stopsound ${near} ${source} ${evn}`);
        else if (e.action === "stop") add(e.tick, mode === "global" ? `stopsound @a ${source} ${e.event}` : `stopsound ${near} ${source} ${e.event}`);
        else {
            const v = fmt(e.volume, 4), p = fmt(e.pitch, 5);
            add(e.tick, mode === "global" ? `execute as @a at @s anchored eyes run playsound ${e.event} ${source} @s ^ ^ ^ ${v} ${p}` : `playsound ${e.event} ${source} @a ~ ~ ~ ${v} ${p}`);
        }
    }
    return per;
}

export interface ClipOptions {
    name: string; source: string; cooldown: number; reuse: "restart" | "overlap"; hearRange?: number;
    /** ticks per second the timeline was made for (default 20); other rates need /tick rate in the world */
    tps?: number;
}

export function clipEvents(tl: TimelineEvent[]): string[] {
    const s = new Set<string>();
    for (const e of tl) { if (e.action === "end") e.stop_events.forEach((v) => s.add(v)); else s.add(e.event); }
    return [...s].sort();
}

type Manifest = Record<string, { source: string; events?: number; ticks?: number; tps?: number; machine?: { modes: string[]; chunk: number } }>;

export function readManifest(fs: PackFS, base: string): Manifest {
    const { F, manifest } = fnBase(base);
    let man: Manifest = {};
    try { man = JSON.parse(fs.read(manifest) ?? "{}"); } catch { man = {}; }
    // clips without a manifest entry: the category of their first playsound
    const dirs = new Set<string>();
    for (const k of fs.list(`${F}/clips/`)) dirs.add(k.slice(F.length + 7).split("/")[0]);
    for (const c of dirs) {
        if (man[c]) continue;
        for (const k of fs.list(`${F}/clips/${c}/p/`)) {
            const m = /playsound \S+ ([a-z]+) /.exec(fs.read(k)!);
            if (m) { man[c] = { source: m[1] }; break; }
        }
    }
    return man;
}

/** clip -> category over every manifest of the pack (categories are shared by the whole world) */
function allCategories(fs: PackFS): Record<string, string> {
    const out: Record<string, string> = {};
    for (const k of fs.files.keys()) {
        if (!/^[^/]+_clips\.json$/.test(k)) continue;
        try { for (const [c, v] of Object.entries(JSON.parse(fs.read(k)!) as Manifest)) out[`${k.slice(0, -11)}|${c}`] = v.source; } catch { /* not ours */ }
    }
    return out;
}

export function chooseSource(fs: PackFS | null, clip: string, assigned: Record<string, string> = {}, log: (s: string) => void = () => {}, base = "soundencoder:"): string {
    const self = `${fnBase(base).I}|${clip}`;
    const known: Record<string, string> = fs ? allCategories(fs) : {};
    for (const [c, src] of Object.entries(assigned)) known[`${fnBase(base).I}|${c}`] = src;
    const used = new Map<string, string[]>();
    for (const [k, src] of Object.entries(known)) if (k !== self) { if (!used.has(src)) used.set(src, []); used.get(src)!.push(k.split("|")[1]); }
    for (const s of SOURCE_POOL) if (!used.has(s)) return s;
    const src = SOURCE_POOL.reduce((a, b) => ((used.get(b)?.length ?? 0) < (used.get(a)?.length ?? 0) ? b : a));
    log(`[source] WARNING: all ${SOURCE_POOL.length} categories are taken; clip '${clip}' shares '${src}' with ${JSON.stringify(used.get(src))} - their stopsounds can cut each other's sounds`);
    return src;
}

function mergeTag(fs: PackFS, path: string, value: string) {
    let vals: string[] = [];
    try { vals = JSON.parse(fs.read(path) ?? "{}").values ?? []; } catch { vals = []; }
    if (!vals.includes(value)) vals.push(value);
    fs.write(path, JSON.stringify({ values: vals }, null, 2));
}

function writeCore(fs: PackFS, fdir: string, base: string, sources: string[], iterObjectives: string[] = []) {
    const { R, I } = fnBase(base);
    fs.lines(`${fdir}/core/load.mcfunction`, [
        `scoreboard objectives add ${I}.use minecraft.used:minecraft.carrot_on_a_stick`,
        `scoreboard objectives add ${I}.sneak minecraft.custom:minecraft.sneak_time`,
        `scoreboard objectives add ${I}.t dummy`,
        `scoreboard objectives add ${I}.cd dummy`,
        `scoreboard objectives add ${I}.pid dummy`,
        ...iterObjectives.map((o) => `scoreboard objectives add ${o} dummy`),
    ]);
    fs.lines(`${fdir}/core/tick.mcfunction`, [
        "# sneak state from the sneak_time statistic (set during the previous player tick);",
        "# must be computed before item uses are handled",
        `tag @a remove ${I}.sneak`,
        `tag @a[scores={${I}.sneak=1..}] add ${I}.sneak`,
        `scoreboard players reset @a[scores={${I}.sneak=1..}] ${I}.sneak`,
        `execute as @a[scores={${I}.use=1..}] at @s run function ${R}core/used`,
        `scoreboard players remove @a[scores={${I}.cd=1..}] ${I}.cd 1`,
        `function #${R}internal/advance`,
    ]);
    fs.lines(`${fdir}/core/used.mcfunction`, [
        "# as/at the player who right-clicked a carrot on a stick",
        `scoreboard players reset @s ${I}.use`,
        `tag @s remove ${I}.handled`,
        "# main hand first; the off hand only if the main hand held no audio item",
        `function #${R}internal/try_main`,
        `function #${R}internal/try_off`,
        `tag @s remove ${I}.handled`,
    ]);
    fs.lines(`${fdir}/stop_all.mcfunction`, [`function #${R}internal/stop`, ...sources.map((s) => `stopsound @a ${s}`)]);
}

function tree(fs: PackFS, fdir: string, base: string, c: string, ticks: number[], leaf = 4): string {
    const { R, I } = fnBase(base);
    const node = (lo: number, hi: number): string => {
        const part = ticks.slice(lo, hi);
        const name = `tree/${part[0]}_${part[part.length - 1]}`;
        let lines: string[];
        if (hi - lo <= leaf) lines = part.map((t) => `execute if score @s ${I}.t matches ${t} run return run function ${R}clips/${c}/p/${t}`);
        else {
            const mid = (lo + hi) >> 1;
            const a = node(lo, mid), b = node(mid, hi);
            lines = [`execute if score @s ${I}.t matches ${ticks[lo]}..${ticks[mid - 1]} run return run function ${R}clips/${c}/${a}`,
                                `execute if score @s ${I}.t matches ${ticks[mid]}..${ticks[hi - 1]} run return run function ${R}clips/${c}/${b}`];
        }
        fs.lines(`${fdir}/clips/${c}/${name}.mcfunction`, lines);
        return name;
    };
    return node(0, ticks.length);
}

export function packMeta(description: string, dp: number, dpMinor = 0): string {
    const f = dpMinor ? [dp, dpMinor] : dp;
    const pack = dp >= 82 ? { description, min_format: f, max_format: f } : { description, pack_format: dp };
    return JSON.stringify({ pack }, null, 2);
}

export function removeMachineFunctions(fs: PackFS, fdir: string, c: string) {
    fs.removeDir(`${fdir}/clips/${c}/machine`);
}

export function writeClip(fs: PackFS, base: string, clip: ClipOptions, tl: TimelineEvent[], description: string, dp: number, dpMinor = 0) {
    const c = clip.name, rng = clip.hearRange ?? HEAR_RANGE;
    const { R, I, F, manifest } = fnBase(base);
    if (!CLIP_RE.test(c)) throw new Error(`invalid clip name ${c}`);
    if (!SOURCES.has(clip.source)) throw new Error(`invalid sound source ${clip.source}`);
    if (!fs.has("pack.mcmeta")) fs.write("pack.mcmeta", packMeta(description, dp, dpMinor));
    const fdir = F;
    const events = clipEvents(tl);
    const man = readManifest(fs, base);
    const tps = clip.tps ?? 20, tpsNote = tps === 20 ? [] : [`# made for ${tps} TPS: the world needs /tick rate ${tps}`];
    man[c] = { source: clip.source, events: events.length, ticks: maxOf(tl.map((e) => e.tick)), ...(tps === 20 ? {} : { tps }) };
    fs.write(manifest, JSON.stringify(man, null, 1));
    mergeTag(fs, "data/minecraft/tags/function/load.json", `${R}core/load`);
    mergeTag(fs, "data/minecraft/tags/function/tick.json", `${R}core/tick`);
    fs.removeDir(`${fdir}/clips/${c}`);
    removeMachineFunctions(fs, fdir, c);
    const src = clip.source;
    const T = maxOf(tl.map((e) => e.tick));
    const cdir = `${fdir}/clips/${c}`;

    // global (listener-relative) playback
    const g = tickCommands(tl, "global", src);
    const gt = [...g.keys()].sort((a, b) => a - b);
    gt.forEach((t, i) => {
        const lines = [...g.get(t)!];
        if (i + 1 < gt.length) lines.push(`schedule function ${R}clips/${c}/g/${gt[i + 1]} ${gt[i + 1] - t}t`);
        fs.lines(`${cdir}/g/${t}.mcfunction`, lines);
    });
    fs.lines(`${cdir}/play.mcfunction`, [`# global playback of '${c}' (${T} ticks) at every player's ears`, ...tpsNote, `function ${R}clips/${c}/stop`,
        gt[0] === 0 ? `function ${R}clips/${c}/g/0` : `schedule function ${R}clips/${c}/g/${gt[0]} ${gt[0]}t`]);
    fs.lines(`${cdir}/stop.mcfunction`, [...gt.map((t) => `schedule clear ${R}clips/${c}/g/${t}`), ...events.map((ev) => `stopsound @a ${src} ${ev}`)]);

    // positional (item-triggered) playback
    const item = `minecraft:carrot_on_a_stick[minecraft:custom_data~{audio_player:"${c}"}]`;
    const tag = `${I}.c.${c}`;
    fs.lines(`${cdir}/try_main.mcfunction`, [`execute if items entity @s weapon.mainhand ${item} run function ${R}clips/${c}/use`]);
    fs.lines(`${cdir}/try_off.mcfunction`, [`execute if entity @s[tag=!${I}.handled] if items entity @s weapon.offhand ${item} run function ${R}clips/${c}/use`]);
    const use = [`# as/at the player; starts a playback of '${c}' at the player's eye position`, ...tpsNote,
        `tag @s add ${I}.handled`,
        `execute if entity @s[tag=${I}.sneak] run return run function ${R}clips/${c}/stop_nearest`,
        `execute if score @s ${I}.cd matches 1.. run return 0`,
        `scoreboard players set @s ${I}.cd ${Math.trunc(clip.cooldown)}`,
        `execute unless score @s ${I}.pid matches 1.. store result score @s ${I}.pid run scoreboard players add #next ${I}.pid 1`,
        `scoreboard players operation #cur ${I}.pid = @s ${I}.pid`];
    if (clip.reuse === "restart") use.push(`execute as @e[type=minecraft:marker,tag=${tag}] if score @s ${I}.pid = #cur ${I}.pid at @s run function ${R}clips/${c}/end_early`);
    use.push(`execute anchored eyes positioned ^ ^ ^ summon minecraft:marker run function ${R}clips/${c}/init`);
    fs.lines(`${cdir}/use.mcfunction`, use);
    fs.lines(`${cdir}/init.mcfunction`, [`tag @s add ${I}.pb`, `tag @s add ${tag}`, `scoreboard players set @s ${I}.t -1`, `scoreboard players operation @s ${I}.pid = #cur ${I}.pid`]);
    fs.lines(`${cdir}/advance.mcfunction`, [`execute as @e[type=minecraft:marker,tag=${tag}] at @s run function ${R}clips/${c}/tick`]);
    const p = tickCommands(tl, "positional", src, rng);
    const pt = [...p.keys()].sort((a, b) => a - b);
    for (const t of pt) fs.lines(`${cdir}/p/${t}.mcfunction`, p.get(t)!);
    const root = tree(fs, fdir, base, c, pt);
    fs.lines(`${cdir}/tick.mcfunction`, [`scoreboard players add @s ${I}.t 1`, `function ${R}clips/${c}/${root}`, `execute if score @s ${I}.t matches ${T}.. run kill @s`]);
    fs.lines(`${cdir}/end_early.mcfunction`, ["# as/at a playback marker: stop this clip's events for players near it, remove it",
        ...events.map((ev) => `stopsound @a[distance=..${rng}] ${src} ${ev}`), "kill @s"]);
    fs.lines(`${cdir}/stop_nearest.mcfunction`, [`execute as @e[type=minecraft:marker,tag=${tag},sort=nearest,limit=1,distance=..${rng}] at @s run function ${R}clips/${c}/end_early`]);
    fs.lines(`${cdir}/kill_all.mcfunction`, [`execute as @e[type=minecraft:marker,tag=${tag}] at @s run function ${R}clips/${c}/end_early`]);
    fs.lines(`${cdir}/give_item.mcfunction`, [`give @s minecraft:carrot_on_a_stick[minecraft:custom_data={audio_player:"${c}"},minecraft:item_name={text:"Audio player: ${c}"}] 1`]);
    const m = refreshPack(fs, base);
    return { clips: Object.keys(m).sort(), sources: Object.fromEntries(Object.entries(m).map(([k, v]) => [k, v.source])), globalTickFunctions: gt.length, positionalTickFunctions: pt.length };
}


/** Public API tag path (without "#<ns>:") of a machine function of mode `m`: the first
 * mode also gets the plain name, every mode its own when there are several. */
function machineApiPaths(c: string, kind: "give_machine" | "build_machine", modes: string[], m: string): string[] {
    const i = modes.indexOf(m), out: string[] = [];
    if (i === 0) out.push(`clips/${c}/${kind}`);
    if (modes.length > 1) out.push(`clips/${c}/${kind}/${m}`);
    return out;
}

/**
 * One-command machine functions of clip `c`, per mode [give lines, build lines].
 * chunk = 0: give_machine hands out every part at once.  chunk = n: an iterator -
 * give_machine/next hands out the next n parts (per player, wrapping around after
 * the last ones) and give_machine/reset starts over.
 */
export function writeMachineFunctions(fs: PackFS, base: string, c: string, modes: Map<string, [string[], string[]]>, chunk = 0) {
    const { R, I, F, manifest } = fnBase(base);
    const fdir = F;
    removeMachineFunctions(fs, fdir, c);
    const names = [...modes.keys()];
    const out: Record<string, Record<string, string>> = {};
    for (const [m, [give, build]] of modes) {
        const d = `${fdir}/clips/${c}/machine/${m}`, fn = (n: string) => `${R}clips/${c}/machine/${m}/${n}`;
        const api = machineApiPaths(c, "give_machine", names, m).at(-1)!;
        const label = m === "global" ? t("{c} 오디오 장치", { c }) : m === "item" ? t("{c} 오디오 장치 (아이템 모드)", { c }) : t("{c} 오디오 장치 ({m} 모드)", { c, m });
        fs.lines(`${d}/build.mcfunction`, build);
        const o: Record<string, string> = { build_machine: `#${R}${machineApiPaths(c, "build_machine", names, m).at(-1)}` };
        if (!chunk) {
            fs.lines(`${d}/give.mcfunction`, give);
            o.give_machine = `#${R}${api}`;
        } else {
            const obj = `${I}.gm.${c}.${m}`, K = Math.max(1, Math.ceil(give.length / chunk)), n = give.length;
            const next = `/function #${R}${api}/next`;
            for (let k = 0; k < K; k++) {
                const a = k * chunk, b = Math.min(n, a + chunk), last = k === K - 1;
                const msg = [`{text:${quote(t("{label} {a}~{b} / {n} 받음 ", { label, a: a + 1, b, n }))},color:"gray"}`,
                    last ? `{text:${quote(t("(마지막 · 다음 호출은 처음부터)"))},color:"gray"}`
                                : `{text:${quote(t("[다음 {k}개 받기]", { k: Math.min(chunk, n - b) }))},color:"aqua",click_event:{action:"run_command",command:${quote(next)}}}`];
                fs.lines(`${d}/give_${k}.mcfunction`, [...give.slice(a, b), `scoreboard players set @s ${obj} ${last ? 0 : k + 1}`, `tellraw @s [${msg.join(",")}]`]);
            }
            fs.lines(`${d}/next.mcfunction`, [
                `# as a player: give the next ${chunk} machine parts (${n} in all, part 1 first), then wrap around`,
                `execute unless score @s ${obj} matches 0..${K - 1} run scoreboard players set @s ${obj} 0`,
                ...Array.from({ length: K }, (_, k) => `execute if score @s ${obj} matches ${k} run return run function ${fn(`give_${k}`)}`),
            ]);
            fs.lines(`${d}/reset.mcfunction`, [`scoreboard players set @s ${obj} 0`,
                `tellraw @s [{text:${quote(t("{label}: 다음 호출은 1번 부품부터 지급합니다 ", { label }))},color:"gray"},{text:${quote(t("[받기]"))},color:"aqua",click_event:{action:"run_command",command:${quote(next)}}}]`]);
            o.next = `#${R}${api}/next`; o.reset = `#${R}${api}/reset`;
        }
        out[m] = o;
    }
    const man = readManifest(fs, base);
    if (man[c]) man[c].machine = { modes: names, chunk };
    fs.write(manifest, JSON.stringify(man, null, 1));
    refreshPack(fs, base);
    return out;
}

export function refreshPack(fs: PackFS, base: string): Manifest {
    const { R, I, F, TD, manifest } = fnBase(base);
    const fdir = F, tdir = TD;
    const clips = [...new Set(fs.list(`${fdir}/clips/`).filter((k) => k.endsWith("/use.mcfunction")).map((k) => k.slice(fdir.length + 7).split("/")[0]))].sort();
    const all = readManifest(fs, base);
    const man: Manifest = {};
    for (const k of clips) if (all[k]) man[k] = all[k];
    fs.write(manifest, JSON.stringify(man, null, 1));
    const iter = Object.entries(man).flatMap(([c, v]) => (v.machine?.chunk ? v.machine.modes.map((m) => `${I}.gm.${c}.${m}`) : []));
    writeCore(fs, fdir, base, [...new Set(Object.values(man).map((v) => v.source))].sort(), iter);
    const tag = (path: string, values: string[]) => fs.write(`${tdir}/${path}.json`, JSON.stringify({ values }, null, 2));
    fs.removeDir(`${tdir}/internal`);
    fs.removeDir(`${tdir}/clips`);
    for (const t of ["try_main", "try_off", "advance"]) tag(`internal/${t}`, clips.map((k) => `${R}clips/${k}/${t}`));
    tag("internal/stop", clips.flatMap((k) => [`${R}clips/${k}/stop`, `${R}clips/${k}/kill_all`]));
    tag("stop_all", [`${R}stop_all`]);
    for (const c of clips) {
        const f = (n: string) => `${R}clips/${c}/${n}`;
        tag(`clips/${c}/play`, [f("play")]);
        tag(`clips/${c}/stop`, [f("stop"), f("kill_all")]);
        if (fs.has(`${fdir}/clips/${c}/give_item.mcfunction`)) tag(`clips/${c}/give_item`, [f("give_item")]);
        const mach = man[c].machine;
        if (!mach) continue;
        for (const m of mach.modes) {
            const has = (n: string) => fs.has(`${fdir}/clips/${c}/machine/${m}/${n}.mcfunction`);
            for (const p of machineApiPaths(c, "build_machine", mach.modes, m)) if (has("build")) tag(p, [f(`machine/${m}/build`)]);
            for (const p of machineApiPaths(c, "give_machine", mach.modes, m)) {
                if (has("give")) tag(p, [f(`machine/${m}/give`)]);
                if (has("next")) { tag(`${p}/next`, [f(`machine/${m}/next`)]); tag(`${p}/reset`, [f(`machine/${m}/reset`)]); }
            }
        }
    }
    return man;
}

// ---------------------------------------------------------------------------
// validator (static checks of every function line)
// ---------------------------------------------------------------------------

const ID = String.raw`[a-z0-9_.\-/]+`;
const FN = String.raw`([a-z0-9_.\-]+):(${ID})`;
const SEL_A = String.raw`@a(?:\[distance=\.\.\d+\])?`;
const SEL_ANY = String.raw`@[aespnr](?:\[[^\]]*\])?`;
const OBJ = String.raw`[a-z0-9_.\-+]+`;
const NUM = String.raw`-?\d+(?:\.\d+)?`;
const RANGE = String.raw`-?\d*(?:\.\.)?-?\d*`;
const ITEM = String.raw`minecraft:carrot_on_a_stick\[minecraft:custom_data~\{audio_player:"[a-z0-9_]+"\}\]`;
const R = (s: string) => new RegExp(s);

const PATTERNS: [string, RegExp][] = [
    ["playsound_global", R(String.raw`^execute as @a at @s anchored eyes run playsound minecraft:(${ID}) ([a-z]+) @s \^ \^ \^ (${NUM}) (${NUM})$`)],
    ["playsound_pos", R(String.raw`^playsound minecraft:(${ID}) ([a-z]+) @a ~ ~ ~ (${NUM}) (${NUM})$`)],
    ["stopsound", R(String.raw`^stopsound ${SEL_A} ([a-z]+)(?: minecraft:(${ID}))?$`)],
    ["schedule", R(String.raw`^schedule function ${FN} (\d+)t$`)],
    ["schedule_clear", R(String.raw`^schedule clear ${FN}$`)],
    ["function", R(String.raw`^function (#?)${FN}$`)],
    ["ret_fn", R(String.raw`^execute if score @s ${OBJ} matches ${RANGE} run return run function ${FN}$`)],
    ["objective", R(String.raw`^scoreboard objectives add ${OBJ} (dummy|minecraft\.used:minecraft\.carrot_on_a_stick|minecraft\.custom:minecraft\.sneak_time)$`)],
    ["tag_all", R(String.raw`^tag @a(?:\[scores=\{${OBJ}=1\.\.\}\])? (add|remove) [a-z0-9_.\-+]+$`)],
    ["score_misc", R(String.raw`^scoreboard players (reset|set|add|remove|operation) (${SEL_ANY}|#[a-z]+) ${OBJ}(?: (?:-?\d+|= (${SEL_ANY}|#[a-z]+) ${OBJ}))?$`)],
    ["tag", R(String.raw`^tag @s (add|remove) [a-z0-9_.\-+]+$`)],
    ["exec_used", R(String.raw`^execute as @a\[scores=\{${OBJ}=1\.\.\}\] at @s run function ${FN}$`)],
    ["try_main", R(String.raw`^execute if items entity @s weapon\.mainhand ${ITEM} run function ${FN}$`)],
    ["try_off", R(String.raw`^execute if entity @s\[tag=!${OBJ}\] if items entity @s weapon\.offhand ${ITEM} run function ${FN}$`)],
    ["sneak", R(String.raw`^execute if entity @s\[tag=${OBJ}\] run return run function ${FN}$`)],
    ["cd_check", R(String.raw`^execute if score @s ${OBJ} matches 1\.\. run return 0$`)],
    ["pid", R(String.raw`^execute unless score @s ${OBJ} matches 1\.\. store result score @s ${OBJ} run scoreboard players add #next ${OBJ} 1$`)],
    ["restart", R(String.raw`^execute as @e\[type=minecraft:marker,tag=${OBJ}\] if score @s ${OBJ} = #cur ${OBJ} at @s run function ${FN}$`)],
    ["summon", R(String.raw`^execute anchored eyes positioned \^ \^ \^ summon minecraft:marker run function ${FN}$`)],
    ["advance", R(String.raw`^execute as @e\[type=minecraft:marker,tag=${OBJ}(?:,sort=nearest,limit=1,distance=\.\.\d+)?\] at @s run function ${FN}$`)],
    ["kill_end", R(String.raw`^execute if score @s ${OBJ} matches \d+\.\. run kill @s$`)],
    ["kill", /^kill @s$/],
    ["give", R(String.raw`^give @s minecraft:carrot_on_a_stick\[minecraft:custom_data=\{audio_player:"([a-z0-9_]+)"\},minecraft:item_name=\{text:"[^"\\]*"\}\] 1$`)],
];
const MACHINE_PATTERNS: [string, RegExp][] = [
    ["m_give", /^give @s minecraft:command_block\[minecraft:block_entity_data=\{id:"minecraft:command_block",Command:.*\] 1$/],
    ["m_build", /^(?:fill(?: ~-?\d*){6}|setblock(?: ~-?\d*){3}|data merge block(?: ~-?\d*){3}) \S.*$/],
    ["m_gamerule", /^gamerule command_block_output false$/],
    ["m_score", R(String.raw`^scoreboard (?:objectives add ${OBJ} (?:dummy|minecraft\.used:minecraft\.carrot_on_a_stick)|players set #[a-z0-9_]+ ${OBJ} -?\d+)$`)],
    // give_machine iterator
    ["m_iter_set", R(String.raw`^scoreboard players set @s ${OBJ} \d+$`)],
    ["m_iter_init", R(String.raw`^execute unless score @s ${OBJ} matches \d+\.\.\d+ run scoreboard players set @s ${OBJ} 0$`)],
    ["ret_fn", R(String.raw`^execute if score @s ${OBJ} matches ${RANGE} run return run function ${FN}$`)],
    ["m_tellraw", /^tellraw @s \[.*\]$/],
];

export function validatePack(fs: PackFS, base: string, allowed: Map<string, number>, known: Set<string>, checkClips: Set<string>,
                                                            autoSources = true): string[] {
    const { R, F } = fnBase(base);
    const errs: string[] = [];
    const funcs = new Set<string>(), tags = new Map<string, string[]>();
    for (const k of fs.files.keys()) {
        const parts = k.split("/");
        if (parts[0] !== "data") continue;
        if (k.endsWith(".mcfunction")) {
            if (parts[2] !== "function") { errs.push(`function outside a function/ folder: ${k}`); continue; }
            funcs.add(`${parts[1]}:${parts.slice(3).join("/").slice(0, -".mcfunction".length)}`);
        } else if (k.endsWith(".json") && parts[2] === "tags" && parts[3] === "function") {
            let vals: unknown[];
            try { vals = JSON.parse(fs.read(k)!).values ?? []; if (!Array.isArray(vals)) throw new Error("values is not a list"); }
            catch (e) { errs.push(`broken function tag file ${k}: ${(e as Error).message}`); continue; }
            tags.set(`${parts[1]}:${parts.slice(4).join("/").slice(0, -5)}`, vals.map((v) => (typeof v === "string" ? v : String((v as { id?: unknown })?.id ?? ""))));
        }
    }
    // references into this function path must resolve; the merged pack's own (or other packs') are not ours to check
    for (const [t, vals] of tags) for (const v of vals) {
        if (!(v.startsWith(R) || v.startsWith("#" + R))) continue;
        if (v.startsWith("#")) { if (!tags.has(v.slice(1))) errs.push(`tag #${t}: missing tag ${v}`); }
        else if (!funcs.has(v)) errs.push(`tag #${t}: missing function ${v}`);
    }
    for (const need of [`${R}core/load`, `${R}core/tick`]) if (!funcs.has(need)) errs.push(`missing ${need}`);
    if (!(tags.get("minecraft:load") ?? []).includes(`${R}core/load`)) errs.push("core/load not in #minecraft:load");
    if (!(tags.get("minecraft:tick") ?? []).includes(`${R}core/tick`)) errs.push("core/tick not in #minecraft:tick");
    const man = readManifest(fs, base);
    const bySrc = new Map<string, string[]>();
    for (const [k, v] of Object.entries(man)) { if (!bySrc.has(v.source)) bySrc.set(v.source, []); bySrc.get(v.source)!.push(k); }
    // only meaningful when categories are assigned automatically (a fixed --source shares on purpose)
    if (autoSources && Object.keys(man).length <= SOURCE_POOL.length)
        for (const [src, ks] of bySrc) if (ks.length > 1) errs.push(`clips ${ks.sort().join(",")} share sound category '${src}' although free categories remain`);
    const refOk = (n: string, p: string, isTag = false) => (isTag ? tags.has(`${n}:${p}`) : funcs.has(`${n}:${p}`));
    for (const k of [...fs.files.keys()].sort()) {
        // only our functions: a merged pack may hold anything else (its own functions, other bases)
        if (!k.startsWith(F + "/") || !k.endsWith(".mcfunction")) continue;
        const parts = k.split("/");
        const fname = `${parts[1]}:${parts.slice(3).join("/").slice(0, -".mcfunction".length)}`;
        // path below this base's function folder: clips/<c>/[machine/<mode>/]...
        const rel = k.startsWith(F + "/") ? k.slice(F.length + 1).split("/") : [];
        const clip = rel.length > 2 && rel[0] === "clips" ? rel[1] : null;
        const clipSrc = clip ? man[clip]?.source : undefined;
        const machine = rel.length > 3 && rel[0] === "clips" && rel[2] === "machine";
        if (machine && !man[rel[1]]?.machine?.modes.includes(rel[3])) errs.push(`${fname}: machine function of a mode not in the manifest`);
        fs.read(k)!.split("\n").forEach((line, ln) => {
            const where = `${fname}:${ln + 1}`;
            if (!line || line.startsWith("#")) return;
            let kind: string | null = null, m: RegExpExecArray | null = null;
            for (const [kk, rx] of machine ? MACHINE_PATTERNS : PATTERNS) { m = rx.exec(line); if (m) { kind = kk; break; } }
            if (!kind || !m) { errs.push(`${where}: unrecognised command: ${line.slice(0, 120)}`); return; }
            if (kind === "playsound_global" || kind === "playsound_pos") {
                const ev = m[1], src = m[2], vol = +m[3], pit = +m[4];
                if (!SOURCES.has(src)) errs.push(`${where}: bad source ${src}`);
                if (clipSrc && src !== clipSrc) errs.push(`${where}: source ${src} != clip category ${clipSrc}`);
                if (!known.has(ev)) errs.push(`${where}: unknown sound event ${ev}`);
                else if (clip && checkClips.has(clip) && !allowed.has(ev)) errs.push(`${where}: event ${ev} not allowed (random/excluded)`);
                else if (clip && checkClips.has(clip) && !(vol > 0 && vol <= allowed.get(ev)! + 1e-4)) errs.push(`${where}: volume ${vol} out of range`);
                if (!(pit > 0 && pit <= 2)) errs.push(`${where}: pitch ${pit} outside (0, 2]`);
            } else if (kind === "stopsound") {
                if (!SOURCES.has(m[1])) errs.push(`${where}: bad source ${m[1]}`);
                if (m[2] === undefined && fname !== `${R}stop_all`) errs.push(`${where}: category-wide stopsound`);
                if (clipSrc && m[1] !== clipSrc) errs.push(`${where}: source ${m[1]} != clip category ${clipSrc}`);
                if (m[2] && !known.has(m[2])) errs.push(`${where}: unknown sound event ${m[2]}`);
            } else if (kind === "schedule") {
                if (!refOk(m[1], m[2])) errs.push(`${where}: schedules missing function ${m[1]}:${m[2]}`);
                if (+m[3] < 1) errs.push(`${where}: schedule delay must be >= 1t`);
            } else if (kind === "function") {
                if (!refOk(m[2], m[3], m[1] === "#")) errs.push(`${where}: calls missing ${m[1]}${m[2]}:${m[3]}`);
            } else if (!["objective", "score_misc", "tag", "tag_all", "cd_check", "pid", "kill_end", "kill", "give"].includes(kind) && !kind.startsWith("m_")) {
                const gs = m.slice(1).filter((x) => x !== undefined);
                if (!refOk(gs[gs.length - 2], gs[gs.length - 1])) errs.push(`${where}: calls missing function ${gs[gs.length - 2]}:${gs[gs.length - 1]}`);
            }
        });
    }
    return errs;
}
