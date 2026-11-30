// sounds.json parsing: flatten events into weighted file variants, group events
// that play identical audio (aliases), pitch grid.

export interface Variant {
    file: string;      // path relative to sounds/, without .ogg, no namespace
    volume: number;
    pitch: number;
    prob: number;      // selection probability within the event
    stream: boolean;
}

export interface SoundGroup {
    gid: number;
    variants: Variant[];
    events: string[];
    randomScore: number;  // max pairwise variant distance (0 = identical)
}

export const isRandom = (g: SoundGroup) => g.variants.length > 1;

/** Largest command volume that keeps the effective gain linear. */
export function ampCap(g: SoundGroup, boost: boolean): number {
    const vmax = Math.max(...g.variants.map((v) => v.volume));
    const cap = vmax > 0 ? 1 / vmax : 0;
    return boost ? cap : Math.min(1, cap);
}

export function clampPitch(p: number): number {
    return Math.round(Math.min(2, Math.max(0.5, p)) * 1e5) / 1e5;
}

export const pitchKey = (p: number) => p.toFixed(5);

export function effPitches(g: SoundGroup, cmdPitch: number): number[] {
    return g.variants.map((v) => clampPitch(cmdPitch * v.pitch));
}

const stripNs = (n: string) => (n.includes(":") ? n.split(":", 2)[1] : n);

/** Sound event / file ids that are safe to put into commands and URLs. */
export const SAFE_ID = /^[a-z0-9_./-]+$/;
const safeEntry = (e: RawEntry) => SAFE_ID.test(stripNs(typeof e === "string" ? e : e.name));

type RawEntry = string | { name: string; volume?: number; pitch?: number; weight?: number; stream?: boolean; type?: string };
type RawEvent = { sounds?: RawEntry[]; replace?: boolean; subtitle?: string };

export interface CatalogStats {
    events_total: number; excluded_music: number; excluded_stream: number;
    excluded_missing_or_empty: number; excluded_prefix: number;
    groups?: number; groups_deterministic?: number; groups_random?: number;
}

export class Catalog {
    raw: Record<string, RawEvent>;
    private flat = new Map<string, Variant[] | null>();
    missingFiles = new Set<string>();

    constructor(soundsJson: Record<string, RawEvent>, private hasFile: (rel: string) => boolean = () => true) {
        this.raw = {};
        // ids go into commands and URLs as they are: events (or files) with any other character are dropped
        for (const [k, v] of Object.entries(soundsJson)) {
            const id = stripNs(k);
            if (SAFE_ID.test(id) && (v.sounds ?? []).every(safeEntry)) this.raw[id] = v;
        }
    }

    /** Every file any event can play (to decide what to download). */
    allFiles(): string[] {
        const s = new Set<string>();
        for (const ev of Object.values(this.raw))
            for (const e of ev.sounds ?? []) {
                const o = typeof e === "string" ? { name: e } : e;
                if (o.type !== "event") s.add(stripNs(o.name));
            }
        return [...s].sort();
    }

    private totalWeight(name: string, stack: string[] = []): number {
        const ev = this.raw[name];
        if (!ev || stack.includes(name)) return 0;
        let tot = 0;
        for (const e of ev.sounds ?? []) {
            if (typeof e === "object" && e.type === "event") tot += this.totalWeight(stripNs(e.name), [...stack, name]);
            else tot += typeof e === "object" ? Number(e.weight ?? 1) : 1;
        }
        return tot;
    }

    /** Weighted file variants an event can play; null if unusable. */
    flatten(name: string, stack: string[] = []): Variant[] | null {
        if (!stack.length && this.flat.has(name)) return this.flat.get(name)!;
        const ev = this.raw[name];
        if (!ev || stack.includes(name)) return null;
        const items: [number, Variant[]][] = [];
        for (let e of ev.sounds ?? []) {
            if (typeof e === "string") e = { name: e };
            const vol = Number(e.volume ?? 1), pit = Number(e.pitch ?? 1), stream = Boolean(e.stream ?? false);
            if (e.type === "event") {
                const subName = stripNs(e.name);
                const sub = this.flatten(subName, [...stack, name]);
                if (sub === null) return null;
                const w = this.totalWeight(subName);
                // Minecraft multiplies the referencing entry's volume/pitch and ORs stream
                items.push([w, sub.map((v) => ({ file: v.file, volume: v.volume * vol, pitch: v.pitch * pit, prob: v.prob, stream: v.stream || stream }))]);
            } else {
                const w = Number(e.weight ?? 1);
                const rel = stripNs(e.name);
                if (!this.hasFile(rel)) { this.missingFiles.add(rel); return null; }
                items.push([w, [{ file: rel, volume: vol, pitch: pit, prob: 1, stream }]]);
            }
        }
        const tot = items.reduce((s, [w]) => s + (w > 0 ? w : 0), 0);
        let res: Variant[] | null = null;
        if (tot > 0) {
            const merged = new Map<string, Variant>();
            for (const [w, vs] of items) {
                if (w <= 0) continue;
                for (const v of vs) {
                    const k = `${v.file}\u0000${v.volume.toFixed(5)}\u0000${v.pitch.toFixed(5)}\u0000${v.stream}`;
                    const m = merged.get(k);
                    if (m) m.prob += (w / tot) * v.prob;
                    else merged.set(k, { ...v, prob: (w / tot) * v.prob });
                }
            }
            res = [...merged.entries()].sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)).map(([, v]) => v);
        }
        if (!stack.length) this.flat.set(name, res);
        return res;
    }

    buildGroups(includeMusic = false, includeStreams = false, excludePrefixes: string[] = []): { groups: SoundGroup[]; stats: CatalogStats } {
        const stats: CatalogStats = { events_total: Object.keys(this.raw).length, excluded_music: 0, excluded_stream: 0, excluded_missing_or_empty: 0, excluded_prefix: 0 };
        const bySig = new Map<string, SoundGroup>();
        for (const name of Object.keys(this.raw).sort()) {
            if (!includeMusic && (name.startsWith("music.") || name.startsWith("music_disc."))) { stats.excluded_music++; continue; }
            if (excludePrefixes.some((p) => name.startsWith(p))) { stats.excluded_prefix++; continue; }
            const vs = this.flatten(name);
            if (!vs || !vs.length) { stats.excluded_missing_or_empty++; continue; }
            if (!includeStreams && vs.some((v) => v.stream)) { stats.excluded_stream++; continue; }
            const sig = vs.map((v) => `${v.file}:${v.volume.toFixed(4)}:${v.pitch.toFixed(4)}:${v.prob.toFixed(4)}`).join("|");
            let g = bySig.get(sig);
            if (!g) { g = { gid: bySig.size, variants: vs, events: [], randomScore: 0 }; bySig.set(sig, g); }
            g.events.push(name);
        }
        const groups = [...bySig.values()];
        stats.groups = groups.length;
        stats.groups_deterministic = groups.filter((g) => !isRandom(g)).length;
        stats.groups_random = groups.filter(isRandom).length;
        return { groups, stats };
    }
}

/** '-12:12:1' -> command pitches 2^(k/12); a comma list of semitones too ('0' = no pitching). */
/** Most pitch steps a grid may have (each one is a full set of templates). */
export const MAX_PITCHES = 97;

export function pitchGrid(spec: string): number[] {
    spec = spec.trim();
    let semis: number[];
    if (spec.includes(":")) {
        const [lo0, hi0, st] = spec.split(":").map(Number);
        // playsound pitches are 0.5..2 (±12 semitones); a zero, negative or tiny step is not a grid
        const lo = Math.max(lo0, -12), hi = Math.min(hi0, 12);
        if (!(st > 0) || !Number.isFinite(lo) || !Number.isFinite(hi) || hi < lo || (hi - lo) / st > MAX_PITCHES) return [];
        const n = Math.floor((hi - lo) / st + 1e-9) + 1;
        semis = Array.from({ length: n }, (_, i) => lo + i * st);
    } else semis = spec.split(",").filter((s) => s.trim()).map(Number).filter(Number.isFinite);
    const out = [...new Set(semis.map((s) => Math.round(2 ** (s / 12) * 1e6) / 1e6))].sort((a, b) => a - b);
    return out.filter((p) => p >= 0.5 - 1e-9 && p <= 2 + 1e-9);
}
