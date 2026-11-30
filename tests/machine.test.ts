// Tick-level simulation of the one-command machine (built from its own build
// commands): repeating command blocks run from the tick after they get power and keep
// running while powered (vanilla CommandBlock.tick), chain blocks run in the same
// tick, impulse blocks once.  Checks that every sound plays on exactly its tick and
// that only the rows of the current part of the clip run.
import { describe, expect, it } from "vitest";
import * as oc from "../src/onecommand";
import * as snbt from "../src/snbt";
import type { TimelineEvent } from "../src/datapack";
import { syntheticTimeline } from "./timeline";

type Block = { kind: "repeating" | "chain" | "impulse"; facing: string; auto: boolean; cmd: string; powered: boolean };
type Marker = { id: number; tags: Set<string>; scores: Map<string, number> };
const STEP: Record<string, [number, number, number]> = { south: [0, 0, 1], north: [0, 0, -1], east: [1, 0, 0], west: [-1, 0, 0], up: [0, 1, 0], down: [0, -1, 0] };
const key = (x: number, y: number, z: number) => `${x},${y},${z}`;
const relc = (s: string) => (s === "~" ? 0 : Number(s.slice(1)));

class Sim {
    blocks = new Map<string, Block>();
    redstone = new Set<string>();
    scores = new Map<string, number>();
    markers: Marker[] = [];
    g = 1000;                                     // game time
    queue: string[] = [];                         // scheduled for this tick
    next: string[] = [];
    plays: { g: number; ev: string; marker?: number }[] = [];
    stops: { g: number; ev: string }[] = [];
    executed = 0;
    private nextId = 1;
    private player: Marker = { id: 0, tags: new Set(), scores: new Map() };
    /** simulate the player-side commands of the item clock (right-click statistic, cooldown, summon) */
    players = false;
    /** the player right-clicks the clip's carrot on a stick (the used statistic goes up) */
    click() { this.player.scores.set("sr_clip_one_u", (this.player.scores.get("sr_clip_one_u") ?? 0) + 1); }

    constructor(build: string[]) { for (const c of build) this.buildCmd(c); }

    private place(x: number, y: number, z: number, spec: string) {
        const m = /^(\w+)(?:\[(?:facing=(\w+)|[^\]]*)\])?(\{.*\})?$/.exec(spec);
        if (!m) throw new Error(`block spec ${spec}`);
        const kinds: Record<string, Block["kind"]> = { repeating_command_block: "repeating", chain_command_block: "chain", command_block: "impulse" };
        const k = key(x, y, z);
        this.redstone.delete(k);
        if (!kinds[m[1]]) { this.blocks.delete(k); if (m[1] === "redstone_block") this.setRedstone(x, y, z, true); return; }
        const nbt = m[3] ? (snbt.parse(m[3]) as Record<string, string>) : {};
        this.blocks.set(k, { kind: kinds[m[1]], facing: m[2] ?? "north", auto: nbt.auto === "1b", cmd: nbt.Command ?? "", powered: false });
    }
    private buildCmd(c: string) {
        let m: RegExpExecArray | null;
        if ((m = /^fill (\S+) (\S+) (\S+) (\S+) (\S+) (\S+) (\S+)$/.exec(c))) {
            const [a, b, cc, d, e, f] = m.slice(1, 7).map(relc);
            for (let x = Math.min(a, d); x <= Math.max(a, d); x++) for (let y = Math.min(b, e); y <= Math.max(b, e); y++)
                for (let z = Math.min(cc, f); z <= Math.max(cc, f); z++) this.place(x, y, z, m[7]);
        } else if ((m = /^setblock (\S+) (\S+) (\S+) (.+)$/.exec(c))) this.place(relc(m[1]), relc(m[2]), relc(m[3]), m[4]);
        else if ((m = /^data merge block (\S+) (\S+) (\S+) (\{.*\})$/.exec(c))) {
            this.blocks.get(key(relc(m[1]), relc(m[2]), relc(m[3])))!.cmd = (snbt.parse(m[4]) as Record<string, string>).Command;
        } else if (c.startsWith("scoreboard ")) this.run(c, null, [0, 0, 0]);
        else if (!/^(gamerule|kill|summon) /.test(c)) throw new Error(`build command ${c}`);
    }
    private setRedstone(x: number, y: number, z: number, on: boolean) {
        const k = key(x, y, z);
        if (on) this.redstone.add(k); else this.redstone.delete(k);
        for (const [dx, dy, dz] of Object.values(STEP)) {
            const nk = key(x + dx, y + dy, z + dz), b = this.blocks.get(nk);
            if (!b || b.kind === "chain") continue;
            const p = Object.values(STEP).some(([ax, ay, az]) => this.redstone.has(key(x + dx + ax, y + dy + ay, z + dz + az)));
            if (p !== b.powered) { b.powered = p; if (p && !b.auto) this.next.push(nk); }
        }
    }
    press(dz: number) { this.next.push(key(0, 0, dz)); }       // a button on the impulse block at (0, 0, dz)
    /** what the clock's summon does for a right-click (players are not simulated) */
    spawn() { const mk = { id: this.nextId++, tags: new Set(["sr_clip_one_new"]), scores: new Map() }; this.markers.push(mk); return mk; }

    tick() {
        this.queue = this.next; this.next = [];
        for (const k of this.queue) {
            const b = this.blocks.get(k)!, [x, y, z] = k.split(",").map(Number);
            this.chain(x, y, z);
            if (b.kind === "repeating" && (b.powered || b.auto)) this.next.push(k);
        }
        // auto repeating blocks (the item clock) run every tick from the start
        this.g++;
    }
    startAuto() { for (const [k, b] of this.blocks) if (b.kind === "repeating" && b.auto) this.next.push(k); }

    private chain(x: number, y: number, z: number) {
        for (;;) {
            const b = this.blocks.get(key(x, y, z))!;
            this.executed++;
            this.run(b.cmd, null, [x, y, z]);
            const [dx, dy, dz] = STEP[b.facing];
            const n = this.blocks.get(key(x + dx, y + dy, z + dz));
            if (!n || n.kind !== "chain") return;
            x += dx; y += dy; z += dz;
        }
    }

    private sel(s: string, self: Marker | null): Marker[] {
        if (s === "@s") return self ? [self] : [];
        if (s === "@a") return [this.player];                     // one listener / player
        const pt = /^@a\[tag=([\w.]+)\]$/.exec(s);
        if (pt) return this.player.tags.has(pt[1]) ? [this.player] : [];
        const pa = /^@a\[scores=\{(\w+)=(-?\d*)\.\.(-?\d*)\}\]$/.exec(s);
        if (pa) {
            const v = this.player.scores.get(pa[1]);
            return v !== undefined && v >= (pa[2] === "" ? -Infinity : +pa[2]) && v <= (pa[3] === "" ? Infinity : +pa[3]) ? [this.player] : [];
        }
        const m = /^@e\[type=marker,tag=([\w.]+)(?:,scores=\{(\w+)=(-?\d*)(\.\.)?(-?\d*)\})?\]$/.exec(s);
        if (!m) throw new Error(`selector ${s}`);
        return this.markers.filter((mk) => {
            if (!mk.tags.has(m[1])) return false;
            if (!m[2]) return true;
            const v = mk.scores.get(m[2]);
            if (v === undefined) return false;
            const lo = m[3] === "" ? -Infinity : +m[3], hi = m[4] ? (m[5] === "" ? Infinity : +m[5]) : lo;
            return v >= lo && v <= hi;
        });
    }
    private range(r: string) { const [a, b] = r.includes("..") ? r.split("..") : [r, r]; return [a === "" ? -Infinity : +a, b === "" ? Infinity : +b]; }
    private getScore(h: string, o: string, self: Marker | null) {
        if (h === "@s") return self!.scores.get(o);
        return this.scores.get(`${h}|${o}`);
    }
    private setScore(h: string, o: string, v: number, self: Marker | null) {
        if (h === "@s") self!.scores.set(o, v | 0);
        else if (h.startsWith("@e")) this.sel(h, self).forEach((mk) => mk.scores.set(o, v | 0));
        else this.scores.set(`${h}|${o}`, v | 0);
    }

    run(c: string, self: Marker | null, at: [number, number, number]): void {
        let m: RegExpExecArray | null;
        if (!this.players && (c.includes("@a[scores=") || c.includes(" weapon."))) return;   // players not simulated
        if (c.startsWith("execute ")) {
            let rest = c.slice(8);
            const tok = () => { const i = rest.indexOf(" "); const t = i < 0 ? rest : rest.slice(0, i); rest = i < 0 ? "" : rest.slice(i + 1); return t; };
            const selTok = () => { const t = /^(@\w(?:\[[^\]]*(?:\{[^}]*\})?[^\]]*\])?)/.exec(rest)![1]; rest = rest.slice(t.length).trimStart(); return t; };
            let store: [string, string] | null = null;
            for (;;) {
                const t = tok();
                if (t === "run") break;
                if (t === "if" || t === "unless") {
                    const kind = tok();
                    let ok: boolean;
                    if (kind === "score") { const h = tok(), o = tok(); tok(); const [lo, hi] = this.range(tok()); const v = this.getScore(h, o, self); ok = v !== undefined && v >= lo && v <= hi; }
                    else if (kind === "entity") ok = this.sel(selTok(), self).length > 0;
                    else if (kind === "items") {                          // the player holds the clip's item in the main hand
                        tok(); tok(); const slot = tok();
                        const item = /^(\S+?\[[^\]]*\]|\S+)/.exec(rest)![1]; rest = rest.slice(item.length).trimStart();
                        ok = slot === "weapon.mainhand" && (item === "carrot_on_a_stick" || item.includes("audio_player"));
                    } else throw new Error(`execute if ${kind}`);
                    if (ok !== (t === "if")) return;
                } else if (t === "as" || t === "at") {
                    const ents = this.sel(selTok(), self);
                    const tail = rest;
                    for (const e of ents) this.run(`execute ${store ? `store result score ${store[0]} ${store[1]} ` : ""}${tail}`, t === "as" ? e : (self ?? e), at);
                    if (t === "at" && ents.length) this.lastAt = ents;
                    return;
                } else if (t === "store") { tok(); tok(); store = [tok(), tok()]; }
                else if (t === "anchored") tok();
                else if (t === "positioned") { tok(); tok(); tok(); }
                else throw new Error(`execute ${t} in ${c}`);
            }
            if (store) {
                if (rest !== "time query gametime") throw new Error(`store ${rest}`);
                this.setScore(store[0], store[1], this.g, self);
                return;
            }
            return this.run(rest, self, at);
        }
        if ((m = /^summon marker ~ ~ ~ (\{.*\})$/.exec(c))) {
            const tags = (snbt.parse(m[1]) as { Tags: string[] }).Tags;
            this.markers.push({ id: this.nextId++, tags: new Set(tags), scores: new Map() });
        } else if ((m = /^scoreboard players reset (\S+) (\S+)$/.exec(c))) this.sel(m[1], self).forEach((p) => p.scores.delete(m![2]));
        else if ((m = /^scoreboard players (set|add|remove) (\S+) (\S+) (-?\d+)$/.exec(c))) {
            const targets = m[2].startsWith("@e") || m[2].startsWith("@a") ? this.sel(m[2], self) : [null];
            for (const t of targets) {
                const h = t ? "@s" : m[2], cur = this.getScore(h, m[3], t) ?? 0, v = +m[4];
                this.setScore(h, m[3], m[1] === "set" ? v : m[1] === "add" ? cur + v : cur - v, t);
            }
        } else if ((m = /^scoreboard players operation (\S+) (\S+) -= (\S+) (\S+)$/.exec(c))) {
            this.setScore(m[1], m[2], (this.getScore(m[1], m[2], self) ?? 0) - (this.getScore(m[3], m[4], self) ?? 0), self);
        } else if (/^scoreboard objectives add /.test(c)) { /* nothing */ }
        else if ((m = /^setblock (\S+) (\S+) (\S+) (redstone_block|air)$/.exec(c))) this.setRedstone(at[0] + relc(m[1]), at[1] + relc(m[2]), at[2] + relc(m[3]), m[4] === "redstone_block");
        else if ((m = /^playsound minecraft:?(\S+) /.exec(c)) || (m = /^playsound (\S+) /.exec(c))) this.plays.push({ g: this.g, ev: m[1], marker: self?.id });
        else if ((m = /^stopsound \S+ \S+ (\S+)$/.exec(c))) this.stops.push({ g: this.g, ev: m[1] });
        else if ((m = /^kill (\S+)$/.exec(c))) { const dead = new Set(this.sel(m[1], self)); this.markers = this.markers.filter((mk) => !dead.has(mk)); }
        else if ((m = /^tag (\S+) (add|remove) (\S+)$/.exec(c))) this.sel(m[1], self).forEach((mk) => (m![2] === "add" ? mk.tags.add(m![3]) : mk.tags.delete(m![3])));
        else throw new Error(`command ${c}`);
    }
    lastAt: Marker[] = [];
    running() { return this.next.length; }
}

const strip = (e: string) => e.replace(/^minecraft:/, "");
const plays = (tl: TimelineEvent[]) => tl.flatMap((e) => (e.action === "play" ? [{ t: e.tick, ev: strip(e.event) }] : [])).sort((a, b) => a.t - b.t || (a.ev < b.ev ? -1 : 1));
/** a dense timeline: bursts of many sounds in one tick (more than a row holds), gaps of silence */
function dense(): TimelineEvent[] {
    const tl: TimelineEvent[] = [];
    let seed = 7; const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x80000000; };
    for (let t = 0; t < 400; t++) {
        const n = t % 97 === 5 ? 60 : t > 150 && t < 230 ? 0 : Math.floor(rnd() * 4);
        for (let i = 0; i < n; i++) tl.push({ tick: t, action: "play", event: `minecraft:e${Math.floor(rnd() * 40)}`, pitch: 1, volume: 0.5 });
        if (rnd() < 0.1) tl.push({ tick: t, action: "stop", event: `minecraft:e${Math.floor(rnd() * 40)}` });
    }
    tl.push({ tick: 400, action: "end", stop_events: ["minecraft:e3"] });
    return tl;
}

/** about the size of a 71 s clip: 3,700 sounds and 2,000 stops of 250 events over 1,429 ticks */
function large(): TimelineEvent[] {
    let seed = 3; const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x80000000; };
    const tl: TimelineEvent[] = [];
    for (let i = 0; i < 3700; i++) tl.push({ tick: Math.floor(rnd() * 1429), action: "play", event: `minecraft:e${Math.floor(rnd() * 250)}`, pitch: 1, volume: 0.5 });
    for (let i = 0; i < 2000; i++) tl.push({ tick: Math.floor(rnd() * 1429), action: "stop", event: `minecraft:e${Math.floor(rnd() * 250)}` });
    tl.sort((a, b) => a.tick - b.tick);
    tl.push({ tick: 1429, action: "end", stop_events: [] });
    return tl;
}

describe("one-command machine (simulated)", () => {
    it("item: real right-clicks (statistic, cooldown, summon) start overlapping playbacks", () => {
        for (const tl of [syntheticTimeline(), dense()]) {
            const { info } = oc.build(tl, "clip_one", "voice", "item", 10);
            const want = plays(tl), T = Math.max(...tl.map((e) => e.tick));
            for (const off of [11, 12, 15, 20, 30]) {
                const sim = new Sim(info.buildCommands);
                sim.players = true;
                sim.startAuto();
                sim.tick();
                sim.click();
                for (let i = 0; i < off; i++) sim.tick();
                const powered = sim.redstone.size > 0;
                sim.click();
                for (let i = 0; i < T + 70; i++) sim.tick();
                const ids = [...new Set(sim.plays.map((q) => q.marker))];
                expect(ids.length, `second click ${off} ticks later (rows powered: ${powered})`).toBe(2);
                for (const id of ids) {
                    const mine = sim.plays.filter((q) => q.marker === id), g0 = mine[0].g - want[0].t;
                    expect(mine.map((q) => ({ t: q.g - g0, ev: q.ev })).sort((x, y) => x.t - y.t || (x.ev < y.ev ? -1 : 1))).toEqual(want);
                }
            }
        }
    });

    it("item: clicking fast starts a playback whenever the cooldown is over (clicks in it do not extend it)", () => {
        const { info } = oc.build(dense(), "clip_one", "voice", "item", 10);
        const sim = new Sim(info.buildCommands);
        sim.players = true;
        sim.startAuto();
        sim.tick();
        for (let t = 0; t <= 30; t++) { if (t % 3 === 0) sim.click(); sim.tick(); }
        for (let i = 0; i < 40; i++) sim.tick();
        // clicks at 0, 3, ..., 30 with a 10-tick cooldown: playbacks from the clicks at 0, 12 and 24
        expect(new Set(sim.plays.map((q) => q.marker)).size).toBe(3);
    });

    it("item: a second click at any offset plays fully (sweep)", () => {
        for (const tl of [syntheticTimeline(), dense()]) {
            const { info } = oc.build(tl, "clip_one", "voice", "item");
            const want = plays(tl), T = Math.max(...tl.map((e) => e.tick));
            const bad: number[] = [];
            for (let off = 1; off <= 60; off++) {
                const sim = new Sim(info.buildCommands);
                sim.startAuto();
                sim.tick();
                const a = sim.spawn();
                for (let i = 0; i < off; i++) sim.tick();
                const b = sim.spawn();
                for (let i = 0; i < T + 70; i++) sim.tick();
                for (const mk of [a, b]) {
                    const mine = sim.plays.filter((q) => q.marker === mk.id);
                    const g0 = mine.length ? mine[0].g - want[0].t : 0;
                    if (JSON.stringify(mine.map((q) => ({ t: q.g - g0, ev: q.ev })).sort((x, y) => x.t - y.t || (x.ev < y.ev ? -1 : 1))) !== JSON.stringify(want)) bad.push(off);
                }
            }
            expect(bad).toEqual([]);
        }
    }, 60000);
    it("a long clip runs a few dozen commands per tick instead of the whole machine", () => {
        const tl = large();
        const { parts, info } = oc.build(tl, "clip_one", "voice", "global");
        const sim = new Sim(info.buildCommands);
        sim.press(2);
        const per: number[] = [];
        for (let i = 0; i < 1460; i++) { const e0 = sim.executed; sim.tick(); per.push(sim.executed - e0); }
        const steady = per.slice(10, 1420), mean = steady.reduce((a, b) => a + b, 0) / steady.length;
        console.log(`[machine] large clip: ${info.commandBlocksTotal} blocks in ${parts.length} parts, chain ${info.chainDims.x}x${info.chainDims.z}x${info.chainDims.y}, ` +
            `${mean.toFixed(0)} commands / tick on average, ${Math.max(...steady)} at most (all-on design: ${info.commandBlocksTotal})`);
        expect(Math.max(...steady)).toBeLessThan(200);
        expect(sim.plays.length).toBe(3700);
    });

    for (const [name, tl] of [["short clip", syntheticTimeline()], ["dense bursts and silence", dense()]] as const) {
        it(`global: every sound on its tick, restart and stop, only the current rows run (${name})`, () => {
            const { info } = oc.build(tl, "clip_one", "voice", "global");
            const sim = new Sim(info.buildCommands);
            const T = Math.max(...tl.map((e) => e.tick)), want = plays(tl);
            for (let i = 0; i < 5; i++) sim.tick();
            expect(sim.running()).toBe(0);                        // idle: nothing scheduled
            sim.press(2);
            let peak = 0;
            for (let i = 0; i < T + 20; i++) { const e0 = sim.executed; sim.tick(); peak = Math.max(peak, sim.executed - e0); }
            const g0 = sim.plays[0].g - want[0].t;
            const got = sim.plays.map((p) => ({ t: p.g - g0, ev: p.ev })).sort((a, b) => a.t - b.t || (a.ev < b.ev ? -1 : 1));
            expect(got).toEqual(want);
            expect(sim.running()).toBe(0);                        // all rows switched themselves off
            expect(sim.redstone.size).toBe(0);
            const rowLen = Math.max(...info.rows.filter((r) => r.name.startsWith("play_")).map((r) => r.commands.length));
            console.log(`[machine] ${name}: ${info.commandBlocksTotal} blocks, ${info.rows.length} rows, longest row ${rowLen}, peak ${peak} commands / tick`);
            expect(peak).toBeLessThanOrEqual(3 * Math.max(...info.rows.map((r) => r.commands.length)));
            // restart in the middle: the old playback stops, the new one starts from tick 0
            sim.plays = []; sim.press(2);
            for (let i = 0; i < Math.floor(T / 2); i++) sim.tick();
            sim.press(2);
            const restartAt = sim.g;
            for (let i = 0; i < T + 20; i++) sim.tick();
            const after = sim.plays.filter((p) => p.g > restartAt + 1);
            const g1 = after[0].g - want[0].t;
            expect(after.map((p) => ({ t: p.g - g1, ev: p.ev })).sort((a, b) => a.t - b.t || (a.ev < b.ev ? -1 : 1))).toEqual(want);
            // stop: nothing plays afterwards, every event of the clip gets a stopsound
            sim.plays = []; sim.stops = []; sim.press(2);
            for (let i = 0; i < 40; i++) sim.tick();
            sim.press(5);
            const stopAt = sim.g;
            for (let i = 0; i < T + 20; i++) sim.tick();
            expect(sim.plays.filter((p) => p.g > stopAt + 1)).toEqual([]);
            expect(new Set(sim.stops.filter((s) => s.g > stopAt).map((s) => s.ev)).size).toBeGreaterThan(0);
            expect(sim.running()).toBe(0);
        });

        it(`item: overlapping playbacks each hear every sound on its tick (${name})`, () => {
            const { info } = oc.build(tl, "clip_one", "voice", "item");
            const sim = new Sim(info.buildCommands);
            sim.startAuto();
            const T = Math.max(...tl.map((e) => e.tick)), want = plays(tl);
            for (let i = 0; i < 3; i++) sim.tick();
            const a = sim.spawn();
            for (let i = 0; i < 37; i++) sim.tick();
            const b = sim.spawn();
            for (let i = 0; i < T + 60; i++) sim.tick();
            for (const mk of [a, b]) {
                const mine = sim.plays.filter((p) => p.marker === mk.id);
                const g0 = mine[0].g - want[0].t;
                expect(mine.map((p) => ({ t: p.g - g0, ev: p.ev })).sort((x, y) => x.t - y.t || (x.ev < y.ev ? -1 : 1))).toEqual(want);
            }
            expect(sim.markers).toEqual([]);                      // killed after the last tick
            expect(sim.redstone.size).toBe(0);
            expect(sim.running()).toBe(1);                        // only the clock
        });
    }
});
