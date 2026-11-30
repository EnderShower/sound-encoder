// Compile a timeline into "one-command" command-block contraptions.
// Every part is ONE command (<= 32,500 chars):
//
//   summon falling_block(redstone_block)  lands on top of the command block P
//     falling_block(activator_rail)       lands on the redstone block
//       command_block_minecart x N        run their Command once, in order
//
// Part 1 summons an anchor marker (sra_<clip>) at its own command block O; every
// build command of every part is `execute at @n[type=marker,tag=sra_<clip>] run ...`
// relative to O, so parts 2..N can be placed anywhere, in any order.  Each part
// counts itself once in the anchor's sr_parts score; the N-th removes the anchor.
//
// Machine (relative to O, +x east, +y up, +z south): buttons at (0,0,2) / (0,0,5);
// independent chains ("rows", see machineRows) at x 2..R+1, y 0..H-1, z 0..L-1, each
// powered by a redstone block at its spot z = -1 only while its part of the clip
// plays; a shell of one terracotta colour (floor/ceiling) and the matching stained
// glass (walls).
import * as snbt from "./snbt";
import { fmt, HEAR_RANGE, TimelineEvent } from "./datapack";
import { t } from "./i18n";
import { maxOf } from "./util";

export const MAX_CHARS = 32500;
export const NBT_STRING_BYTES = 65535;
export const MACHINE_X0 = 2;
const SEGMENT = 16;
export const COLORS = ["white", "orange", "magenta", "light_blue", "yellow", "lime", "pink", "gray",
    "light_gray", "cyan", "purple", "blue", "brown", "green", "red", "black"];
const PARTS_OBJ = "sr_parts";

export interface OCPart { index: number; command: string; minecartCommands: string[]; blocks: number; itemCommand: string; itemMinecartCommands: string[] }
export interface OCInfo {
    mode: string; parts: number; chars: number[]; itemChars: number[]; chainBlocks: number; controlBlocks: number;
    commandBlocksTotal: number; chainDims: { x: number; y: number; z: number }; shellColor: string;
    footprint: { x: number; y: number; z: number }; chainCommands: string[]; buildCommands: string[];
    /** the command block chains, each with its resolved commands (head first) */
    rows: { name: string; auto: boolean; commands: string[] }[];
    /** drop: part 1 also builds an installer west of the machine (see installerChain) */
    install: InstallMode;
}

const rel = (v: number) => (v === 0 ? "~" : `~${v}`);
export const anchorTag = (clip: string) => `sra_${clip}`;
export const anchorSel = (clip: string) => `@n[type=marker,tag=${anchorTag(clip)}]`;
const anchored = (clip: string, cmd: string) => `execute at ${anchorSel(clip)} run ${cmd}`;

// ---------------------------------------------------------------------------
// machine = independent command block chains ("rows"); only the rows whose part of
// the clip is playing are powered, so a long clip costs ~2 rows of commands per tick
// ---------------------------------------------------------------------------

/** A command of a row: plain, or a setblock at a redstone spot (`on` = that row's spot gets a
 * redstone block, `off` = this row's own spot gets air), behind an `execute ... run ` prefix (or ""). */
export type RowCmd = string | { pre: string; on?: number; off?: true };
export interface MRow { name: string; auto: boolean; cmds: RowCmd[] }

/**
 * The rows of a machine for a timeline, with playback rows of at most `cap` sounds.
 *
 * Every row works out the playback tick n itself from the game time (n = gametime -
 * start), so the order in which chains run within a tick does not matter.  A row is
 * powered (redstone block at its spot) by the row before it 2 ticks ahead of its first
 * sound - a repeating block starts the tick after it gets power - and removes its own
 * redstone block once n has left its range.  Restart and stop just move the start
 * time: every row that is not needed switches itself off.  When one tick holds more
 * sounds than a row, the following rows are switched on together with it.
 *
 * global: buttons power START (stop sounds, start = now + 2, power the first rows) and
 *         STOP (start = never, stop sounds); nothing runs while idle.
 * item:   an always-on CLOCK starts a marker per right-click (its own start time) and
 *         powers the first rows; every row serves every marker in its range.
 */
export function machineRows(tl: TimelineEvent[], clip: string, source: string, mode: string, cooldown: number, hearRange: number, cap: number) {
    const strip = (e: string) => e.split(":")[1] ?? e;
    const T = maxOf(tl.map((e) => e.tick));
    const allEvents = [...new Set(tl.flatMap((e) => (e.action === "end" ? e.stop_events : [e.event])).map(strip))].sort();
    const fp = `#${clip}`, st = `#${clip}_s`, tag = `sr_${clip}`, fresh = `sr_${clip}_new`, useObj = `sr_${clip}_u`, cdObj = `sr_${clip}_c`;
    const M = (sc = "") => `@e[type=marker,tag=${tag}${sc}]`, near = `@a[distance=..${hearRange}]`;
    const global = mode === "global";
    if (!global && mode !== "item") throw new Error("mode must be global|item");

    // timed commands, by tick
    const ev: { t: number; cmd: string }[] = [];
    const at = (t: number) => (global ? `execute if score ${fp} sr_t matches ${t} ` : `execute at ${M(`,scores={sr_n=${t}}`)} `);
    for (const e of tl) {
        const stops = e.action === "end" ? e.stop_events : e.action === "stop" ? [e.event] : [];
        for (const s of stops) ev.push({ t: e.tick, cmd: `${at(e.tick)}run stopsound ${global ? "@a" : near} ${source} ${strip(s)}` });
        if (e.action === "play") ev.push({ t: e.tick, cmd: global
            ? `${at(e.tick)}as @a at @s anchored eyes run playsound ${strip(e.event)} ${source} @s ^ ^ ^ ${fmt(e.volume, 4)} ${fmt(e.pitch, 5)}`
            : `${at(e.tick)}run playsound ${strip(e.event)} ${source} @a ~ ~ ~ ${fmt(e.volume, 4)} ${fmt(e.pitch, 5)}` });
    }
    if (!global) ev.push({ t: T + 1, cmd: `kill ${M(`,scores={sr_n=${T + 1}..}`)}` });

    const head = global
        ? [`execute store result score ${fp} sr_t run time query gametime`, `scoreboard players operation ${fp} sr_t -= ${st} sr_t`]
        : [`execute as ${M()} store result score @s sr_n run time query gametime`, `execute as ${M()} run scoreboard players operation @s sr_n -= @s sr_s`];
    const when = (n: number) => (global ? `execute if score ${fp} sr_t matches ${n} run ` : `execute if entity ${M(`,scores={sr_n=${n}}`)} run `);
    const outside = (a: number, b: number) => (global ? `execute unless score ${fp} sr_t matches ${a}..${b} run ` : `execute unless entity ${M(`,scores={sr_n=${a}..${b}}`)} run `);

    // playback rows: start / end tick, trigger tick tau (powered then, running from tau + 1) and parent
    const CTRL = -1;
    const play: { cmds: string[]; start: number; end: number; tau: number; parent: number }[] = [];
    for (let i = 0; i < ev.length; i += cap) {
        const chunk = ev.slice(i, i + cap), k = play.length;
        const prev = play[k - 1];
        const start = k === 0 ? 0 : Math.min(chunk[0].t, prev.end + 1);
        const end = Math.max(chunk[chunk.length - 1].t, start);
        let tau = -2, parent = CTRL;
        if (prev) {
            if (prev.tau + 1 <= start - 1) { parent = k - 1; tau = Math.max(prev.tau + 1, start - 2); }
            else { parent = prev.parent; tau = prev.tau; }      // too close for the previous row: switched on along with it
        }
        play.push({ cmds: chunk.map((e) => e.cmd), start, end, tau, parent });
    }

    const rows: MRow[] = [];
    const base = global ? 3 : 2;                            // global: START, STOP, SOUNDS_OFF; item: CLOCK, STOP
    const childrenOf = (p: number) => play.flatMap((r, c) => (r.parent === p ? [base + c] : []));
    let controls: [number, number][];
    if (global) {
        const SOUNDS_OFF = 2;
        rows.push({ name: "start", auto: false, cmds: [{ pre: "", on: SOUNDS_OFF }, `execute store result score ${st} sr_t run time query gametime`,
            `scoreboard players add ${st} sr_t 2`, ...childrenOf(CTRL).map((r) => ({ pre: "", on: r })), { pre: "", off: true as const }] });
        rows.push({ name: "stop", auto: false, cmds: [`scoreboard players set ${st} sr_t 2147483647`, { pre: "", on: SOUNDS_OFF }, { pre: "", off: true as const }] });
        rows.push({ name: "sounds_off", auto: false, cmds: [...allEvents.map((e) => `stopsound @a ${source} ${e}`), { pre: "", off: true as const }] });
        controls = [[2, 0], [5, 1]];
    } else {
        const item = `carrot_on_a_stick[custom_data~{audio_player:${snbt.quote(clip)}}]`;
        const go = `sr_${clip}_go`;
        rows.push({ name: "clock", auto: true, cmds: [
            `scoreboard players remove @a[scores={${cdObj}=1..}] ${cdObj} 1`,
            // players whose click starts a playback (not in cooldown, holding the clip's item)
            `execute as @a[scores={${useObj}=1..}] unless score @s ${cdObj} matches 1.. if items entity @s weapon.mainhand ${item} run tag @s add ${go}`,
            `execute as @a[scores={${useObj}=1..}] unless score @s ${cdObj} matches 1.. unless items entity @s weapon.mainhand carrot_on_a_stick if items entity @s weapon.offhand ${item} run tag @s add ${go}`,
            // a new marker carries only the "new" tag until its start time is set: rows (which may run
            // before the clock in a tick) must never compute a playback tick from an unset start
            `execute as @a[tag=${go}] at @s anchored eyes positioned ^ ^ ^ run summon marker ~ ~ ~ {Tags:[${snbt.quote(fresh)}]}`,
            // only a click that starts a playback sets the cooldown: clicks during it do not extend it
            `scoreboard players set @a[tag=${go}] ${cdObj} ${Math.trunc(cooldown)}`,
            `tag @a[tag=${go}] remove ${go}`,
            `scoreboard players reset @a[scores={${useObj}=1..}] ${useObj}`,
            `execute as @e[type=marker,tag=${fresh}] store result score @s sr_s run time query gametime`,
            `scoreboard players add @e[type=marker,tag=${fresh}] sr_s 2`,
            ...childrenOf(CTRL).map((r) => ({ pre: `execute if entity @e[type=marker,tag=${fresh}] run `, on: r })),
            `tag @e[type=marker,tag=${fresh}] add ${tag}`,
            `tag @e[type=marker,tag=${fresh}] remove ${fresh}`,
        ] });
        rows.push({ name: "stop", auto: false, cmds: [...allEvents.map((e) => `execute at ${M()} run stopsound ${near} ${source} ${e}`), `kill ${M()}`, { pre: "", off: true as const }] });
        controls = [[2, 1]];
    }
    play.forEach((r, k) => rows.push({ name: `play_${k}`, auto: false, cmds: [
        ...head, ...r.cmds,
        ...childrenOf(k).map((c) => ({ pre: when(play[c - base].tau), on: c })),
        { pre: outside(r.tau, r.end + 1), off: true as const },
    ] }));
    const setup = global
        ? [`scoreboard objectives add sr_t dummy`, `scoreboard players set ${st} sr_t 2147483647`]
        : [`scoreboard objectives add sr_n dummy`, `scoreboard objectives add sr_s dummy`,
                `scoreboard objectives add ${useObj} minecraft.used:minecraft.carrot_on_a_stick`, `scoreboard objectives add ${cdObj} dummy`];
    return { rows, setup, controls, playRows: play, firstPlayRow: base };
}

/**
 * Grid placement of rows: line r of the grid is at x = MACHINE_X0 + r % R, y = r / R;
 * a row starts at z = 0 (its redstone spot is z = -1) and snakes over consecutive
 * lines of one layer when it is longer than L (south, east, north, east, ...).
 */
export function placeRows(lens: number[], L: number, R: number) {
    const start: number[] = [];
    let line = 0;
    for (const n of lens) {
        const k = Math.ceil(n / L);
        if (k > R) throw new Error("row longer than a layer");
        if ((line % R) + k > R) line = Math.ceil(line / R) * R;   // a snake stays in one layer
        start.push(line);
        line += k;
    }
    const H = Math.max(1, Math.ceil(line / R));
    const pos = (row: number, j: number): [number, number, number, string] => {
        const seg = Math.floor(j / L), ln = start[row] + seg, q = j % L, odd = seg % 2 === 1;
        const x = MACHINE_X0 + (ln % R), y = Math.floor(ln / R), z = odd ? L - 1 - q : q;
        const last = j === lens[row] - 1, lineEnd = q === L - 1;
        const facing = !last && lineEnd ? "east" : odd ? "north" : "south";
        return [x, y, z, facing];
    };
    const spot = (row: number): [number, number, number] => { const ln = start[row]; return [MACHINE_X0 + (ln % R), Math.floor(ln / R), -1]; };
    return { pos, spot, H };
}

/** Sounds per playback row: a powered row runs all its commands every tick, and each row
 * adds 4 commands (game time x2, switching on the next row, switching itself off). */
export const ROW_SOUNDS = 40;

/** Line length L and grid width R of the most cube-like machine (rows longer than L snake). */
export function chooseGrid(tl: TimelineEvent[], clip: string, source: string, mode: string, cooldown: number, hearRange: number) {
    let best: { key: number[]; L: number; R: number; m: ReturnType<typeof machineRows> } | null = null;
    const m = machineRows(tl, clip, source, mode, cooldown, hearRange, ROW_SOUNDS);
    const lens = m.rows.map((r) => r.cmds.length);
    for (let L = 6; L <= 48; L++) {
        const lines = lens.reduce((s, n) => s + Math.ceil(n / L), 0);
        const maxK = Math.max(...lens.map((n) => Math.ceil(n / L)));
        for (let R = Math.max(maxK, Math.floor(Math.sqrt(lines)) - 2, 1); R <= Math.max(maxK, Math.ceil(Math.sqrt(lines)) + 3); R++) {
            const { H } = placeRows(lens, L, R);
            const key = [Math.max(R, H, L + 1), R * H * L];
            if (!best || key[0] < best.key[0] || (key[0] === best.key[0] && key[1] < best.key[1])) best = { key, L, R, m };
        }
    }
    return best!;
}

export function shellColor(clip: string, mode: string): string {
    let h = 2166136261;                                    // FNV-1a, stable per clip and mode
    for (const ch of `${clip}|${mode}`) { h ^= ch.charCodeAt(0); h = Math.imul(h, 16777619) >>> 0; }
    return COLORS[h % COLORS.length];
}

function block(kind: string, facing: string): string {
    const base = ({ repeating: "repeating_command_block", chain: "chain_command_block", impulse: "command_block" } as Record<string, string>)[kind];
    return facing === "north" ? base : `${base}[facing=${facing}]`;
}

export function wrap(cmds: string[]): string {
    const carts = cmds.map((c) => `{id:"command_block_minecart",Command:${snbt.quote(c)}}`).join(",");
    return `summon falling_block ~ ~1 ~ {BlockState:{id:"minecraft:redstone_block"},Time:1,Passengers:[{id:"falling_block",BlockState:{id:"minecraft:activator_rail"},Time:1,Passengers:[${carts}]}]}`;
}

export function cleanup(selfRemove: boolean): string[] {
    const lo = selfRemove ? -3 : -2;
    return [`setblock ~ ~1 ~ command_block{auto:1b,Command:${snbt.quote(`fill ~ ~${lo} ~ ~ ~ ~ air`)}}`, "kill @e[type=command_block_minecart,distance=..1]"];
}

const tellraw = (text: string, color: string) => `tellraw @a[distance=..32] {text:${snbt.quote(text)},color:${snbt.quote(color)}}`;

function header(clip: string, k: number, n: number): string[] {
    const a = anchorTag(clip);
    if (k === 1) return [`kill @e[type=marker,tag=${a}]`, `scoreboard objectives add ${PARTS_OBJ} dummy`,
        `execute positioned ~ ~-1.5 ~ align xyz run summon marker ~0.5 ~0.5 ~0.5 {Tags:[${snbt.quote(a)}]}`];
    return [`execute unless entity ${anchorSel(clip)} run ` + tellraw(t("[{clip}] 장치 파트 {k}/{n}: 기준점이 없습니다. 파트 1을 먼저 설치한 뒤 이 파트를 다시 설치하세요.", { clip, k, n }), "red")];
}

function footer(clip: string, k: number, n: number): string[] {
    const a = anchorTag(clip), t = `srp${k}_${clip}`;
    return [`execute as @n[type=marker,tag=${a},tag=!${t}] run scoreboard players add @s ${PARTS_OBJ} 1`,
        `tag ${anchorSel(clip)} add ${t}`,
        `execute as ${anchorSel(clip)} if score @s ${PARTS_OBJ} matches ${n}.. run kill @s`];
}

// ---------------------------------------------------------------------------
// drop installer: part 1 also builds a temporary repeating chain west of O that
// installs parts 2..N when their command block items are thrown next to it
// ---------------------------------------------------------------------------

export type InstallMode = "direct" | "drop";
const INST_OBJ = "sr_inst";
const INST_X = -4;                   // chain at (INST_X, 0, 0..); slots at (-2, 0, 0, 2, 4, ...)
const SLOTS = 6, SLOT_STEP = 2;      // 2 apart: rails of neighbouring parts do not connect, carts do not touch
export const installerTag = (clip: string, mode: string) => `sri_${clip}_${mode}`;
export const cursorTag = (clip: string, mode: string) => `sric_${clip}_${mode}`;
/** custom_data of a machine part item: parts 2..N carry drop:1b (part 1 would move the anchor) */
export const partData = (clip: string, mode: string, k: number) =>
    `{sr_oc:{clip:${snbt.quote(clip)},mode:${snbt.quote(mode)},part:${k}${k > 1 ? ",drop:1b" : ""}}}`;
const installerDepth = (m: number) => Math.max(m, SLOT_STEP * (SLOTS - 1) + 1);

/**
 * Commands of the installer chain (index = position along +z; the first block repeats).
 * I = marker one block above slot 0 (items thrown near it are picked up); C = cursor
 * marker on the slot where the next part runs.  Every tick one thrown part starts at
 * C and C moves on by SLOT_STEP, so parts run side by side in their own columns
 * (a part only touches its column, ~6 ticks); once no part is running in any slot
 * (no command block minecart / falling block left), C goes back to slot 0.  A part
 * placed this tick starts in the next tick's scheduled-block-tick phase, before the
 * chain runs, so the reset never catches a part that has not started yet.
 */
export function installerChain(clip: string, mode: string): string[] {
    const I = `@n[type=marker,tag=${installerTag(clip, mode)}]`, C = `@n[type=marker,tag=${cursorTag(clip, mode)}]`;
    const anchor = anchorSel(clip), pick = "@e[type=item,tag=sri_pick]", dz = SLOT_STEP * (SLOTS - 1);
    const item = `@e[type=item,distance=..3,nbt={Item:{components:{"minecraft:custom_data":{sr_oc:{clip:${snbt.quote(clip)},mode:${snbt.quote(mode)},drop:1b}}}}},sort=nearest,limit=1]`;
    // positioned at the corner of slot 0: the slot area is one column of SLOTS slots, 4 high
    const idle = `at ${I} positioned ~-0.5 ~-1.5 ~-0.5 unless entity @e[type=command_block_minecart,dx=0,dy=3,dz=${dz}] unless entity @e[type=falling_block,dx=0,dy=3,dz=${dz}]`;
    const cmds = [
        `execute if entity ${anchor} ${idle} run scoreboard players set ${C} ${INST_OBJ} 0`,
        `execute if entity ${anchor} ${idle} run tp ${C} ~0.5 ~0.5 ~0.5`,
        // the anchor disappears when the last part has counted itself: report, then remove the installer
        `execute unless entity ${anchor} at ${I} run ` + tellraw(t("[{clip}] 장치 설치 완료 · 인스톨러를 제거합니다", { clip }), "green"),
        `execute unless entity ${anchor} run kill @e[type=marker,tag=${installerTag(clip, mode)}]`,
        `execute unless entity ${anchor} run kill @e[type=marker,tag=${cursorTag(clip, mode)}]`,
        "", // self-removing fill, filled in below (relative to its own block)
        `tag ${pick} remove sri_pick`,
        // one thrown part per tick, while a free slot is left
        `execute if entity ${anchor} if score ${C} ${INST_OBJ} matches ..${SLOTS - 1} at ${I} run tag ${item} add sri_pick`,
        `execute if entity ${pick} at ${C} run setblock ~ ~ ~ command_block{auto:0b}`,
        `execute if entity ${pick} at ${C} run data modify block ~ ~ ~ Command set from entity @n[type=item,tag=sri_pick] Item.components."minecraft:block_entity_data".Command`,
        `execute if entity ${pick} at ${C} run data merge block ~ ~ ~ {auto:1b}`,
        `execute if entity ${pick} as ${C} at @s run tp @s ~ ~ ~${SLOT_STEP}`,
        `execute if entity ${pick} run scoreboard players add ${C} ${INST_OBJ} 1`,
        `kill ${pick}`,
        // a part removes its block when it cleans up: put slot 0 back as the visible drop target
        `execute if entity ${anchor} if score ${C} ${INST_OBJ} matches 0 ${idle} if block ~0.5 ~0.5 ~0.5 air run setblock ~0.5 ~0.5 ~0.5 command_block`,
    ];
    const j = 5, z1 = installerDepth(cmds.length) - 1;
    cmds[j] = `execute unless entity ${anchor} run fill ~ ~ ~${-j} ~${-2 - INST_X} ~3 ~${z1 - j} air`;
    return cmds;
}

/** Build commands (relative to O) for the installer. */
function installerBuild(clip: string, mode: string): string[] {
    const chain = installerChain(clip, mode), m = chain.length, tag = installerTag(clip, mode), ctag = cursorTag(clip, mode);
    return [
        `scoreboard objectives add ${INST_OBJ} dummy`,
        `kill @e[type=marker,tag=${tag}]`,
        `kill @e[type=marker,tag=${ctag}]`,
        `fill ${rel(INST_X)} ~ ~ ~-2 ~3 ${rel(installerDepth(m) - 1)} air`,
        `summon marker ~-2 ~1 ~ {Tags:[${snbt.quote(tag)}]}`,
        `summon marker ~-2 ~ ~ {Tags:[${snbt.quote(ctag)}]}`,
        `scoreboard players set @e[type=marker,tag=${ctag}] ${INST_OBJ} 0`,
        `setblock ~-2 ~ ~ command_block`,
        `fill ${rel(INST_X)} ~ ~1 ${rel(INST_X)} ~ ${rel(m - 1)} ${block("chain", "south")}{auto:1b}`,
        `setblock ${rel(INST_X)} ~ ~ ${block("repeating", "south")}{auto:1b}`,
        ...chain.map((c, i) => `data merge block ${rel(INST_X)} ~ ${rel(i)} {Command:${snbt.quote(c)}}`),
    ];
}

export function build(tl: TimelineEvent[], clip: string, source: string, mode = "global", cooldown = 10, hearRange = HEAR_RANGE, maxChars = MAX_CHARS, color?: string,
                                            install: InstallMode = "direct"): { parts: OCPart[]; info: OCInfo } {
    const { L, R, m } = chooseGrid(tl, clip, source, mode, cooldown, hearRange);
    const lens = m.rows.map((r) => r.cmds.length);
    const { pos, spot, H } = placeRows(lens, L, R);
    const resolve = (row: number, j: number, c: RowCmd) => {
        if (typeof c === "string") return c;
        const [x, y, z] = pos(row, j), [tx, ty, tz] = spot(c.on ?? row);
        return `${c.pre}setblock ${rel(tx - x)} ${rel(ty - y)} ${rel(tz - z)} ${c.on !== undefined ? "redstone_block" : "air"}`;
    };
    const chains = m.rows.map((r, i) => r.cmds.map((c, j) => resolve(i, j, c)));
    const nBlocks = lens.reduce((a, b) => a + b, 0);
    color ??= shellColor(clip, mode);
    const first = ["gamerule command_block_output false", ...m.setup];
    const installer = install === "drop" ? installerBuild(clip, mode) : [];
    // buttons at (0, 0, dz): each puts a redstone block on its control row's spot
    for (const [dz, row] of m.controls) {
        const [tx, ty, tz] = spot(row);
        const cmd = `setblock ${rel(tx)} ${rel(ty)} ${rel(tz - dz)} redstone_block`;
        first.push(`setblock ~ ~ ${rel(dz)} ${block("impulse", "south")}{auto:0b,Command:${snbt.quote(cmd)}}`, `setblock ~ ~1 ${rel(dz)} stone_button[face=floor]`);
    }
    // rows in x MACHINE_X0..x1-1, y 0..H-1, z 0..L-1; redstone spots at z = -1; shell around
    const x0 = MACHINE_X0 - 1, x1 = MACHINE_X0 + R;
    const glass = `${color}_stained_glass`, terra = `${color}_terracotta`;
    const box = (a: number, b: number, c: number, d: number, e: number, f: number, blk: string) => `fill ${rel(a)} ${rel(b)} ${rel(c)} ${rel(d)} ${rel(e)} ${rel(f)} ${blk}`;
    for (let ly = 0; ly < H; ly++) first.push(box(MACHINE_X0, ly, -1, x1 - 1, ly, L - 1, "air"));
    first.push(box(x0, -1, -2, x0, H, L, glass), box(x1, -1, -2, x1, H, L, glass), box(x0, -1, -2, x1, H, -2, glass),
        box(x0, -1, L, x1, H, L, glass), box(x0, -1, -2, x1, -1, L, terra), box(x0, H, -2, x1, H, L, terra));

    // build groups: runs of at most `seg` blocks of one row on one line
    const segmentGroups = (seg: number) => m.rows.flatMap((row, i) => {
        const out: string[][] = [];
        let run: number[] = [];
        const flush = () => {
            if (!run.length) return;
            const p = run.map((j) => pos(i, j)), [x, y] = p[0], zs = p.map((q) => q[2]);
            const counts = new Map<string, number>();
            p.forEach((q) => counts.set(q[3], (counts.get(q[3]) ?? 0) + 1));
            const main = [...counts.entries()].sort((a, b) => b[1] - a[1])[0][0];
            const g = [`fill ${rel(x)} ${rel(y)} ${rel(Math.min(...zs))} ${rel(x)} ${rel(y)} ${rel(Math.max(...zs))} ${block("chain", main)}{auto:1b}`];
            run.forEach((j, k) => {
                const [dx, dy, dz, f] = p[k];
                if (j === 0) g.push(`setblock ${rel(dx)} ${rel(dy)} ${rel(dz)} ${block("repeating", f)}{auto:${row.auto ? 1 : 0}b}`);
                else if (f !== main) g.push(`setblock ${rel(dx)} ${rel(dy)} ${rel(dz)} ${block("chain", f)}{auto:1b}`);
            });
            run.forEach((j, k) => { const [dx, dy, dz] = p[k]; g.push(`data merge block ${rel(dx)} ${rel(dy)} ${rel(dz)} {Command:${snbt.quote(chains[i][j])}}`); });
            out.push(g);
            run = [];
        };
        for (let j = 0; j < chains[i].length; j++) {
            if (run.length && (run.length >= seg || pos(i, j)[0] !== pos(i, run[0])[0] || pos(i, j)[1] !== pos(i, run[0])[1])) flush();
            run.push(j);
        }
        flush();
        return out;
    });
    const mc = (g: string[]) => g.map((c) => (c.startsWith("gamerule ") || c.startsWith("scoreboard ") ? c : anchored(clip, c)));
    const partCmds = (body: string[], k: number, n: number, selfRemove: boolean) => [...header(clip, k, n), ...body, ...footer(clip, k, n), ...cleanup(selfRemove)];
    // Part lengths by arithmetic instead of building every candidate part string:
    // wrap(cmds).length = BASE + sum of the carts' lengths + (carts - 1) commas.
    const BASE = wrap([]).length;
    const lenOf = (cmds: string[]) => { let len = 0; for (const c of cmds) len += wrap([c]).length - BASE; return { len, cnt: cmds.length }; };
    const gMemo = new WeakMap<string[], { len: number; cnt: number }>(), hfMemo = new Map<string, { len: number; cnt: number }>();
    const groupLen = (g: string[]) => { let v = gMemo.get(g); if (!v) { v = lenOf(mc(g)); gMemo.set(g, v); } return v; };
    const hfLen = (k: number, n: number) => {          // header + footer + cleanup of the item part (the longer variant)
        const key = `${k}|${n}`;
        let v = hfMemo.get(key);
        if (!v) { v = lenOf([...header(clip, k, n), ...footer(clip, k, n), ...cleanup(true)]); hfMemo.set(key, v); }
        return v;
    };
    const partLen = (len: number, cnt: number, k: number, n: number) => { const h = hfLen(k, n); return BASE + len + h.len + cnt + h.cnt - 1; };
    const fits = (g: string[], n: number) => partLen(groupLen(g).len, groupLen(g).cnt, 1, n) <= maxChars;

    let seg = SEGMENT, groups: string[][];
    for (;;) {
        groups = [[...first, ...installer], ...segmentGroups(seg)];
        if (groups.every((g) => fits(g, nBlocks + 1))) break;      // the part count is at most the block count
        if (seg === 1) throw new Error("a single chain block does not fit the command limit");
        seg = Math.max(1, seg >> 1);
    }
    const pack = (nTotal: number) => {
        const parts: string[][][] = [];
        let cur: string[][] = [], len = 0, cnt = 0;
        for (const g of groups) {
            const gl = groupLen(g);
            if (cur.length && partLen(len + gl.len, cnt + gl.cnt, parts.length + 1, nTotal) > maxChars) { parts.push(cur); cur = []; len = 0; cnt = 0; }
            cur.push(g); len += gl.len; cnt += gl.cnt;
        }
        if (cur.length) parts.push(cur);
        return parts;
    };
    let nGuess = 1, packed = pack(1);
    for (let i = 0; i < 8 && packed.length !== nGuess; i++) { nGuess = packed.length; packed = pack(nGuess); }
    const n = packed.length;
    // nothing to drop when part 1 is the whole machine
    if (install === "drop" && n === 1) return build(tl, clip, source, mode, cooldown, hearRange, maxChars, color, "direct");
    const parts: OCPart[] = packed.map((gs, i) => {
        const body = gs.flatMap(mc);
        const cmds = partCmds(body, i + 1, n, false), icmds = partCmds(body, i + 1, n, true);
        return { index: i + 1, command: wrap(cmds), minecartCommands: cmds, blocks: gs.flat().filter((c) => c.startsWith("data merge block")).length, itemCommand: wrap(icmds), itemMinecartCommands: icmds };
    });
    const info: OCInfo = {
        mode, parts: parts.length, chars: parts.map((p) => p.command.length), itemChars: parts.map((p) => p.itemCommand.length),
        chainBlocks: nBlocks, controlBlocks: m.controls.length, commandBlocksTotal: nBlocks + m.controls.length,
        chainDims: { x: R, y: H, z: L }, shellColor: color,
        footprint: { x: MACHINE_X0 + R + 1, y: H + 2, z: Math.max(L + 3, Math.max(...m.controls.map(([dz]) => dz)) + 2) },
        // build_machine builds everything at once: no installer
        chainCommands: chains.flat(), buildCommands: [first, ...groups.slice(1)].flat(), install, rows: m.rows.map((r, i) => ({ name: r.name, auto: r.auto, commands: chains[i] })),
    };
    if (install === "drop") info.footprint.z = Math.max(info.footprint.z, installerDepth(installerChain(clip, mode).length));
    return { parts, info };
}

const text = (s: string, color?: string) => `{text:${snbt.quote(s)},italic:false${color ? `,color:${snbt.quote(color)}` : ""}}`;

export function itemLore(info: OCInfo, k: number): string[] {
    const fp = info.footprint, drop = info.install === "drop";
    const lore = k === 1
        ? [t("가장 먼저 설치: 이 자리가 장치의 기준점"), t("동쪽 {x} x 남쪽 {z} x 높이 {y}칸을 덮어씁니다", { x: fp.x, z: fp.z, y: fp.y }), t("(바닥은 이 블록 1칸 아래, 북쪽으로 2칸 더)"),
                ...(drop ? [t("서쪽 {n}칸에 인스톨러를 만듭니다", { n: -INST_X })] : [])]
        : drop
            ? [t("파트 1이 만든 인스톨러의 커맨드 블록 쪽으로 던지면(Q) 설치"), t("여러 개를 한꺼번에 던져도 됩니다"), t("직접 설치해도 됩니다 (장치 영역 밖, 순서 무관)")]
            : [t("파트 1 설치 후, 장치 영역 밖에 설치"), t("순서 무관 · 파트 1과 같은 로드된 영역")];
    return [...lore, t("위 3칸은 비워 두세요 · 1회 실행 후 사라짐"), t("크리에이티브 + OP 필요")];
}

export function giveLines(parts: OCPart[], clip: string, mode: string, info: OCInfo): string[] {
    const n = parts.length;
    return parts.map((p) => {
        const bed = `{id:"minecraft:command_block",Command:${snbt.quote(p.itemCommand)},auto:1b}`;
        const lore = "[" + itemLore(info, p.index).map((s) => text(s, "gray")).join(",") + "]";
        const name = mode === "global" ? t("{clip} 오디오 장치 {k}/{n}", { clip, k: p.index, n }) : t("{clip} 오디오 장치 {k}/{n} (아이템 모드)", { clip, k: p.index, n });
        const data = info.install === "drop" ? `,minecraft:custom_data=${partData(clip, mode, p.index)}` : "";
        return `give @s minecraft:command_block[minecraft:block_entity_data=${bed},minecraft:item_name=${text(name)},minecraft:lore=${lore}${data}] 1`;
    });
}

export const buildLines = (info: OCInfo) => [...info.buildCommands];

// ---------------------------------------------------------------------------
// verification: parse every nesting level back
// ---------------------------------------------------------------------------

export function mutf8Len(s: string): number {
    let n = 0;
    for (const ch of s) {
        const o = ch.codePointAt(0)!;
        n += o > 0xffff ? 6 : o >= 1 && o <= 0x7f ? 1 : o <= 0x7ff ? 2 : 3;
    }
    return n;
}

const SUMMON_PREFIX = "summon falling_block ~ ~1 ~ ";
export function unpack(command: string): string[] {
    if (!command.startsWith(SUMMON_PREFIX)) throw new Error("not a generated one-command");
    const nbt = snbt.parse(command.slice(SUMMON_PREFIX.length)) as Record<string, snbt.SNBT>;
    const railP = (nbt.Passengers as Record<string, snbt.SNBT>[])[0];
    return (railP.Passengers as Record<string, snbt.SNBT>[]).map((p) => p.Command as string);
}

export function verify(parts: OCPart[]): string[] {
    const errs: string[] = [];
    for (const p of parts)
        for (const [label, cmd, want] of [[`part ${p.index}`, p.command, p.minecartCommands], [`item part ${p.index}`, p.itemCommand, p.itemMinecartCommands]] as const) {
            if (cmd.length > MAX_CHARS) errs.push(`${label}: ${cmd.length} chars > ${MAX_CHARS}`);
            if (mutf8Len(cmd) > NBT_STRING_BYTES) errs.push(`${label}: too many bytes`);
            const got = unpack(cmd);
            if (got.length !== want.length || got.some((c, i) => c !== want[i])) errs.push(`${label}: minecart commands do not round-trip`);
            for (const c of got.slice(0, -2)) if (/^(fill|setblock|data merge block) /.test(c)) errs.push(`${label}: build command not anchored`);
        }
    return errs;
}

export function verifyGive(lines: string[], parts: OCPart[]): string[] {
    const errs: string[] = [];
    if (lines.length !== parts.length) return [`give function has ${lines.length} lines for ${parts.length} parts`];
    const pre = "give @s minecraft:command_block[minecraft:block_entity_data=";
    lines.forEach((line, i) => {
        if (!line.startsWith(pre)) { errs.push(`give line ${i + 1}: bad prefix`); return; }
        const [bed] = snbt.parsePrefix(line, pre.length) as [Record<string, snbt.SNBT>, number];
        if (bed.id !== "minecraft:command_block" || bed.auto !== "1b") errs.push(`give line ${i + 1}: bad block_entity_data`);
        if (bed.Command !== parts[i].itemCommand) errs.push(`give line ${i + 1}: Command does not round-trip`);
    });
    return errs;
}
