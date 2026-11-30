// Data pack public API (function tags) and the give_machine iterator.
import { describe, expect, it } from "vitest";
import { clipEvents, PackFS, TimelineEvent, validatePack, writeClip, writeMachineFunctions } from "../src/datapack";
import { syntheticTimeline } from "./timeline";

const tl: TimelineEvent[] = syntheticTimeline();
const NS = "soundencoder", F = `data/${NS}/function`, T = `data/${NS}/tags/function`;
const events = clipEvents(tl).map((e) => e.replace(/^minecraft:/, ""));
const known = new Set(events), allowed = new Map(events.map((e) => [e, 10]));
const tag = (p: PackFS, t: string) => JSON.parse(p.read(`${T}/${t}.json`)!).values as string[];
const fakeGive = (n: number, label: string) => Array.from({ length: n }, (_, i) => `give @s minecraft:command_block[minecraft:block_entity_data={id:"minecraft:command_block",Command:"say ${label} ${i + 1}",auto:1b}] 1`);
const twoClips = () => {
    const p = new PackFS();
    writeClip(p, NS, { name: "clip_one", source: "voice", cooldown: 10, reuse: "restart" }, tl, "desc", 121);
    writeClip(p, NS, { name: "clip_two", source: "record", cooldown: 7, reuse: "overlap" }, tl, "desc", 121);
    return p;
};

/** Run a function as one player: give lines are collected, scores and return run function followed. */
function run(p: PackFS, fn: string, score: Map<string, number>, out: string[]) {
    for (const line of p.read(`${F}/${fn.split(":")[1]}.mcfunction`)!.split("\n")) {
        let m: RegExpExecArray | null;
        if (line.startsWith("give ")) out.push(/say (.*?)"/.exec(line)![1]);
        else if ((m = /^scoreboard players set @s (\S+) (\d+)$/.exec(line))) score.set(m[1], +m[2]);
        else if ((m = /^execute unless score @s (\S+) matches (\d+)\.\.(\d+) run scoreboard players set @s \S+ 0$/.exec(line))) {
            const v = score.get(m[1]);
            if (v === undefined || v < +m[2] || v > +m[3]) score.set(m[1], 0);
        } else if ((m = /^execute if score @s (\S+) matches (\d+) run return run function (\S+)$/.exec(line))) {
            if (score.get(m[1]) === +m[2]) { run(p, m[3], score, out); return; }
        }
    }
}
const viaTag = (p: PackFS, t: string, score: Map<string, number>) => {
    const out: string[] = [];
    for (const fn of tag(p, t)) run(p, fn, score, out);
    return out;
};

describe("data pack API tags", () => {
    it("expose play / stop / give_item per clip and keep the rest internal", () => {
        const p = twoClips();
        for (const c of ["clip_one", "clip_two"]) {
            expect(tag(p, `clips/${c}/play`)).toEqual([`${NS}:clips/${c}/play`]);
            expect(tag(p, `clips/${c}/stop`)).toEqual([`${NS}:clips/${c}/stop`, `${NS}:clips/${c}/kill_all`]);
            expect(tag(p, `clips/${c}/give_item`)).toEqual([`${NS}:clips/${c}/give_item`]);
        }
        expect(tag(p, "stop_all")).toEqual([`${NS}:stop_all`]);
        // every function tag of the namespace is a clip API, stop_all or internal/*
        const tags = p.list(`${T}/`).map((k) => k.slice(T.length + 1, -5));
        expect(tags.filter((t) => !/^(clips\/[a-z0-9_]+\/[a-z_/]+|stop_all|internal\/[a-z_]+)$/.test(t))).toEqual([]);
        // no entry points outside clips/ and core/ besides stop_all
        expect(p.list(`${F}/`).filter((k) => !k.startsWith(`${F}/clips/`) && !k.startsWith(`${F}/core/`))).toEqual([`${F}/stop_all.mcfunction`]);
        expect(validatePack(p, NS, allowed, known, new Set(["clip_one", "clip_two"]))).toEqual([]);
    });

    it("give_machine: all at once, or an iterator handing out n parts per call", () => {
        const p = twoClips();
        writeMachineFunctions(p, NS, "clip_one", new Map([["global", [fakeGive(5, "g"), ["setblock ~ ~ ~ stone"]]]]), 0);
        expect(viaTag(p, "clips/clip_one/give_machine", new Map())).toEqual(["g 1", "g 2", "g 3", "g 4", "g 5"]);
        expect(tag(p, "clips/clip_one/build_machine")).toEqual([`${NS}:clips/clip_one/machine/global/build`]);

        // both modes, 20 parts in 9s: next -> 1-9, 10-18, 19-20, then from the start again
        writeMachineFunctions(p, NS, "clip_two", new Map([["global", [fakeGive(20, "g"), ["setblock ~ ~ ~ stone"]]], ["item", [fakeGive(20, "i"), ["setblock ~ ~ ~ dirt"]]]]), 9);
        const score = new Map<string, number>();
        const calls = [1, 2, 3, 4].map(() => viaTag(p, "clips/clip_two/give_machine/next", score));
        expect(calls.map((c) => [c[0], c.length])).toEqual([["g 1", 9], ["g 10", 9], ["g 19", 2], ["g 1", 9]]);
        expect(viaTag(p, "clips/clip_two/give_machine/item/next", score)).toEqual(Array.from({ length: 9 }, (_, i) => `i ${i + 1}`));
        viaTag(p, "clips/clip_two/give_machine/reset", score);
        expect(viaTag(p, "clips/clip_two/give_machine/global/next", score)[0]).toBe("g 1");
        expect(p.has(`${T}/clips/clip_two/give_machine.json`)).toBe(false);      // no give-all tag in iterator mode
        expect(tag(p, "clips/clip_two/build_machine/item")).toEqual([`${NS}:clips/clip_two/machine/item/build`]);
        expect(p.read(`${F}/core/load.mcfunction`)).toContain(`scoreboard objectives add ${NS}.gm.clip_two.item dummy`);
        expect(p.read(`${F}/clips/clip_two/machine/global/give_0.mcfunction`)).toContain(`click_event:{action:"run_command",command:'/function #${NS}:clips/clip_two/give_machine/global/next'}`);
        expect(validatePack(p, NS, allowed, known, new Set(["clip_one", "clip_two"]))).toEqual([]);

        // re-writing a clip drops its machine functions, tags and iterator objectives
        writeClip(p, NS, { name: "clip_two", source: "record", cooldown: 7, reuse: "overlap" }, tl, "desc", 121);
        expect(p.list(`${T}/clips/clip_two/`).map((k) => k.split("/").pop()).sort()).toEqual(["give_item.json", "play.json", "stop.json"]);
        expect(p.read(`${F}/core/load.mcfunction`)).not.toContain(".gm.");
        expect(validatePack(p, NS, allowed, known, new Set(["clip_one", "clip_two"]))).toEqual([]);
    });

    it("puts everything under a function path inside another namespace", async () => {
        const { fnBase, functionPathError, chooseSource } = await import("../src/datapack");
        expect(fnBase("soundencoder:")).toMatchObject({ R: "soundencoder:", I: "soundencoder", F: "data/soundencoder/function", manifest: "soundencoder_clips.json" });
        expect(fnBase("soundencoder")).toMatchObject({ R: "soundencoder:" });
        expect(fnBase("my_datapack:soundencoder")).toMatchObject({ R: "my_datapack:soundencoder/" });
        expect(fnBase("my_datapack:a/b/")).toMatchObject({ R: "my_datapack:a/b/", I: "my_datapack.a.b", F: "data/my_datapack/function/a/b", TD: "data/my_datapack/tags/function/a/b" });
        for (const bad of ["My:x/", "a:b//", "a:/b", ":x", "a b:"]) expect(functionPathError(bad), bad).not.toBeNull();

        const B = "my_datapack:soundencoder/", p = new PackFS();
        p.write("data/my_datapack/function/other.mcfunction", "say hi\n");           // the host pack's own function
        writeClip(p, B, { name: "clip_one", source: "voice", cooldown: 10, reuse: "restart" }, tl, "desc", 121);
        writeMachineFunctions(p, B, "clip_one", new Map([["global", [fakeGive(5, "g"), ["setblock ~ ~ ~ stone"]]]]), 2);
        const keys = [...p.files.keys()];
        expect(keys.filter((k) => k.startsWith("data/my_datapack/") && !k.startsWith("data/my_datapack/function/soundencoder/")
            && !k.startsWith("data/my_datapack/tags/function/soundencoder/"))).toEqual(["data/my_datapack/function/other.mcfunction"]);
        expect(JSON.parse(p.read("data/minecraft/tags/function/load.json")!).values).toEqual(["my_datapack:soundencoder/core/load"]);
        expect(JSON.parse(p.read("data/my_datapack/tags/function/soundencoder/clips/clip_one/play.json")!).values).toEqual(["my_datapack:soundencoder/clips/clip_one/play"]);
        expect(p.read("data/my_datapack/function/soundencoder/core/load.mcfunction")).toContain("scoreboard objectives add my_datapack.soundencoder.use ");
        expect(p.read("data/my_datapack/function/soundencoder/clips/clip_one/machine/global/give_0.mcfunction")).toContain("/function #my_datapack:soundencoder/clips/clip_one/give_machine/next");
        expect(p.has("my_datapack.soundencoder_clips.json")).toBe(true);
        expect(validatePack(p, B, allowed, known, new Set(["clip_one"]))).toEqual([]);
        // a second base in the same pack takes another sound category (categories are shared by the world)
        expect(chooseSource(p, "clip_one", {}, () => {}, "soundencoder:")).not.toBe("voice");
    });

    it("merges into a pack without touching its binary files, predicates or other packs' tags", async () => {
        const { zipSync, unzipSync, strToU8 } = await import("fflate");
        const png = Uint8Array.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0xff, 0xfe, 0x80]);
        const nbt = Uint8Array.from([0x0a, 0x00, 0x00, 0xc3, 0x28, 0xa0, 0xa1]);
        const B = "my_datapack:soundencoder/";
        const host = zipSync({
            "pack.mcmeta": strToU8('{"pack":{"pack_format":61,"description":"host"}}'),
            "pack.png": png,
            "data/my_datapack/structure/house.nbt": nbt,
            "data/my_datapack/predicate/sneaking.json": strToU8('{"condition":"minecraft:entity_properties"}'),
            "data/my_datapack/function/hello.mcfunction": strToU8("say hi\n"),
            // object entries and references into other packs are valid function tag values
            "data/minecraft/tags/function/tick.json": strToU8('{"values":[{"id":"my_datapack:hello","required":false},"other_pack:loop"]}'),
        });
        const p = PackFS.fromZip(host);
        writeClip(p, B, { name: "clip_one", source: "voice", cooldown: 10, reuse: "restart" }, tl, "desc", 121);
        expect(validatePack(p, B, allowed, known, new Set(["clip_one"]))).toEqual([]);
        const out = unzipSync(p.toZip());
        expect(out["pack.png"]).toEqual(png);
        expect(out["data/my_datapack/structure/house.nbt"]).toEqual(nbt);
        expect(out["data/my_datapack/predicate/sneaking.json"]).toBeDefined();
        expect(p.clone().toZip()).toEqual(p.toZip());
    });

    it("reports a broken function tag file of a merged pack as a validation error", () => {
        const p = new PackFS();
        p.write("data/other/tags/function/broken.json", "{ not json");
        p.write("data/other/tags/function/odd.json", '{"values": "x"}');
        writeClip(p, NS, { name: "clip_one", source: "voice", cooldown: 10, reuse: "restart" }, tl, "desc", 121);
        const errs = validatePack(p, NS, allowed, known, new Set(["clip_one"]));
        expect(errs).toHaveLength(2);
        expect(errs.every((e) => e.startsWith("broken function tag file data/other/tags/function/"))).toBe(true);
    });

    it("notes the tick rate a clip was made for", () => {
        const p = new PackFS();
        writeClip(p, NS, { name: "fast", source: "voice", cooldown: 10, reuse: "restart", tps: 60 }, tl, "desc", 121);
        expect(p.read(`${F}/clips/fast/play.mcfunction`)).toContain("# made for 60 TPS: the world needs /tick rate 60");
        expect(JSON.parse(p.read("soundencoder_clips.json")!).fast.tps).toBe(60);
        expect(validatePack(p, NS, allowed, known, new Set(["fast"]))).toEqual([]);
        const q = new PackFS();
        writeClip(q, NS, { name: "normal", source: "voice", cooldown: 10, reuse: "restart" }, tl, "desc", 121);
        expect(q.read(`${F}/clips/normal/play.mcfunction`)).not.toContain("TPS");
    });
});

describe("one-command drop installer", async () => {
    const oc = await import("../src/onecommand");
    const snbt = await import("../src/snbt");
    it("part 1 builds an installer that runs thrown parts 2..N side by side and removes itself", () => {
        const { parts, info } = oc.build(tl, "clip_one", "voice", "global", 10, 16, 16000, "red", "drop");
        expect(info.install).toBe("drop");
        expect(parts.length).toBeGreaterThan(2);
        expect(oc.verify(parts)).toEqual([]);
        const tag = oc.installerTag("clip_one", "global"), chain = oc.installerChain("clip_one", "global");
        // part 1 (and only part 1) builds the installer, anchored at O like every build command
        const p1 = parts[0].itemMinecartCommands.join("\n");
        expect(p1).toContain(`run summon marker ~-2 ~1 ~ {Tags:[${snbt.quote(tag)}]}`);
        expect(p1).toContain("run setblock ~-4 ~ ~ repeating_command_block[facing=south]{auto:1b}");
        for (const c of chain) expect(p1).toContain(snbt.quote(c));
        for (const p of parts.slice(1)) expect(p.itemMinecartCommands.join("\n")).not.toContain(tag);
        expect(p1).toContain(`run summon marker ~-2 ~ ~ {Tags:[${snbt.quote(oc.cursorTag("clip_one", "global"))}]}`);
        // the self-removing fill covers the chain (x -4) and the slot column (x -2, y 0..3, z 0..10)
        const j = chain.findIndex((c) => / fill /.test(c)), z1 = Math.max(chain.length, 11) - 1;
        expect(chain[j]).toBe(`execute unless entity @n[type=marker,tag=sra_clip_one] run fill ~ ~ ~-${j} ~2 ~3 ~${z1 - j} air`);
        // one pick per tick while a slot is free, only part items with drop:1b (part 1 would move the anchor)
        const C = `@n[type=marker,tag=${oc.cursorTag("clip_one", "global")}]`;
        const pickLine = chain.find((c) => c.includes("add sri_pick"))!;
        expect(pickLine).toContain(`if score ${C} sr_inst matches ..5`);
        expect(pickLine).toContain("sort=nearest,limit=1");
        expect(pickLine).toContain(`sr_oc:{clip:${snbt.quote("clip_one")},mode:${snbt.quote("global")},drop:1b}`);
        // the part runs at the cursor, which then moves 2 blocks on (own column: rails do not connect)
        const at = chain.indexOf(pickLine);
        expect(chain.slice(at + 1, at + 4).every((c) => c.includes(`at ${C} run `))).toBe(true);
        expect(chain).toContain(`execute if entity @e[type=item,tag=sri_pick] as ${C} at @s run tp @s ~ ~ ~2`);
        // back to slot 0 only when no part is running anywhere in the slot column
        const reset = chain.find((c) => c.endsWith(`run tp ${C} ~0.5 ~0.5 ~0.5`))!;
        expect(reset).toContain("unless entity @e[type=command_block_minecart,dx=0,dy=3,dz=10] unless entity @e[type=falling_block,dx=0,dy=3,dz=10]");
        expect(chain.indexOf(reset)).toBeLessThan(at);
        // commands that read or move one entity need a single-entity selector (@n / @s / @p / limit=1)
        for (const c of [...chain, ...parts[0].itemMinecartCommands])
            for (const m of c.matchAll(/(?:from entity|data (?:get|modify|merge) entity|\btp) (@[aenprs](?:\[[^\]]*\])?)/g))
                expect(/^@[nsp]/.test(m[1]) || m[1].includes("limit=1"), `${m[1]} in: ${c.slice(0, 120)}`).toBe(true);
        // give items: custom_data marks the part; only parts 2..N are droppable
        const give = oc.giveLines(parts, "clip_one", "global", info);
        expect(oc.verifyGive(give, parts)).toEqual([]);
        expect(give[0]).toContain(`minecraft:custom_data=${oc.partData("clip_one", "global", 1)}`);
        expect(oc.partData("clip_one", "global", 1)).not.toContain("drop");
        give.slice(1).forEach((g, i) => expect(g).toContain(`minecraft:custom_data={sr_oc:{clip:${snbt.quote("clip_one")},mode:${snbt.quote("global")},part:${i + 2},drop:1b}}`));
        // the data pack validator accepts the give lines
        const p = twoClips();
        writeMachineFunctions(p, NS, "clip_one", new Map([["global", [give, oc.buildLines(info)]]]), 9);
        expect(validatePack(p, NS, allowed, known, new Set(["clip_one", "clip_two"]))).toEqual([]);
    });

    it("falls back to direct install when the machine is a single part", () => {
        const { parts, info } = oc.build(tl.filter((e) => e.tick < 5), "tiny", "voice", "global", 10, 16, oc.MAX_CHARS, "red", "drop");
        expect(parts.length).toBe(1);
        expect(info.install).toBe("direct");
        expect(parts[0].itemCommand).not.toContain("sri_");
    });
});
