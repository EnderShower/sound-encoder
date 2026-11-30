// Pitch grid, tick rates and one-command part splitting.
import { describe, expect, it } from "vitest";
import { featureConfig, tpsError } from "../src/dsp";
import { pitchGrid } from "../src/catalog";
import * as oc from "../src/onecommand";
import { syntheticTimeline } from "./timeline";

describe("catalog", () => {
    it("pitch grid", () => {
        expect(pitchGrid("-12:12:1").map((p) => +p.toFixed(6))).toEqual(Array.from({ length: 25 }, (_, i) => +(2 ** ((i - 12) / 12)).toFixed(6)));
        expect(pitchGrid("-12:12:0.25")).toHaveLength(97);
        expect(pitchGrid("-24:24:12")).toHaveLength(3);                  // clipped to ±12 semitones
        for (const bad of ["-12:12:0", "-12:12:-1", "-12:12:0.00001", "12:-12:1", "a:b:c", "x,y"]) expect(pitchGrid(bad), bad).toEqual([]);
    });
});

describe("tick rate", () => {
    it("accepts tick rates whose tick is a whole number of samples split into sub frames", () => {
        expect(tpsError(20, 3)).toBeNull();
        expect(tpsError(60, 3)).toBeNull();
        expect(featureConfig(3, 64, 60).tick).toBe(735);
        expect(tpsError(40)).not.toBeNull();           // 1102.5 samples
        expect(tpsError(100, 5)).not.toBeNull();       // 441 samples do not split in 5
        expect(() => featureConfig(3, 64, 45)).toThrow();
    });
});

describe("one-command", () => {
    for (const mode of ["global", "item"]) {
        // parts round-trip, fit the limit and carry every block (machine.test.ts covers the tick-level behaviour)
        it(`${mode}: parts round-trip, fit the command limit and build every block`, () => {
            const { parts, info } = oc.build(syntheticTimeline(), "clip_one", "voice", mode, 10, 16, oc.MAX_CHARS, "red");
            expect(oc.verify(parts)).toEqual([]);
            expect(oc.verifyGive(oc.giveLines(parts, "clip_one", mode, info), parts)).toEqual([]);
            for (const p of parts) expect(p.itemCommand.length).toBeLessThanOrEqual(oc.MAX_CHARS);
            expect(parts.reduce((s, p) => s + p.blocks, 0)).toBe(info.chainBlocks);
            expect(info.shellColor).toBe("red");
        });
    }
});

describe("sounds.json ids", () => {
    it("drops events whose id or file would break a command or URL", async () => {
        const { Catalog } = await import("../src/catalog");
        const cat = new Catalog({
            "minecraft:block.note_block.harp": { sounds: ["note/harp"] },
            "minecraft:evil\nsay hi": { sounds: ["note/harp"] },
            "minecraft:block.bad_file": { sounds: [{ name: "note/x\" run say" }] },
            "Block.Upper": { sounds: ["note/harp"] },
            "minecraft:mod.some-sound": { sounds: ["mod/some-file"] },
        });
        expect(Object.keys(cat.raw)).toEqual(["block.note_block.harp", "mod.some-sound"]);
    });
});

describe("plan reuse key", () => {
    it("ignores output-only options", async () => {
        const { defaultOptions, planKey } = await import("../src/pipeline");
        const k = (o: object) => JSON.stringify(planKey({ ...defaultOptions, ...o }));
        expect(k({ format: "onecommand", functionPath: "a:b/", cooldown: 3, reuse: "overlap", machineChunk: 9, oneCommandMode: "item", installMode: "drop", source: "voice" })).toBe(k({}));
        expect(k({ maxVoices: 7 })).not.toBe(k({}));
        expect(k({ tps: 60 })).not.toBe(k({}));
    });
});
