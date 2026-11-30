// ZipSource on a real mcmeta "<version>-assets" archive (skipped when absent).
import { describe, expect, it } from "vitest";
import fs from "node:fs";
import { oggInfo, ZipSource } from "../src/assets";

const ZIP = process.env.MCMETA_ZIP ?? "";

describe("ZipSource", () => {
    it.skipIf(!fs.existsSync(ZIP))("reads sounds.json and oggs lazily from the archive", async () => {
        const blob = await fs.openAsBlob(ZIP);
        const file = Object.assign(blob, { name: "mcmeta-26.3-assets.zip", lastModified: 0 }) as unknown as File;
        const z = await ZipSource.open(file);
        expect(z.version).toBe("26.3");
        const sounds = await z.sounds();
        expect(Object.keys(sounds).length).toBe(1991);
        expect(z.has("block/poplar_leaves/ambient1")).toBe(true);
        const ogg = await z.ogg("block/poplar_leaves/ambient1");
        expect(new TextDecoder().decode(new Uint8Array(ogg, 0, 4))).toBe("OggS");
        expect(oggInfo(ogg)).toEqual({ channels: 1, rate: 48000 });
    }, 60000);
});
