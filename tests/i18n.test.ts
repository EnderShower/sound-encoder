// Every Korean text of the site is translated, with the same {placeholders}.
import { describe, expect, it } from "vitest";
import { EN } from "../src/i18n_en";
import { koreanTexts } from "./i18n_keys";

const vars = (s: string) => [...s.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort();

describe("English translation", () => {
    const texts = koreanTexts();
    it("has an entry for every Korean text", () => {
        expect(texts.filter((x) => EN[x.key] === undefined).map((x) => `${x.where}: ${x.key}`)).toEqual([]);
    });
    it("keeps the placeholders", () => {
        expect(Object.entries(EN).filter(([ko, en]) => JSON.stringify(vars(ko)) !== JSON.stringify(vars(en))).map(([ko]) => ko)).toEqual([]);
    });
    it("has no Korean text built from template pieces (they cannot be looked up)", () => {
        expect(texts.filter((x) => x.template).map((x) => `${x.where}: ${x.key}`)).toEqual([]);
    });
    it("has no entries that are no longer used", () => {
        const used = new Set(texts.map((x) => x.key));
        expect(Object.keys(EN).filter((k) => !used.has(k))).toEqual([]);
    });
    it("leaves no Korean in the English texts", () => {
        expect(Object.entries(EN).filter(([ko, en]) => /[가-힣]/.test(en) && ko !== "한국어").map(([ko]) => ko)).toEqual([]);
    });
});
