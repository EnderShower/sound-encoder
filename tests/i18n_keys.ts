// Every Korean UI text of the site: string literals with Hangul in src/*.ts (outside
// comments; the English dictionary itself excluded) and the [data-i18n] elements and
// data-tip attributes of index.html.  Used by tests/i18n.test.ts.
import fs from "node:fs";
import path from "node:path";

const ROOT = path.join(__dirname, "..");
const HANGUL = /[가-힣]/;

export type Lit = { value: string; line: number; template: boolean };

/** String and template literals of TypeScript source (comments and regex literals skipped). */
export function literals(src: string): Lit[] {
    const out: Lit[] = [];
    let i = 0, prev = "";                       // prev: last significant character or word, to tell "/" (regex) from division
    const line = (p: number) => src.slice(0, p).split("\n").length;
    const escape = (): string => {
        const c = src[++i];
        i++;
        if (c === "n") return "\n";
        if (c === "t") return "\t";
        if (c === "r") return "\r";
        if (c === "x") { const h = src.slice(i, i + 2); i += 2; return String.fromCharCode(parseInt(h, 16)); }
        if (c === "u") {
            if (src[i] === "{") { const e = src.indexOf("}", i); const h = src.slice(i + 1, e); i = e + 1; return String.fromCodePoint(parseInt(h, 16)); }
            const h = src.slice(i, i + 4); i += 4; return String.fromCharCode(parseInt(h, 16));
        }
        if (c === "\n") return "";
        return c;
    };
    const quoted = (q: string) => {
        const start = i++;
        let v = "";
        while (src[i] !== q) v += src[i] === "\\" ? escape() : src[i++];
        i++;
        out.push({ value: v, line: line(start), template: false });
    };
    const template = () => {
        let start = i++, v = "", parts = 0;
        for (;;) {
            if (src[i] === "`") { i++; out.push({ value: v, line: line(start), template: parts > 0 }); return; }
            if (src[i] === "\\") { v += escape(); continue; }
            if (src[i] === "$" && src[i + 1] === "{") {
                out.push({ value: v, line: line(start), template: true });
                i += 2; code("}"); i++;           // past the closing brace
                v = ""; parts++; start = i;
                continue;
            }
            v += src[i++];
        }
    };
    const code = (end?: string) => {
        let depth = 0;
        while (i < src.length) {
            const c = src[i];
            if (end && c === end && depth === 0) return;
            if (c === "{") depth++;
            if (c === "}") depth--;
            if (c === "/" && src[i + 1] === "/") { i = src.indexOf("\n", i); if (i < 0) i = src.length; continue; }
            if (c === "/" && src[i + 1] === "*") { i = src.indexOf("*/", i) + 2; continue; }
            if (c === '"' || c === "'") { quoted(c); prev = "a"; continue; }
            if (c === "`") { template(); prev = "a"; continue; }
            if (c === "/" && (prev === "" || "(,=:[!&|?{};+-*%<>~^".includes(prev) || prev === "return" || prev === "typeof")) {
                i++;                                // regex literal
                let cls = false;
                while (i < src.length && (src[i] !== "/" || cls)) { if (src[i] === "\\") i++; else if (src[i] === "[") cls = true; else if (src[i] === "]") cls = false; i++; }
                i++;
                while (/[a-z]/i.test(src[i] ?? "")) i++;
                prev = "a";
                continue;
            }
            if (/\s/.test(c)) { i++; continue; }
            const w = /^[A-Za-z_$][\w$]*/.exec(src.slice(i, i + 40));
            if (w) { prev = w[0]; i += w[0].length; continue; }
            prev = c; i++;
        }
    };
    code();
    return out;
}

export function koreanTexts(): { key: string; where: string; template: boolean }[] {
    const out: { key: string; where: string; template: boolean }[] = [];
    const src = path.join(ROOT, "src");
    for (const f of fs.readdirSync(src).filter((x) => x.endsWith(".ts") && x !== "i18n_en.ts")) {
        for (const l of literals(fs.readFileSync(path.join(src, f), "utf8")))
            if (HANGUL.test(l.value)) out.push({ key: l.value, where: `${f}:${l.line}`, template: l.template });
    }
    const html = fs.readFileSync(path.join(ROOT, "index.html"), "utf8");
    for (const m of html.matchAll(/<(\w+)[^>]*\bdata-i18n\b[^>]*>([\s\S]*?)<\/\1>/g)) out.push({ key: m[2].trim(), where: "index.html", template: false });
    for (const m of html.matchAll(/data-tip="([^"]*)"/g)) out.push({ key: m[1], where: "index.html (data-tip)", template: false });
    return out;
}
