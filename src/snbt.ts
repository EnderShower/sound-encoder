// Minimal SNBT helpers (Java Edition 1.21.5+ string syntax).
// quote(s): a quoted SNBT string literal (picks the quote that needs fewer escapes).
// parse(text): compound -> object, list -> array, quoted string -> string, anything
// unquoted -> string token.  Only what is needed to read back our own commands.

const CTRL: Record<string, string> = { "\n": "n", "\t": "t", "\r": "r", "\b": "b", "\f": "f" };
const UNCTRL: Record<string, string> = { n: "\n", t: "\t", r: "\r", b: "\b", f: "\f", s: " " };

function count(s: string, ch: string): number {
    let n = 0;
    for (const c of s) if (c === ch) n++;
    return n;
}

export function quote(s: string): string {
    const q = count(s, "'") <= count(s, '"') ? "'" : '"';
    let out = q;
    for (const ch of s) {
        const o = ch.codePointAt(0)!;
        if (ch === "\\") out += "\\\\";
        else if (ch === q) out += "\\" + q;
        else if (ch in CTRL) out += "\\" + CTRL[ch];
        else if (o < 0x20 || o === 0x7f) out += "\\x" + o.toString(16).padStart(2, "0");
        else out += ch;
    }
    return out + q;
}

export class SNBTError extends Error {}

export type SNBT = string | SNBT[] | { [k: string]: SNBT };

function parseString(t: string, i: number): [string, number] {
    const q = t[i];
    if (q !== "'" && q !== '"') throw new SNBTError(`expected quote at ${i}`);
    i++;
    let out = "";
    for (;;) {
        if (i >= t.length) throw new SNBTError("unterminated string");
        const ch = t[i];
        if (ch === q) return [out, i + 1];
        if (ch === "\\") {
            i++;
            const e = t[i];
            if (e === "\\" || e === "'" || e === '"') out += e;
            else if (e in UNCTRL) out += UNCTRL[e];
            else if (e === "x") { out += String.fromCodePoint(parseInt(t.slice(i + 1, i + 3), 16)); i += 2; }
            else if (e === "u") { out += String.fromCodePoint(parseInt(t.slice(i + 1, i + 5), 16)); i += 4; }
            else if (e === "U") { out += String.fromCodePoint(parseInt(t.slice(i + 1, i + 9), 16)); i += 8; }
            else throw new SNBTError(`invalid escape \\${e} at ${i}`);
            i++;
            continue;
        }
        out += ch;
        i++;
    }
}

const UNQ = /[A-Za-z0-9_\-.+]/;

function ws(t: string, i: number): number {
    while (i < t.length && " \t\r\n".includes(t[i])) i++;
    return i;
}

function parseValue(t: string, i: number): [SNBT, number] {
    i = ws(t, i);
    const c = t[i];
    if (c === "{") {
        const d: { [k: string]: SNBT } = {};
        i = ws(t, i + 1);
        if (t[i] === "}") return [d, i + 1];
        for (;;) {
            i = ws(t, i);
            let k: string;
            if (t[i] === "'" || t[i] === '"') [k, i] = parseString(t, i);
            else {
                const j = i;
                while (i < t.length && UNQ.test(t[i])) i++;
                k = t.slice(j, i);
            }
            i = ws(t, i);
            if (t[i] !== ":") throw new SNBTError(`expected ':' at ${i}`);
            let v: SNBT;
            [v, i] = parseValue(t, i + 1);
            if (k in d) throw new SNBTError(`duplicate key ${k}`);
            d[k] = v;
            i = ws(t, i);
            if (t[i] === ",") { i++; continue; }
            if (t[i] === "}") return [d, i + 1];
            throw new SNBTError(`expected ',' or '}' at ${i}`);
        }
    }
    if (c === "[") {
        const lst: SNBT[] = [];
        i = ws(t, i + 1);
        if (t[i] === "]") return [lst, i + 1];
        for (;;) {
            let v: SNBT;
            [v, i] = parseValue(t, i);
            lst.push(v);
            i = ws(t, i);
            if (t[i] === ",") { i++; continue; }
            if (t[i] === "]") return [lst, i + 1];
            throw new SNBTError(`expected ',' or ']' at ${i}`);
        }
    }
    if (c === "'" || c === '"') return parseString(t, i);
    const j = i;
    while (i < t.length && UNQ.test(t[i])) i++;
    if (i === j) throw new SNBTError(`unexpected ${JSON.stringify(c)} at ${i}`);
    return [t.slice(j, i), i];
}

export function parse(text: string): SNBT {
    const [v, i] = parseValue(text, 0);
    if (ws(text, i) !== text.length) throw new SNBTError(`trailing data at ${i}`);
    return v;
}

export function parsePrefix(text: string, start: number): [SNBT, number] {
    return parseValue(text, start);
}

export function unquote(lit: string): string {
    const [v, end] = parseString(lit, 0);
    if (end !== lit.length) throw new SNBTError(`trailing data after string literal at ${end}`);
    return v;
}
