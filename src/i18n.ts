// UI language.  The Korean text is the key: t("한국어 {x}", { x }) returns it in the
// current language (English from EN below), with {name} placeholders filled in.
// tests/i18n.test.ts checks that every t("...") in src/ has an English entry.
import { EN } from "./i18n_en";

export type Lang = "ko" | "en";
const KEY = "mcsr-lang";

function detect(): Lang {
    if (typeof document === "undefined") return "ko";           // tests / workers: the source text
    try {
        const saved = localStorage.getItem(KEY);
        if (saved === "ko" || saved === "en") return saved;
    } catch { /* storage blocked */ }
    const langs = navigator.languages?.length ? navigator.languages : [navigator.language];
    return langs.some((l) => l?.toLowerCase().startsWith("ko")) ? "ko" : "en";
}

export let lang: Lang = detect();

export function setLang(l: Lang) {
    lang = l;
    try { localStorage.setItem(KEY, l); } catch { /* storage blocked */ }
}

export function t(ko: string, vars?: Record<string, string | number>): string {
    let s = lang === "ko" ? ko : EN[ko] ?? ko;
    if (vars) s = s.replace(/\{(\w+)\}/g, (m, k) => (k in vars ? String(vars[k]) : m));
    return s;
}
