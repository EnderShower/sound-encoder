// Minecraft sound assets from misode/mcmeta (<version>-assets branches):
// version list, per-file CDN download with a persistent browser cache, a local
// mcmeta zip reader, and Ogg decoding.
//
// The GitHub zip archive itself (codeload.github.com) only allows CORS for
// render.githubusercontent.com, so the browser fetches the same files one by one
// from raw.githubusercontent.com (falling back to jsDelivr), or reads a zip the
// user downloaded (drag & drop).
import { inflateSync } from "fflate";
import { t } from "./i18n";

export interface VersionInfo {
    id: string; name: string; type: string; stable: boolean;
    data_pack_version: number; data_pack_version_minor?: number;
    resource_pack_version: number; release_time: string;
}

const VERSIONS_URLS = ["https://raw.githubusercontent.com/misode/mcmeta/summary/versions/data.json", "https://cdn.jsdelivr.net/gh/misode/mcmeta@summary/versions/data.json"];

export async function fetchVersions(): Promise<VersionInfo[]> {
    let last: unknown;
    for (const url of VERSIONS_URLS) {                  // raw.githubusercontent.com, then jsDelivr
        try {
            const r = await fetch(url);
            if (r.ok) return await r.json();
            last = new Error(`version list: HTTP ${r.status}`);
        } catch (e) { last = e; }
    }
    throw last;
}

export interface AssetSource {
    readonly label: string;
    sounds(): Promise<Record<string, unknown>>;          // sounds.json
    ogg(rel: string): Promise<ArrayBuffer>;              // rel = path under sounds/, no .ogg
}

// ---------------------------------------------------------------------------
// CDN (jsDelivr -> raw.githubusercontent.com), Cache Storage backed
// ---------------------------------------------------------------------------

const CACHE = "mcsr-assets-v1";

/** Cache Storage, or null when the browser refuses it (Firefox private windows,
 * blocked site data, insecure origins: "The operation is insecure."). */
let cacheWarned = false;
export let storageNote = "";
async function openCache(): Promise<Cache | null> {
    try {
        if (typeof caches === "undefined") throw new Error("Cache Storage unavailable");
        return await caches.open(CACHE);
    } catch (e) {
        if (!cacheWarned) {
            cacheWarned = true;
            storageNote = t("브라우저가 저장소 사용을 막아({e}) 내려받은 사운드를 캐시하지 않습니다. ", { e: (e as Error).message }) +
                t("이번 세션 동안만 메모리에 두고, 다음 방문 때 다시 받습니다.");
            console.warn(storageNote, e);
        }
        return null;
    }
}

export class CdnSource implements AssetSource {
    readonly label: string;
    private bases: string[];
    private key: string;
    constructor(readonly version: string, mirror?: string) {
        const ref = `${version}-assets`;
        this.bases = mirror
            ? [`${mirror}/${version}/`]
            // raw.githubusercontent.com is fast; jsDelivr (slow on cold files) covers rate limits / outages
            : [`https://raw.githubusercontent.com/misode/mcmeta/${ref}/`, `https://cdn.jsdelivr.net/gh/misode/mcmeta@${ref}/`];
        // stable cache key across the CDNs; a mirror gets its own so it never replaces the CDN files
        this.key = mirror ? `https://mcmeta.cache/mirror/${encodeURIComponent(mirror)}/${ref}/` : `https://mcmeta.cache/${ref}/`;
        this.label = mirror ? `local mirror (${version})` : `misode/mcmeta@${ref}`;
    }

    private mem = new Map<string, ArrayBuffer>();

    private async get(path: string): Promise<ArrayBuffer> {
        const key = this.key + path;
        const inMem = this.mem.get(key);
        if (inMem) return inMem.slice(0);
        const cache = await openCache();
        const hit = await cache?.match(key).catch(() => undefined);
        if (hit) return hit.arrayBuffer();
        let lastErr: unknown = null;
        for (const base of this.bases) {
            for (let attempt = 0; attempt < 3; attempt++) {
                try {
                    const r = await fetch(base + path);
                    if (r.status === 404) throw Object.assign(new Error(`404 ${path}`), { missing: true });
                    if (!r.ok) throw new Error(`HTTP ${r.status} ${path}`);
                    const buf = await r.arrayBuffer();
                    if (cache) await cache.put(key, new Response(buf.slice(0))).catch(() => this.mem.set(key, buf.slice(0)));
                    else this.mem.set(key, buf.slice(0));
                    return buf;
                } catch (e) {
                    if ((e as { missing?: boolean }).missing) throw e;     // the file does not exist in this version
                    lastErr = e;
                    await new Promise((res) => setTimeout(res, 300 * (attempt + 1)));
                }
            }
        }
        throw lastErr;
    }

    async sounds() {
        return JSON.parse(new TextDecoder().decode(await this.get("assets/minecraft/sounds.json")));
    }
    ogg(rel: string) { return this.get(`assets/minecraft/sounds/${rel}.ogg`); }
}

export async function clearAssetCache() {
    try { if (typeof caches !== "undefined") await caches.delete(CACHE); } catch { /* storage blocked */ }
}

export async function cacheUsage(): Promise<string> {
    const est = await navigator.storage?.estimate?.().catch(() => undefined);
    return est?.usage !== undefined ? `${(est.usage / 1e6).toFixed(0)} MB` : "?";
}

// ---------------------------------------------------------------------------
// Local mcmeta zip (lazy: central directory + per-entry reads from the File)
// ---------------------------------------------------------------------------

interface ZipEntry { name: string; method: number; csize: number; usize: number; offset: number }

export class ZipSource implements AssetSource {
    readonly label: string;
    private entries = new Map<string, ZipEntry>();
    private prefix = "";
    readonly version: string | null;

    private constructor(private file: File) {
        this.label = `zip: ${file.name}`;
        const m = /mcmeta-(.+)-assets/.exec(file.name);
        this.version = m ? m[1] : null;
    }

    static async open(file: File): Promise<ZipSource> {
        const z = new ZipSource(file);
        await z.readDirectory();
        return z;
    }

    private async bytes(start: number, end: number) {
        return new Uint8Array(await this.file.slice(start, end).arrayBuffer());
    }

    private async readDirectory() {
        const tailLen = Math.min(this.file.size, 65557);
        const tail = await this.bytes(this.file.size - tailLen, this.file.size);
        const dv = new DataView(tail.buffer);
        let eocd = -1;
        for (let i = tail.length - 22; i >= 0; i--) if (dv.getUint32(i, true) === 0x06054b50) { eocd = i; break; }
        if (eocd < 0) throw new Error("not a zip file");
        let count = dv.getUint16(eocd + 10, true);
        let cdSize = dv.getUint32(eocd + 12, true);
        let cdOff = dv.getUint32(eocd + 16, true);
        if (cdOff === 0xffffffff || count === 0xffff) {          // zip64
            const loc = eocd - 20;
            if (loc < 0 || dv.getUint32(loc, true) !== 0x07064b50) throw new Error("zip64 locator missing");
            const z64 = Number(dv.getBigUint64(loc + 8, true));
            const rec = await this.bytes(z64, z64 + 56);
            const rv = new DataView(rec.buffer);
            count = Number(rv.getBigUint64(32, true));
            cdSize = Number(rv.getBigUint64(40, true));
            cdOff = Number(rv.getBigUint64(48, true));
        }
        const cd = await this.bytes(cdOff, cdOff + cdSize);
        const cv = new DataView(cd.buffer);
        const dec = new TextDecoder();
        let p = 0;
        for (let i = 0; i < count; i++) {
            if (cv.getUint32(p, true) !== 0x02014b50) throw new Error("bad central directory");
            const method = cv.getUint16(p + 10, true);
            let csize = cv.getUint32(p + 20, true), usize = cv.getUint32(p + 24, true);
            const nl = cv.getUint16(p + 28, true), xl = cv.getUint16(p + 30, true), cl = cv.getUint16(p + 32, true);
            let offset = cv.getUint32(p + 42, true);
            const name = dec.decode(cd.subarray(p + 46, p + 46 + nl));
            // zip64 extra field
            let x = p + 46 + nl;
            const xe = x + xl;
            while (x + 4 <= xe) {
                const id = cv.getUint16(x, true), sz = cv.getUint16(x + 2, true);
                if (id === 1) {
                    let q = x + 4;
                    if (usize === 0xffffffff) { usize = Number(cv.getBigUint64(q, true)); q += 8; }
                    if (csize === 0xffffffff) { csize = Number(cv.getBigUint64(q, true)); q += 8; }
                    if (offset === 0xffffffff) { offset = Number(cv.getBigUint64(q, true)); }
                }
                x += 4 + sz;
            }
            this.entries.set(name, { name, method, csize, usize, offset });
            p += 46 + nl + xl + cl;
        }
        const sj = [...this.entries.keys()].find((n) => n.endsWith("assets/minecraft/sounds.json"));
        if (!sj) throw new Error("assets/minecraft/sounds.json not found in the zip");
        this.prefix = sj.slice(0, sj.length - "assets/minecraft/sounds.json".length);
    }

    private async read(path: string): Promise<Uint8Array> {
        const e = this.entries.get(this.prefix + path);
        if (!e) throw new Error(`404 ${path}`);
        const lh = await this.bytes(e.offset, e.offset + 30);
        const lv = new DataView(lh.buffer);
        if (lv.getUint32(0, true) !== 0x04034b50) throw new Error("bad local header");
        const start = e.offset + 30 + lv.getUint16(26, true) + lv.getUint16(28, true);
        const raw = await this.bytes(start, start + e.csize);
        if (e.method === 0) return raw;
        if (e.method === 8) return inflateSync(raw, { out: new Uint8Array(e.usize) });
        throw new Error(`unsupported zip method ${e.method}`);
    }

    has(rel: string) { return this.entries.has(`${this.prefix}assets/minecraft/sounds/${rel}.ogg`); }
    async sounds() { return JSON.parse(new TextDecoder().decode(await this.read("assets/minecraft/sounds.json"))); }
    async ogg(rel: string) {
        const b = await this.read(`assets/minecraft/sounds/${rel}.ogg`);
        return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
    }
}

// ---------------------------------------------------------------------------
// decoding
// ---------------------------------------------------------------------------

/** Channels / sample rate from the Vorbis identification header (no decode). */
export function oggInfo(buf: ArrayBuffer): { channels: number; rate: number } | null {
    const b = new Uint8Array(buf, 0, Math.min(buf.byteLength, 512));
    for (let i = 0; i + 16 < b.length; i++) {
        if (b[i] === 1 && b[i + 1] === 0x76 && b[i + 2] === 0x6f && b[i + 3] === 0x72 && b[i + 4] === 0x62 && b[i + 5] === 0x69 && b[i + 6] === 0x73) {
            const dv = new DataView(buf, i + 7);
            return { channels: dv.getUint8(4), rate: dv.getUint32(5, true) };
        }
    }
    return null;
}

export interface Decoded { x: Float32Array; sr: number; channels: number }

function mono(ab: AudioBuffer): Float32Array {
    const n = ab.length, c = ab.numberOfChannels;
    if (c === 1) return ab.getChannelData(0).slice();
    const x = new Float32Array(n);
    for (let ch = 0; ch < c; ch++) { const d = ab.getChannelData(ch); for (let i = 0; i < n; i++) x[i] += d[i]; }
    for (let i = 0; i < n; i++) x[i] /= c;
    return x;
}

/** Decode a Minecraft ogg at its native sample rate (like libsndfile). */
export async function decodeOgg(buf: ArrayBuffer): Promise<Decoded> {
    const info = oggInfo(buf) ?? { channels: 2, rate: 48000 };
    const rate = Math.min(384000, Math.max(3000, info.rate));
    const ab = await decoderAt(rate).decodeAudioData(buf.slice(0));
    return { x: mono(ab), sr: ab.sampleRate, channels: info.channels };
}

// one decoding context per sample rate (creating a context per file is slow, notably in Firefox)
const decoders = new Map<number, OfflineAudioContext>();
function decoderAt(rate: number) {
    let c = decoders.get(rate);
    if (!c) { c = new OfflineAudioContext(1, 1, rate); decoders.set(rate, c); }
    return c;
}

/** Decode any browser-supported audio/video file to mono at 44.1 kHz. */
export async function decodeInput(buf: ArrayBuffer): Promise<Float32Array> {
    const ab = await decoderAt(44100).decodeAudioData(buf);          // detached by the decoder: callers pass a fresh buffer
    return mono(ab);
}

/** Run async jobs with bounded concurrency, reporting progress. */
export async function mapLimit<T, R>(items: T[], limit: number, fn: (x: T, i: number) => Promise<R>, onProgress?: (done: number) => void): Promise<R[]> {
    const out = new Array<R>(items.length);
    let next = 0, done = 0;
    const run = async () => {
        for (;;) {
            const i = next++;
            if (i >= items.length) return;
            out[i] = await fn(items[i], i);
            onProgress?.(++done);
        }
    };
    await Promise.all(Array.from({ length: Math.min(limit, items.length) }, run));
    return out;
}
