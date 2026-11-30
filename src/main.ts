import { strToU8, zipSync } from "fflate";
import { AssetSource, storageNote, cacheUsage, CdnSource, clearAssetCache, fetchVersions, VersionInfo, ZipSource } from "./assets";
import { fnBase, functionPathError, sanitizeClip, PackFS } from "./datapack";
import { createEngine, Engine } from "./engine";
import { kvClear } from "./kv";
import { pitchGrid } from "./catalog";
import { tpsError } from "./dsp";
import { applyTips, installTooltip } from "./tips";
import { ClipPlan, eventsCsv, planKey, ClipResult, defaultOptions, Options, prepare, Prepared, prepareKey, runClip } from "./pipeline";
import { FeaturePool } from "./pool";
import { GpuFeatures } from "./gpufeat";
import { wav } from "./render";
import { Lang, lang, setLang, t } from "./i18n";
import { SITE } from "./site";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
// only options that differ from the defaults are stored, so changed defaults reach returning users
const STORE = "mcsr-options-v2";
// localStorage can throw SecurityError when the browser blocks site data
const ls = {
    get: (k: string): string | null => { try { return localStorage.getItem(k); } catch { return null; } },
    set: (k: string, v: string) => { try { localStorage.setItem(k, v); } catch { /* blocked */ } },
};

// ---------------------------------------------------------------- state
function loadOptions(): Options {
    const parse = (k: string) => { try { return JSON.parse(ls.get(k) ?? "{}") as Partial<Options>; } catch { return {}; } };
    // a saved namespace (before the function path option) becomes "<namespace>:"
    const withPath = (o: Partial<Options> & { namespace?: string }) => {
        const { namespace, ...rest } = o;
        return namespace && !rest.functionPath ? { ...rest, functionPath: `${namespace}:` } : rest;
    };
    if (ls.get(STORE) !== null) return { ...defaultOptions, ...withPath(parse(STORE)) };
    // v1 stored every option (old defaults and the old cost scale included): keep the output settings only
    const old = parse("mcsr-options-v1") as Record<string, unknown>;
    const keep = ["format", "oneCommandMode", "machineChunk", "source", "namespace", "cooldown", "reuse"];
    return { ...defaultOptions, ...withPath(Object.fromEntries(keep.filter((k) => old[k] !== undefined).map((k) => [k, old[k]]))) };
}
const opts: Options = loadOptions();
let useGpu = ls.get("mcsr-gpu") !== "0";
let versions: VersionInfo[] = [];
let showSnapshots = ls.get("mcsr-snap") === "1";
let assetMode: "cdn" | "zip" = "cdn";
let zipSource: ZipSource | null = null;
let mergePack: { name: string; fs: PackFS } | null = null;
/** text for innerHTML */
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
type Clip = { file: File; name: string };
const clips: Clip[] = [];
let prepared: Prepared | null = null;
let pool: FeaturePool | null = null;
let engine: Engine | null = null;
let gpuFeat: GpuFeatures | null | undefined;      // undefined = not tried yet
let abort: AbortController | null = null;
/** finished conversions of this session: file key -> the settings they were made with and their plan */
const done = new Map<string, { settings: string; plan: ClipPlan }>();
/** data pack format of 26.3 (the command syntax this tool writes), for when the version list is missing */
const DP_FALLBACK = { dp: 121, minor: 0 };
/** same file (name, size, modification time): the clip name only labels the outputs, not the plan */
const clipKey = (c: { file: File }) => `${c.file.name}|${c.file.size}|${c.file.lastModified}`;
/** what the results section shows (kept to redraw it in another language) */
let shown: ClipResult[] = [];
let downloads: { events?: { versionId: string; tps: number; results: ClipResult[] }; pack?: { fname: string; data: Uint8Array; clips: number; merged: boolean } } = {};
let gpuState: "ok" | "noadapter" | "unsupported" | "checking" = "checking";
/** dev server only (vite.config.ts serves it); ignored in a build */
const mirror = import.meta.env.DEV ? new URLSearchParams(location.search).get("mirror") ?? undefined : undefined;
const save = () => ls.set(STORE, JSON.stringify(Object.fromEntries(Object.entries(opts).filter(([k, v]) => JSON.stringify(v) !== JSON.stringify(defaultOptions[k as keyof Options])))));

// ---------------------------------------------------------------- widgets
type Choice<T> = [T, string];
/** Button row; labels are Korean source text (translated, kept in data-ko for the tooltips). */
function seg<T>(host: HTMLElement, choices: Choice<T>[], get: () => T, set: (v: T) => void) {
    host.innerHTML = "";
    host.classList.add("seg");
    const btns = choices.map(([v, label]) => {
        const b = document.createElement("button");
        b.type = "button"; b.textContent = t(label); b.dataset.ko = label;
        b.onclick = () => { set(v); paint(); };
        host.appendChild(b);
        return [v, b] as const;
    });
    const paint = () => btns.forEach(([v, b]) => pressed(b, JSON.stringify(v) === JSON.stringify(get())));
    paint();
    return paint;
}

const painters: (() => void)[] = [];

/** Selected look and aria-pressed together (the colour alone says nothing to a screen reader). */
function pressed(b: HTMLElement, on: boolean) {
    b.classList.toggle("on", on);
    b.setAttribute("aria-pressed", String(on));
}

let labelIds = 0;
/** An option row's label; the row becomes a group named by it. */
function labelEl(ko: string, row?: HTMLElement) {
    const l = document.createElement("label");
    l.textContent = t(ko); l.dataset.ko = ko;
    if (row) { l.id = `optlabel${++labelIds}`; row.setAttribute("role", "group"); row.setAttribute("aria-labelledby", l.id); }
    return l;
}

/** "직접 설정": a free value for a numeric (or spec) option, validated before use. */
interface Custom { min?: number; max?: number; int?: boolean; text?: boolean; unit?: string; check?: (v: number | string) => string | null }

function option<K extends keyof Options>(host: HTMLElement, label: string, key: K, choices: Choice<Options[K]>[], hint?: string, custom?: Custom) {
    const row = document.createElement("div");
    row.className = "opt";
    row.appendChild(labelEl(label, row));
    const s = document.createElement("div");
    row.appendChild(s);
    host.appendChild(row);
    const isChoice = () => choices.some(([v]) => JSON.stringify(v) === JSON.stringify(opts[key]));
    const paintSeg = seg(s, choices, () => opts[key], (v) => { opts[key] = v; save(); refresh(); });
    if (custom) {
        const unitText = custom.unit ? t(custom.unit) : "";
        const btn = document.createElement("button");
        btn.dataset.custom = "1";             // the "직접 설정" button (its label changes to "직접: <value>")
        btn.type = "button";
        s.appendChild(btn);
        const box = document.createElement("span");
        box.className = "custom hidden";
        const inp = document.createElement("input");
        inp.type = custom.text ? "text" : "number";
        if (!custom.text) {
            if (custom.min !== undefined) inp.min = String(custom.min);
            if (custom.max !== undefined) inp.max = String(custom.max);
            inp.step = custom.int ? "1" : "any";
        }
        const ok = document.createElement("button");
        ok.type = "button"; ok.textContent = t("적용");
        const msg = document.createElement("span");
        msg.className = "err";
        const unit = document.createElement("span");
        unit.className = "hint"; unit.textContent = unitText;
        box.append(inp, unit, ok, msg);
        row.appendChild(box);
        const apply = () => {
            const raw = inp.value.trim();
            let v: number | string = raw;
            if (!custom.text) {
                v = Number(raw);
                if (raw === "" || !Number.isFinite(v)) { msg.textContent = t("숫자를 입력하세요"); return; }
                if (custom.int && !Number.isInteger(v)) { msg.textContent = t("정수만 가능합니다"); return; }
                if (custom.min !== undefined && v < custom.min) { msg.textContent = t("{n} 이상이어야 합니다", { n: custom.min }); return; }
                if (custom.max !== undefined && v > custom.max) { msg.textContent = t("{n} 이하여야 합니다", { n: custom.max }); return; }
            } else if (!raw) { msg.textContent = t("값을 입력하세요"); return; }
            const err = custom.check?.(v);
            if (err) { msg.textContent = err; return; }
            msg.textContent = "";
            (opts as unknown as Record<string, unknown>)[key] = v;
            save(); refresh();
        };
        ok.onclick = apply;
        inp.onkeydown = (e) => { if (e.key === "Enter") apply(); };
        btn.onclick = () => { box.classList.remove("hidden"); inp.value = String(opts[key]); inp.focus(); inp.select(); };
        painters.push(() => {
            paintSeg();
            const own = !isChoice();
            btn.textContent = own ? t("직접: {v}", { v: `${opts[key]}${unitText}` }) : t("직접 설정");
            pressed(btn, own);
            if (own) { box.classList.remove("hidden"); if (document.activeElement !== inp) inp.value = String(opts[key]); }
            else { msg.textContent = ""; box.classList.add("hidden"); }
        });
    } else painters.push(paintSeg);
    if (hint) { const h = document.createElement("span"); h.className = "hint"; h.textContent = t(hint); row.appendChild(h); }
    return row;
}
function toggles(host: HTMLElement, label: string, items: [keyof Options, string][]) {
    const row = document.createElement("div");
    row.className = "opt";
    row.appendChild(labelEl(label, row));
    for (const [key, text] of items) {
        const b = document.createElement("button");
        b.type = "button"; b.className = "toggle"; b.textContent = t(text); b.dataset.ko = text;
        const paint = () => pressed(b, Boolean(opts[key]));
        b.onclick = () => { (opts as unknown as Record<string, unknown>)[key] = !opts[key]; save(); paint(); };
        painters.push(paint);
        paint();
        row.appendChild(b);
    }
    host.appendChild(row);
}
/** A row with a label and a button row (not bound to an option). */
function plainRow(host: HTMLElement, label: string) {
    const row = document.createElement("div");
    row.className = "opt";
    row.appendChild(labelEl(label, row));
    const s = document.createElement("div");
    row.appendChild(s);
    host.appendChild(row);
    return s;
}

const PRESETS: Record<string, Partial<Options>> = {
    fast: { candidates: 128, fine: 6, rounds: 1, replacePasses: 0 },
    default: { candidates: 256, fine: 10, rounds: 2, replacePasses: 1 },
    high: { candidates: 512, fine: 16, rounds: 3, replacePasses: 2 },
};
const presetOf = () => Object.entries(PRESETS).find(([, p]) => Object.entries(p).every(([k, v]) => opts[k as keyof Options] === v))?.[0] ?? "custom";

let ocRow: HTMLElement, chunkRow: HTMLElement, installRow: HTMLElement;
function buildOptions() {
    const o = $("options"), a = $("advanced");
    o.innerHTML = ""; a.innerHTML = ""; painters.length = 0;
    option(o, "출력 형식", "format", [["datapack", "데이터팩"], ["onecommand", "원커맨드"], ["both", "데이터팩 + 원커맨드"], ["events", "사운드 목록"]],
        "사운드 목록: 사운드마다 시작·끝 시간과 이벤트 이름만 담은 CSV/JSON. 명령 문법과 무관해 앞으로 나올 버전에도 쓸 수 있습니다.");
    ocRow = option(o, "원커맨드 방식", "oneCommandMode", [["global", "전역 (버튼)"], ["item", "아이템 (당근 낚싯대)"], ["both", "둘 다"]]);
    installRow = option(o, "장치 설치 방식", "installMode", [["direct", "직접 설치"], ["drop", "드롭 설치"]],
        "드롭 설치: 1번 부품이 장치와 함께 인스톨러를 만들고, 나머지 부품은 인스톨러 쪽으로 던지면(Q) 설치되고, 여러 개를 한꺼번에 던지면 옆 칸들에서 동시에 설치합니다. 설치가 끝나면 인스톨러는 사라집니다.");
    chunkRow = option(o, "장치 지급 단위", "machineChunk", [[0, "전부"], [36, "인벤토리 (36)"], [9, "핫바 (9)"]],
        "데이터팩의 give_machine이 장치 부품을 몇 개씩 줄지. 전부가 아니면 give_machine/next를 부를 때마다 다음 묶음을 줍니다. 직접 설정: 1~36", { min: 1, max: 36, int: true });
    option(o, "사운드 카테고리", "source", [["auto", "자동"], ["record", "record"], ["voice", "voice"], ["ambient", "ambient"], ["weather", "weather"],
        ["block", "block"], ["hostile", "hostile"], ["neutral", "neutral"], ["player", "player"], ["master", "master"]],
        "자동: 팩 안의 다른 클립과 겹치지 않는 카테고리를 배정 (stopsound 간섭 방지)");
    painters.push(seg(plainRow(o, "품질 프리셋"), [["fast", "빠름"], ["default", "기본"], ["high", "고품질"], ["custom", "사용자 지정"]] as Choice<string>[], presetOf,
        (v) => { if (PRESETS[v]) { Object.assign(opts, PRESETS[v]); save(); refresh(); } }));
    option(o, "피치 단계", "pitchSteps", [["0", "끔"], ["-12:12:2", "온음"], ["-12:12:1", "반음"]],
        "playsound 피치(0.5~2.0)를 후보로 사용. 직접 설정: 반음 단위 '최소:최대:간격'(예 -12:12:0.5) 또는 목록(예 -12,-5,0,7,12)",
        { text: true, check: (v) => (pitchGrid(String(v)).length ? null : t("형식: -12:12:1 또는 -12,0,12 (±12 반음 이내)")) });
    option(o, "랜덤 사운드", "randomThreshold", [[0, "제외"], [0.03, "엄격"], [0.06, "보통"], [0.12, "느슨"]],
        "여러 변형 중 무작위로 재생되는 이벤트를 변형끼리 충분히 비슷할 때만 사용. 켜면 비교용으로 처음 한 번 사운드 약 4,800개(약 80MB)를 받습니다 (제외 시 약 280개). 품질 차이는 작습니다. 직접 설정: 0~1",
        { min: 0, max: 1 });
    option(o, "TPS", "tps", [[20, "20 (기본)"], [25, "25"], [30, "30"], [50, "50"], [60, "60"]],
        "재생할 월드의 초당 틱 수. 20이 아니면 월드를 /tick rate <값> 으로 맞춰야 합니다. 높을수록 소리 시작·정지 시점이 촘촘해지지만 변환이 오래 걸립니다. 직접 설정: 44100의 약수 (예 21, 35, 42, 70, 75, 100)",
        { min: 1, max: 1000, int: true, check: (v) => (tpsError(Number(v), opts.sub) ? t("44100의 약수이면서 틱 분석 조각({sub})으로 나눠떨어져야 합니다 (예 20 25 30 50 60 100)", { sub: opts.sub }) : null) });
    option(o, "동시 재생", "maxVoices", [[16, "16"], [32, "32"], [48, "48"], [64, "64"]], undefined, { min: 1, max: 247, int: true });
    toggles(o, "후보 포함", [["allowStereo", "스테레오"], ["includeMusic", "음악·음반"], ["includeStreams", "스트리밍"], ["volumeBoost", "볼륨 부스트"]]);

    option(a, "틱당 재생 수", "maxPlaysPerTick", [[4, "4"], [8, "8"], [12, "12"], [16, "16"]], undefined, { min: 1, max: 64, int: true });
    option(a, "틱 분석 조각", "sub", [[1, "1"], [3, "3"], [5, "5"], [7, "7"]], "한 틱을 몇 조각으로 나눠 FFT 분석할지. 한 틱의 샘플 수(20 TPS: 2205)의 약수만 가능 (20 TPS: 1 3 5 7 9 15 21 35 45 49 63 …)",
        { min: 1, max: 63, int: true, check: (v) => (tpsError(opts.tps, Number(v)) ? t("한 틱의 샘플 수({n})의 약수여야 합니다", { n: 44100 / opts.tps }) : null) });
    option(a, "주파수 대역", "bands", [[40, "40"], [64, "64"], [96, "96"]], undefined, { min: 8, max: 256, int: true });
    option(a, "평가 구간", "horizon", [[8, "8틱"], [12, "12틱"], [16, "16틱"], [24, "24틱"]], "새 사운드 후보를 처음 몇 틱으로 평가할지", { min: 2, max: 64, int: true, unit: "틱" });
    option(a, "후보 수", "candidates", [[128, "128"], [256, "256"], [512, "512"], [1024, "1024"]], undefined, { min: 8, max: 8192, int: true });
    option(a, "정밀 평가", "fine", [[6, "6"], [10, "10"], [16, "16"], [24, "24"]], undefined, { min: 1, max: 128, int: true });
    option(a, "라운드", "rounds", [[1, "1"], [2, "2"], [3, "3"]], undefined, { min: 1, max: 10, int: true });
    option(a, "교체 패스", "replacePasses", [[0, "0"], [1, "1"], [2, "2"]], undefined, { min: 0, max: 10, int: true });
    option(a, "긴 사운드 제외", "maxSoundSeconds", [[4, "4초"], [12, "12초"], [30, "30초"]], undefined, { min: 0.05, max: 600, unit: "초" });
    option(a, "넘침 벌점", "over", [[0.5, "0.5"], [1, "1"], [1.5, "1.5"]], "원본에 없는 소리를 내는 오차의 가중치 (1 미만: 빠진 소리를 더 무겁게)", { min: 0, max: 20, check: (v) => (Number(v) > 0 ? null : t("0보다 커야 합니다")) });
    option(a, "재생 비용", "playCost", [[1, "1"], [2, "2"], [4, "4"]], "클수록 사운드를 덜 씀 (단위: 정지 비용 기본값 = 1)", { min: 0, max: 1000 });
    option(a, "정지 비용", "stopCost", [[0.5, "0.5"], [1, "1"], [2, "2"]], "클수록 stopsound를 덜 씀 (단위: 1 = 평균 에너지의 0.001배)", { min: 0, max: 1000 });
    option(a, "입력 정규화", "targetPeak", [[0.5, "0.5"], [0.9, "0.9"], [1, "1.0"]], "입력 오디오의 최대 진폭을 이 값으로 맞춤 (0 = 그대로)", { min: 0, max: 1 });
    option(a, "난수 시드", "seed", [[0, "0"], [1, "1"], [2, "2"]], undefined, { min: 0, max: 2147483647, int: true });
    option(a, "아이템 쿨다운", "cooldown", [[5, "5틱"], [10, "10틱"], [20, "20틱"]], undefined, { min: 0, max: 72000, int: true, unit: "틱" });
    option(a, "아이템 재사용", "reuse", [["restart", "재시작"], ["overlap", "겹쳐 재생"]]);
    painters.push(seg(plainRow(a, "계산 장치"), [[true, "WebGPU"], [false, "CPU"]] as Choice<boolean>[], () => useGpu,
        (v) => { useGpu = v; ls.set("mcsr-gpu", v ? "1" : "0"); engine?.destroy(); engine = null; }));
}

function refresh() {
    painters.forEach((p) => p());
    applyTips();
    ocRow.classList.toggle("hidden", opts.format === "datapack" || opts.format === "events");
    chunkRow.classList.toggle("hidden", opts.format !== "both");
    installRow.classList.toggle("hidden", opts.format !== "both");
}

// ---------------------------------------------------------------- versions & assets
function selectedVersion(): VersionInfo | undefined {
    return versions.find((v) => v.id === ($("version") as HTMLSelectElement).value);
}

function fillVersions() {
    const sel = $("version") as HTMLSelectElement;
    const cur = sel.value || ls.get("mcsr-version") || "";
    sel.innerHTML = "";
    for (const v of versions) {
        if (!showSnapshots && v.type !== "release") continue;
        const o = document.createElement("option");
        o.value = v.id; o.textContent = v.type !== "release" ? t("{v} (스냅샷)", { v: v.id }) : v.id;
        sel.appendChild(o);
    }
    const keep = [...sel.options].find((o) => o.value === cur) ?? [...sel.options].find((o) => o.value === "26.3") ?? sel.options[0];
    if (keep) sel.value = keep.value;
    versionChanged();
}

function versionChanged() {
    const v = selectedVersion();
    if (!v) return;
    ls.set("mcsr-version", v.id);
    const old = isOlder(v.id, "26.3");
    $("assetinfo").innerHTML = t("데이터팩 포맷 <b>{f}</b> · ", { f: esc(`${v.data_pack_version}${v.data_pack_version_minor ? "." + v.data_pack_version_minor : ""}`) }) +
        (assetMode === "cdn" ? t("사운드는 <code>misode/mcmeta@{v}-assets</code>에서 필요한 파일만 받아 브라우저에 캐시합니다 (처음 한 번 · 랜덤 사운드 제외 시 약 6MB, 포함 시 약 80MB).", { v: esc(v.id) }) : "") +
        (v.id === "26.3" ? "" : ` <span class="warn">${old
            ? t("⚠ 데이터팩·원커맨드의 명령은 26.3 문법이라 이전 버전에서는 동작하지 않을 수 있습니다. 버전과 무관하게 쓰려면 출력 형식 '사운드 목록'을 고르세요.")
            : t("⚠ 데이터팩·원커맨드의 명령은 26.3 문법이라 이후 버전에서는 동작하지 않을 수 있습니다. 버전과 무관하게 쓰려면 출력 형식 '사운드 목록'을 고르세요.")}</span>`);
}

function isOlder(a: string, b: string): boolean {
    const ia = versions.findIndex((v) => v.id === a), ib = versions.findIndex((v) => v.id === b);
    return ia >= 0 && ib >= 0 && ia > ib;                // list is newest first
}

function source(): AssetSource {
    if (assetMode === "zip") {
        if (!zipSource) throw new Error(t("mcmeta zip 파일을 선택하세요"));
        return zipSource;
    }
    const v = selectedVersion();
    if (!v) throw new Error(t("버전을 선택하세요"));
    return new CdnSource(v.id, mirror);
}

// ---------------------------------------------------------------- clips
function renderClips() {
    const ul = $("cliplist");
    ul.innerHTML = "";
    clips.forEach((c, i) => {
        const li = document.createElement("li");
        const name = document.createElement("input");
        name.type = "text"; name.value = c.name; name.title = t("클립 이름 (함수 경로, audio_player 값)");
        name.onchange = () => { c.name = uniqueClipName(name.value, c); name.value = c.name; };
        const f = document.createElement("span");
        f.className = "fname"; f.textContent = `${c.file.name} · ${(c.file.size / 1e6).toFixed(1)} MB`;
        const rm = document.createElement("button");
        rm.className = "ghost"; rm.textContent = t("삭제");
        rm.onclick = () => { clips.splice(i, 1); renderClips(); };
        li.append(name, f, rm);
        ul.appendChild(li);
    });
}

/** A clip name no other clip uses (two clips with one name would overwrite each other in the data pack). */
function uniqueClipName(raw: string, self?: Clip) {
    const name = sanitizeClip(raw);
    const taken = new Set(clips.filter((c) => c !== self).map((c) => c.name));
    if (name !== "datapack" && !taken.has(name)) return name;
    let n = 2;
    while (taken.has(`${name}_${n}`)) n++;
    return `${name}_${n}`;
}

function addFiles(files: FileList | File[]) {
    const skipped: string[] = [];
    for (const file of files) {
        // a drop is not filtered by the input's accept list; an empty type (unknown extension) is let through
        if (file.type && !/^(audio|video)\//.test(file.type)) { skipped.push(file.name); continue; }
        clips.push({ file, name: uniqueClipName(file.name.replace(/\.[^.]+$/, "")) });
    }
    if (skipped.length) alert(t("오디오/동영상 파일이 아니라서 건너뛰었습니다: {list}", { list: skipped.join(", ") }));
    renderClips();
}

// ---------------------------------------------------------------- run
const logEl = $("log");
function log(s: string) { logEl.textContent += s + "\n"; logEl.scrollTop = logEl.scrollHeight; }
function progress(what: string, done: number, total: number) {
    $("bar").style.width = `${total ? (100 * done) / total : 0}%`;
    const pb = $("progress");
    if (total) { pb.setAttribute("aria-valuenow", String(Math.round((100 * done) / total))); } else pb.removeAttribute("aria-valuenow");
    $("ptext").textContent = total ? `${what} ${done}/${total}` : done ? `${what} ${done}` : what;
}

function download(name: string, data: Blob | Uint8Array | string, type = "application/octet-stream") {
    const blob = data instanceof Blob ? data : new Blob([data as BlobPart], { type });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}

async function showCacheUsage() { $("cache").textContent = t("브라우저 저장소 {n}", { n: await cacheUsage() }); }

async function run() {
    if (!clips.length) { alert(t("입력 클립을 추가하세요")); return; }
    const fp = ($("fnpath") as HTMLInputElement).value.trim() || "soundencoder:";
    if (tpsError(opts.tps, opts.sub)) {
        alert(t("TPS {tps}에서는 틱 분석 조각 {sub}개를 쓸 수 없습니다: 한 틱의 샘플 수({n})가 조각 수로 나눠떨어져야 합니다. 고급 옵션에서 틱 분석 조각을 바꾸세요.",
            { tps: opts.tps, sub: opts.sub, n: 44100 / opts.tps }));
        return;
    }
    if (functionPathError(fp)) { alert(t("함수 경로는 soundencoder: 이나 my_datapack:soundencoder/ 처럼 '네임스페이스:폴더/' 형식이어야 합니다 (a-z 0-9 _ . - 만)")); return; }
    const fb = fnBase(fp);
    if (mergePack && !fb.prefix && mergePack.fs.list(`${fb.F}/`).length && !mergePack.fs.has(fb.manifest)) {
        alert(t("병합할 데이터팩이 이미 {ns} 네임스페이스에 함수를 갖고 있습니다. 함수 경로를 {ns}:soundencoder/ 처럼 폴더까지 지정하세요.", { ns: fb.N }));
        return;
    }
    opts.functionPath = fp; save();
    const v = selectedVersion();
    if (assetMode !== "zip" && !v) { alert(t("마인크래프트 버전 목록을 받지 못했습니다. 인터넷 연결을 확인하고 새로고침하거나, 에셋 zip 파일을 직접 고르세요.")); return; }
    const versionId = assetMode === "zip" ? zipSource?.version ?? v?.id ?? "zip" : v!.id;
    const vinfo = versions.find((x) => x.id === versionId) ?? v;
    if (!vinfo) log(`[warn] ${t("버전 정보가 없어 데이터팩 포맷을 {f}(26.3)로 씁니다", { f: DP_FALLBACK.dp })}`);
    abort = new AbortController();
    $("run").setAttribute("disabled", ""); $("cancel").removeAttribute("disabled");
    lockInputs(true);
    const o: Options = { ...opts }, list = [...clips];
    logEl.textContent = "";
    shown = []; downloads = {};
    renderResults();
    try {
        pool ??= new FeaturePool();
        // a GPU that was lost or failed is replaced (a new device) instead of failing every run
        if (engine?.failed) { engine.destroy(); engine = null; }
        if (gpuFeat?.failed) { gpuFeat.destroy(); gpuFeat = undefined; }
        engine ??= await createEngine(useGpu);
        if (useGpu && gpuFeat === undefined) gpuFeat = await GpuFeatures.create();
        log(`[engine] ${engine.label}, feature workers: ${pool.size}`);
        const src = source();
        const key = prepareKey(`${versionId}|${src.label}`, o);
        if (!prepared || prepared.key !== key) {
            prepared = null;
            prepared = await prepare(`${versionId}|${src.label}`, src, o, pool, log, progress, abort.signal, useGpu ? gpuFeat ?? null : null);
            if (storageNote) log(`[assets] ${t("주의: {s}", { s: storageNote })}`);
        }
        const pack = o.format === "onecommand" || o.format === "events" ? null : mergePack ? mergePack.fs.clone() : new PackFS();
        const assigned: Record<string, string> = {};
        const results: ClipResult[] = [];
        // every setting that can change a plan (version, sound source, compute device and the planning
        // options); output-only options (format, function path, cooldown ...) just rewrite the outputs
        const settings = JSON.stringify([planKey(o), versionId, src.label, useGpu]);
        // forget the results of clips that are no longer in the list (their audio is tens of MB)
        const keep = new Set(list.map(clipKey));
        for (const [k, d] of done) if (!keep.has(k)) { releaseAudio(d.plan); done.delete(k); }
        for (const [i, c] of list.entries()) {
            log(`\n===== [${i + 1}/${list.length}] ${c.file.name} -> clip '${c.name}' =====`);
            progress(t("변환 중: {c}", { c: c.name }), i, list.length);
            try {
                // same file and the same settings: reuse the plan
                const fileKey = clipKey(c);
                const prev = done.get(fileKey);
                const r = await runClip(prepared, engine, pool, { name: c.name, data: () => c.file.arrayBuffer() }, o, pack, assigned,
                    { dp: vinfo?.data_pack_version ?? DP_FALLBACK.dp, dpMinor: vinfo?.data_pack_version_minor ?? DP_FALLBACK.minor }, log, abort.signal, progress,
                    prev?.settings === settings ? prev.plan : undefined);
                if (prev && prev.plan.preview !== r.preview) releaseAudio(prev.plan);
                done.set(fileKey, { settings, plan: r });
                results.push(r);
                shown.push(r);
                $("cards").appendChild(resultCard(r));
                $("results").classList.remove("hidden");
            } catch (e) {
                if ((e as Error).name === "AbortError") throw e;
                log(`[error] ${c.name}: ${(e as Error).message}`);
                console.error(e);
                if (engine?.failed) {                  // lost / failed GPU: the next clips get a new device
                    engine.destroy();
                    engine = await createEngine(useGpu);
                    log(`[engine] ${t("GPU 오류로 계산 장치를 다시 만들었습니다: {e}", { e: engine.label })}`);
                }
            }
        }
        progress(t("완료"), list.length, list.length);
        if (o.format === "events" && results.length) downloads.events = { versionId, tps: o.tps, results };
        const invalid = results.filter((r) => r.errors.length).map((r) => r.name);
        if (pack && invalid.length) log(`\n[error] ${t("검증 오류가 있어 데이터팩을 만들지 않았습니다: {list}", { list: invalid.join(", ") })}`);
        if (pack && results.length && !invalid.length) {
            progress(t("데이터팩 압축"), 0, 0);
            const data = await pack.toZipAsync();
            progress(t("완료"), list.length, list.length);
            downloads.pack = { fname: mergePack ? mergePack.name : `${fnBase(fp).I}_datapack.zip`, data, clips: results.length, merged: !!mergePack };
        }
        renderResults();
    } catch (e) {
        if ((e as Error).name === "AbortError") log(`\n[${t("취소됨")}]`);
        else {
            log(`\n[error] ${(e as Error).message}`); console.error(e);
            if (engine?.failed) { engine.destroy(); engine = null; }
            if (gpuFeat?.failed) { gpuFeat.destroy(); gpuFeat = undefined; }
        }
    } finally {
        $("run").removeAttribute("disabled"); $("cancel").setAttribute("disabled", "");
        lockInputs(false);
        abort = null;
        await showCacheUsage();
    }
}

/** Empties a zip picker (its hidden input and the file name next to its button). */
function clearPicker(id: string) {
    ($(id) as HTMLInputElement).value = "";
    const name = document.querySelector(`button.filebtn[data-for="${id}"]`)?.nextElementSibling;
    if (name) name.textContent = "";
}

/** Inputs that must not change while a conversion runs (it works on a snapshot, but the
 * compute device switch would destroy the engine in use and the clip list would shift). */
function lockInputs(on: boolean) {
    for (const id of ["drop", "cliplist", "options", "advanced", "fnpath", "mergebtn", "clearmerge", "assetsrc", "ziprow", "version", "vfilter", "clearcache"]) {
        const el = document.getElementById(id);
        if (el) el.inert = on;
    }
    $("drop").classList.toggle("locked", on);
}

/** The results section: download buttons for the whole run and a card per clip. */
function renderResults() {
    const dl = $("packdl"), cards = $("cards");
    dl.innerHTML = ""; cards.innerHTML = "";
    $("results").classList.toggle("hidden", !shown.length);
    const ev = downloads.events;
    if (ev) {
        const b = document.createElement("button");
        b.className = "primary";
        b.textContent = t("사운드 목록 모두 받기 (클립 {n}개, zip)", { n: ev.results.length });
        b.onclick = () => {
            const files: Record<string, Uint8Array> = {};
            for (const r of ev.results) {
                files[`${r.name}.csv`] = strToU8(eventsCsv(r.events, ev.tps));
                files[`${r.name}.json`] = strToU8(JSON.stringify(r.events, null, 1));
            }
            files["README.txt"] = strToU8(t("마인크래프트 {v} 사운드 이벤트 목록 (sound-encoder)", { v: ev.versionId }) + "\n" +
                t("start, end: 초 단위 (1/{tps}초 = 1틱 간격, {tps} TPS). sound: 사운드 이벤트 ID.", { tps: ev.tps }) + "\n" +
                t("start 시각에 해당 사운드를 재생하고, end 시각에 멈추거나(stopsound) 자연히 끝납니다.") + "\n");
            download(`sound_events_${ev.versionId}.zip`, zipSync(files), "application/zip");
        };
        dl.append(b);
    }
    const pk = downloads.pack;
    if (pk) {
        const b = document.createElement("button");
        b.className = "primary";
        b.textContent = t("데이터팩 다운로드 ({f})", { f: pk.fname });
        b.onclick = () => download(pk.fname, pk.data, "application/zip");
        const hint = document.createElement("span");
        hint.className = "hint";
        hint.textContent = pk.merged ? t("클립 {n}개 + 기존 팩 · 월드의 datapacks 폴더에 zip 그대로 넣고 /reload", { n: pk.clips })
            : t("클립 {n}개 · 월드의 datapacks 폴더에 zip 그대로 넣고 /reload", { n: pk.clips });
        dl.append(b, hint);
    }
    for (const r of shown) cards.appendChild(resultCard(r));
}

const audioUrls = new WeakMap<Float32Array, string>();
const audioUrl = (x: Float32Array) => { let u = audioUrls.get(x); if (!u) { u = URL.createObjectURL(wav(x)); audioUrls.set(x, u); } return u; };
/** Frees the preview WAVs of a result that was replaced (a few dozen MB for a long clip). */
function releaseAudio(r: { target: Float32Array; preview: Float32Array }) {
    for (const x of [r.target, r.preview]) { const u = audioUrls.get(x); if (u) { URL.revokeObjectURL(u); audioUrls.delete(x); } }
}

function resultCard(r: ClipResult) {
    const card = document.createElement("div");
    card.className = "card";
    const m = r.metrics;
    const when = r.reused ? t("이전 변환 재사용 (원래 {s}초)", { s: r.planS.toFixed(1) }) : t("{s}초 소요", { s: r.timeS.toFixed(1) });
    card.innerHTML = `<h3>${r.name} <span class="hint">(${t("{d}초 · {n}틱 · 카테고리 {c}", { d: r.durationS.toFixed(2), n: r.ticks, c: r.source })} · ${when})</span></h3>
    <table>
        <tr><td>${t("로그 스펙트럼 거리")}</td><td>${m.lsd_db.toFixed(2)} dB</td><td class="hint">${t("낮을수록 좋음 (무음 ≈ 26)")}</td></tr>
        <tr><td>${t("스펙트럼 오차 비율")}</td><td>${m.spectral_convergence.toFixed(3)}</td><td class="hint">${t("0 완벽 · 1 무음 수준")}</td></tr>
        <tr><td>${t("음량 흐름 상관")}</td><td>${m.envelope_db_corr.toFixed(3)}</td><td class="hint">${t("1에 가까울수록 좋음")}</td></tr>
        <tr><td>${t("압축 손실")}</td><td>${m.compressed_loss.toFixed(3)}</td><td class="hint">${t("플래너 목표 함수")}</td></tr>
        <tr><td>${t("재생 / 정지")}</td><td>${r.counts.plays} / ${r.counts.stops}</td><td class="hint">${t("사운드 {u}종 · 최대 동시 {v}", { u: r.counts.uniqueEvents, v: r.counts.maxVoices })}</td></tr>
    </table>`;
    const players = document.createElement("div");
    players.className = "players";
    for (const [label, x] of [["원본", r.target], ["재구성", r.preview]] as const) {
        const l = document.createElement("span"); l.textContent = t(label);
        const au = document.createElement("audio"); au.controls = true; au.src = audioUrl(x);
        players.append(l, au);
    }
    card.appendChild(players);
    const dl = document.createElement("div");
    dl.className = "row";
    const btn = (text: string, f: () => void) => { const b = document.createElement("button"); b.textContent = text; b.onclick = f; dl.appendChild(b); };
    btn(t("재구성 WAV"), () => download(`${r.name}_preview.wav`, wav(r.preview)));
    btn(t("사운드 목록 CSV ({n}개)", { n: r.events.length }), () => download(`${r.name}_sounds.csv`, eventsCsv(r.events, r.tps), "text/csv"));
    btn(t("사운드 목록 JSON"), () => download(`${r.name}_sounds.json`, JSON.stringify(r.events, null, 1), "application/json"));
    btn("timeline.json", () => download(`${r.name}_timeline.json`, JSON.stringify(r.timeline, null, 1), "application/json"));
    if (!r.errors.length) for (const { mode, parts, info } of r.oneCommand) {
        btn(mode === "global" ? t("원커맨드 전역 ({n}개)", { n: parts.length }) : t("원커맨드 아이템 ({n}개)", { n: parts.length }), () => {
            const files: Record<string, Uint8Array> = {};
            for (const p of parts) files[`one_command_${mode}_part${p.index}.txt`] = strToU8(p.command);
            files["README.txt"] = strToU8(t("{name} ({mode}) - 파트 {n}개, 커맨드 블록 {b}개, 장치 {size}",
                { name: r.name, mode, n: parts.length, b: info.commandBlocksTotal, size: `${info.footprint.x}x${info.footprint.z}x${info.footprint.y}` }) + "\n" +
                t("파트 1을 임펄스 커맨드 블록에 붙여넣고 실행한 뒤, 같은 블록에 파트 2..N을 차례로 붙여넣어 실행하세요.") + "\n");
            download(`${r.name}_one_command_${mode}.zip`, zipSync(files), "application/zip");
        });
    }
    card.appendChild(dl);
    if (r.errors.length) {
        const e = document.createElement("div");
        e.className = "err";
        e.textContent = t("검증 오류 {n}개: {list}", { n: r.errors.length, list: r.errors.slice(0, 5).join(" / ") });
        card.appendChild(e);
    }
    return card;
}

// ---------------------------------------------------------------- language & static text
/** Translate the static page: [data-i18n] (inner HTML) and [data-i18n-tip] (tooltip), Korean source kept in data-ko. */
function translateStatic() {
    document.documentElement.lang = lang;
    document.title = t("사운드 인코더 for Minecraft");
    for (const el of document.querySelectorAll<HTMLElement>("[data-i18n]")) {
        el.dataset.ko ??= el.innerHTML.trim();
        el.innerHTML = t(el.dataset.ko);
    }
    for (const el of document.querySelectorAll<HTMLElement>("[data-i18n-tip]")) {
        el.dataset.koTip ??= el.dataset.tip ?? "";
        el.dataset.tip = t(el.dataset.koTip);
    }
    const gpu = $("gpu");
    gpu.textContent = { ok: t("WebGPU 사용 가능"), noadapter: t("WebGPU 어댑터 없음 · CPU로 계산"), unsupported: t("WebGPU 미지원 브라우저 · CPU로 계산"), checking: t("GPU 확인 중…") }[gpuState];
    const gh = $("github") as HTMLAnchorElement;
    gh.href = SITE.github; gh.title = t("GitHub 저장소");
    const credit = $("credit");
    credit.innerHTML = "";
    credit.append(t("제작: ") as string);
    const who = SITE.authorUrl ? Object.assign(document.createElement("a"), { href: SITE.authorUrl, target: "_blank", rel: "noopener" }) : document.createElement("span");
    who.textContent = SITE.author;
    credit.append(who);
}

function buildLangSwitch() {
    seg($("langsw"), [["ko", "한국어"], ["en", "English"]] as Choice<Lang>[], () => lang, (l) => {
        if (l === lang) return;
        setLang(l);
        applyLanguage();
    });
}

/** Redraw everything that shows text in the new language; clips, results and settings stay. */
function applyLanguage() {
    translateStatic();
    buildLangSwitch();
    buildOptions();
    refresh();
    buildStaticSegs();
    if (versions.length) fillVersions();
    renderClips();
    renderResults();
    void showCacheUsage();
}

function buildStaticSegs() {
    seg($("vfilter"), [[false, "정식"], [true, "스냅샷 포함"]] as Choice<boolean>[], () => showSnapshots,
        (v) => { showSnapshots = v; ls.set("mcsr-snap", v ? "1" : "0"); fillVersions(); });
    seg($("assetsrc"), [["cdn", "자동 다운로드 (mcmeta)"], ["zip", "zip 파일"]] as Choice<"cdn" | "zip">[], () => assetMode,
        (v) => { assetMode = v; $("ziprow").classList.toggle("hidden", v !== "zip"); versionChanged(); });
    applyTips();
}

// ---------------------------------------------------------------- init
async function init() {
    translateStatic();
    buildLangSwitch();
    buildOptions();
    ($("fnpath") as HTMLInputElement).value = opts.functionPath;
    refresh();
    buildStaticSegs();
    $("version").onchange = versionChanged;
    installTooltip();
    applyTips();
    $("zipfile").onchange = async () => {
        const f = ($("zipfile") as HTMLInputElement).files?.[0];
        if (!f) return;
        try {
            zipSource = await ZipSource.open(f);
            if (zipSource.version && versions.some((v) => v.id === zipSource!.version)) {
                if (versions.find((v) => v.id === zipSource!.version)!.type !== "release" && !showSnapshots) { showSnapshots = true; fillVersions(); }
                ($("version") as HTMLSelectElement).value = zipSource.version;
                versionChanged();
            }
        } catch (e) { alert(t("zip을 읽을 수 없습니다: {e}", { e: (e as Error).message })); zipSource = null; clearPicker("zipfile"); }
    };
    $("clearcache").onclick = async () => {
        if (!confirm(t("내려받은 사운드 에셋과 분석 캐시를 지울까요?"))) return;
        await clearAssetCache(); await kvClear(); prepared = null;
        await showCacheUsage();
    };
    const drop = $("drop"), inp = $("inputs") as HTMLInputElement;
    // a file dropped outside the drop zone (or on it while it is locked) must not navigate away
    for (const ev of ["dragover", "drop"]) window.addEventListener(ev, (e) => e.preventDefault());
    // zip pickers: a styled button (click or drop a file on it) in front of the hidden file input
    for (const btn of document.querySelectorAll<HTMLButtonElement>("button.filebtn")) {
        const input = $(btn.dataset.for!) as HTMLInputElement, name = btn.nextElementSibling as HTMLElement;
        btn.onclick = () => input.click();
        btn.ondragover = (e) => { e.preventDefault(); btn.classList.add("over"); };
        btn.ondragleave = () => btn.classList.remove("over");
        btn.ondrop = (e) => {
            e.preventDefault(); btn.classList.remove("over");
            const f = e.dataTransfer?.files?.[0];
            if (!f) return;
            const dt = new DataTransfer(); dt.items.add(f);
            input.files = dt.files;
            input.dispatchEvent(new Event("change"));
        };
        input.addEventListener("change", () => { name.textContent = input.files?.[0]?.name ?? ""; });
    }
    window.addEventListener("beforeunload", (e) => { if (abort) e.preventDefault(); });
    drop.onclick = () => inp.click();
    drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); inp.click(); } };
    inp.onchange = () => { if (inp.files) addFiles(inp.files); inp.value = ""; };
    drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
    drop.ondragleave = () => drop.classList.remove("over");
    drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); if (e.dataTransfer?.files) addFiles(e.dataTransfer.files); };
    $("mergezip").onchange = async () => {
        const f = ($("mergezip") as HTMLInputElement).files?.[0];
        if (!f) return;
        try { mergePack = { name: f.name, fs: PackFS.fromZip(new Uint8Array(await f.arrayBuffer())) }; }
        catch (e) { alert(t("데이터팩 zip을 읽을 수 없습니다: {e}", { e: (e as Error).message })); mergePack = null; clearPicker("mergezip"); }
    };
    $("clearmerge").onclick = () => { mergePack = null; clearPicker("mergezip"); };
    $("run").onclick = run;
    $("cancel").onclick = () => abort?.abort();

    const gpu = $("gpu");
    if ("gpu" in navigator) {
        const ad = await navigator.gpu.requestAdapter().catch(() => null);
        gpuState = ad ? "ok" : "noadapter";
    } else gpuState = "unsupported";
    gpu.className = gpuState === "ok" ? "badge ok" : "badge warn";
    translateStatic();
    await showCacheUsage();
    if (new URLSearchParams(location.search).has("selftest")) {
        const { selftest } = await import("./selftest");
        await selftest(log);
    }
    try {
        versions = await fetchVersions();
        fillVersions();
    } catch (e) {
        log(`[error] ${t("버전 목록을 불러올 수 없습니다: {e}", { e: (e as Error).message })}`);
    }
}

init();
