// Hover help for every option: row labels get the option's description, buttons
// the meaning of that choice.  Shown in one floating tooltip (data-tip).  Keys and
// texts are Korean source text (labels and buttons keep it in data-ko), shown via t().
import { t } from "./i18n";

type Tips = Record<string, { "": string } & Record<string, string>>;

const CUSTOM = "목록에 없는 값을 직접 입력합니다. 입력칸에 쓰고 Enter 또는 '적용'.";

export const TIPS: Tips = {
    "버전": { "": "사운드를 가져올 마인크래프트 버전. 데이터팩 포맷 번호도 이 버전 기준으로 정해집니다.", "정식": "정식 출시 버전만 목록에 표시", "스냅샷 포함": "스냅샷·프리릴리스도 목록에 표시" },
    "에셋": { "": "사운드 파일(ogg)과 sounds.json을 어디서 가져올지.", "자동 다운로드 (mcmeta)": "misode/mcmeta의 <버전>-assets 브랜치에서 필요한 파일만 받아 브라우저에 캐시합니다.", "zip 파일": "github.com/misode/mcmeta에서 직접 받은 mcmeta-<버전>-assets.zip을 사용합니다 (인터넷 다운로드 없음)." },
    "mcmeta zip": { "": "mcmeta-<버전>-assets.zip 파일. 필요한 항목만 읽으므로 전체를 메모리에 올리지 않습니다." },
    "출력 형식": {
        "": "변환 결과로 무엇을 만들지.",
        "데이터팩": "함수 파일로 된 데이터팩 zip. /function으로 재생하거나 당근 낚싯대 아이템으로 그 자리에서 재생합니다.",
        "원커맨드": "임펄스 커맨드 블록에 붙여넣으면 재생 장치를 짓는 명령(txt). 데이터팩 없이 동작합니다.",
        "데이터팩 + 원커맨드": "둘 다 만들고, 데이터팩 안에 원커맨드 장치를 주는 give_machine / 짓는 build_machine 함수도 넣습니다.",
        "사운드 목록": "사운드마다 시작·끝 시간(초)과 이벤트 이름만 담은 CSV/JSON. 명령 문법과 무관해 어떤 버전에서도 쓸 수 있습니다.",
    },
    "원커맨드 방식": {
        "": "원커맨드 장치가 소리를 내는 방식.",
        "전역 (버튼)": "시작 버튼을 누르면 모든 플레이어의 귀 위치에서 재생 (거리 감쇠 없음).",
        "아이템 (당근 낚싯대)": "custom_data {audio_player:\"클립\"} 당근 낚싯대를 우클릭한 자리에서 재생 (약 16블록까지 들림).",
        "둘 다": "두 종류의 장치를 모두 만듭니다.",
    },
    "장치 설치 방식": {
        "": "데이터팩 + 원커맨드에서 give_machine으로 받은 장치 부품(커맨드 블록)을 어떻게 설치할지.",
        "직접 설치": "부품 1을 놓은 뒤 나머지 부품도 하나씩 직접 놓습니다 (장치 영역 밖, 순서 무관).",
        "드롭 설치": "부품 1이 장치 서쪽에 임시 인스톨러를 만듭니다. 나머지 부품은 인스톨러의 커맨드 블록 쪽으로 던지면(Q) 설치되고, 여러 개를 한꺼번에 던지면 옆 칸들에서 동시에 설치합니다. 마지막 부품이 설치되면 인스톨러는 스스로 사라집니다.",
    },
    "장치 지급 단위": {
        "": "데이터팩 + 원커맨드에서 #<함수 경로>clips/<클립>/give_machine 이 장치 부품(커맨드 블록)을 몇 개씩 줄지.",
        "전부": "give_machine 한 번에 모든 부품을 줍니다. 긴 클립은 인벤토리가 넘쳐 바닥에 떨어질 수 있습니다.",
        "인벤토리 (36)": "give_machine/next 를 부를 때마다 다음 36개 (인벤토리 한 칸 가득). give_machine/reset 으로 처음부터.",
        "핫바 (9)": "give_machine/next 를 부를 때마다 다음 9개 (핫바 한 줄). give_machine/reset 으로 처음부터.",
    },
    "사운드 카테고리": {
        "": "playsound / stopsound의 사운드 카테고리. 플레이어의 해당 음량 슬라이더를 따릅니다.",
        "자동": "같은 팩의 다른 클립이 쓰지 않는 카테고리를 자동 배정. 한 클립의 stopsound가 다른 클립 소리를 끊지 않습니다 (최대 8개).",
    },
    "품질 프리셋": {
        "": "후보 수 · 정밀 평가 · 라운드 · 교체 패스를 한 번에 정하는 묶음.",
        "빠름": "128 / 6 / 1 / 0 — 긴 클립용. 품질은 조금 떨어집니다.",
        "기본": "256 / 10 / 2 / 1",
        "고품질": "512 / 16 / 3 / 2 — 오래 걸립니다.",
        "사용자 지정": "고급 옵션에서 값을 따로 바꾼 상태",
    },
    "피치 단계": {
        "": "playsound 피치(0.5~2.0)를 후보로 몇 단계 쓸지. 피치를 바꾸면 재생 속도도 함께 바뀝니다. 많을수록 맞는 소리를 찾기 쉽지만 느려집니다.",
        "끔": "원래 피치만 (가장 빠름, 품질 낮음)",
        "온음": "2반음 간격 13단계",
        "반음": "1반음 간격 25단계",
    },
    "랜덤 사운드": {
        "": "재생할 때마다 여러 변형 중 하나가 무작위로 나오는 이벤트를 쓸지. 명령으로 변형을 고를 수 없어 변형끼리 이 값보다 비슷할 때만 씁니다. 켜면 비교용으로 처음 한 번 약 80MB를 받고 변형끼리 비교합니다 (결과는 브라우저에 저장되어 다음부터 생략).",
        "제외": "랜덤 이벤트를 쓰지 않음 (다운로드 약 6MB)",
        "엄격": "거의 똑같은 변형만 (0.03)",
        "보통": "0.06",
        "느슨": "0.12 — 재생할 때마다 결과가 조금씩 달라질 수 있습니다.",
    },
    "TPS": {
        "": "재생할 월드의 초당 틱 수(기본 20). 사운드 시작·정지 시점이 1/TPS초 간격으로 맞춰집니다. 20이 아니면 재생 전에 /tick rate <값> 으로 월드를 맞춰야 하고, 높을수록 변환이 오래 걸립니다. 한 틱이 정확히 44100/TPS 샘플이어야 해서 44100의 약수만 됩니다 (40은 안 됨).",
        "20 (기본)": "마인크래프트 기본 속도. /tick rate 를 바꿀 필요가 없습니다.",
    },
    "동시 재생": { "": "동시에 재생할 수 있는 사운드의 최대 개수. 게임의 다른 소리와 약 247개 채널을 나눠 쓰므로 너무 크면 소리가 빠질 수 있습니다." },
    "후보 포함": {
        "": "기본으로 빼 두는 사운드를 후보에 넣을지.",
        "스테레오": "스테레오 사운드 포함. 게임에서 위치·거리감 없이 들리므로 아이템(위치) 재생에서는 비추천.",
        "음악·음반": "music.* / music_disc.* 이벤트 포함",
        "스트리밍": "stream:true 사운드 포함. 디스크에서 읽으며 재생해 시작 타이밍이 부정확할 수 있습니다.",
        "볼륨 부스트": "sounds.json 음량이 1보다 작은 사운드에 명령 음량 1 초과를 허용해 원래 크기까지 키웁니다.",
    },
    "틱당 재생 수": { "": "한 틱(1/20초)에 새로 시작할 수 있는 사운드 수." },
    "틱 분석 조각": { "": "한 틱을 몇 조각으로 나눠 FFT 분석할지. 클수록 틱 안의 시간 변화까지 맞추지만 느립니다. 조각이 틱 경계에 맞아야 해서 2205(=1틱의 샘플 수)의 약수만 가능합니다." },
    "주파수 대역": { "": "주파수를 몇 개 대역(mel)으로 묶어 비교할지. 클수록 음색을 세밀하게 비교합니다." },
    "평가 구간": { "": "새 사운드 후보를 처음 몇 틱으로 평가해 거를지. 최종 결정은 사운드 전체 길이로 다시 평가합니다." },
    "후보 수": { "": "틱마다 정밀하게 점수를 매길 후보 수 (사운드 × 피치 수천 개 중 사전 필터로 고름). 클수록 느리지만 좋은 조합을 놓치지 않습니다." },
    "정밀 평가": { "": "후보 중 상위 몇 개를 사운드 전체 길이 · 세밀한 음량 · 정지 시점까지 따져 다시 평가할지." },
    "라운드": { "": "'사운드 추가 → 정지 위치 → 음량 조정'을 몇 번 반복할지." },
    "교체 패스": { "": "이미 고른 사운드를 하나씩 빼고 다른 사운드·피치로 바꿔 보는 단계를 몇 번 할지. 사운드가 많으면 오래 걸립니다." },
    "긴 사운드 제외": { "": "이보다 긴 사운드는 후보에서 뺍니다 (효과에 비해 계산이 무거움)." },
    "넘침 벌점": { "": "원본에 없는 소리를 내는 오차를, 빠진 소리 오차보다 몇 배 무겁게 볼지. 1이면 같은 무게, 1보다 작으면 빠진 소리를 더 무겁게 봅니다. 크면 조심스럽게(작고 깔끔하게), 작으면 더 많이 채웁니다. 0보다 커야 합니다." },
    "재생 비용": { "": "사운드 하나를 추가할 때마다 주는 벌점 (정지 비용 기본값 = 1 단위, 기본 2). 크면 사운드·명령 수가 줄어듭니다." },
    "정지 비용": { "": "stopsound 하나에 주는 벌점 (1 = 클립 평균 에너지의 0.001배, 기본 1). 크면 정지 명령을 덜 씁니다." },
    "입력 정규화": { "": "입력 오디오의 최대 진폭을 이 값으로 맞춥니다. 0이면 원래 크기 그대로." },
    "난수 시드": { "": "음량 조정 순서와 미리듣기의 랜덤 변형 선택에 쓰는 난수. 바꾸면 결과가 조금 달라집니다." },
    "아이템 쿨다운": { "": "같은 플레이어가 아이템을 다시 쓸 수 있을 때까지의 대기 시간 (실수로 두 번 눌림 방지)." },
    "아이템 재사용": {
        "": "재생 중에 같은 사람이 아이템을 다시 쓸 때의 동작.",
        "재시작": "이전 재생을 멈추고 새로 시작",
        "겹쳐 재생": "이전 재생을 두고 하나 더 재생",
    },
    "계산 장치": {
        "": "후보 점수 계산을 어디서 할지 (재구성 계획 단계).",
        "WebGPU": "그래픽카드로 계산. 사용할 수 없으면 자동으로 CPU를 씁니다.",
        "CPU": "자바스크립트로 계산 (느림, 모든 브라우저에서 동작)",
    },
    "함수 경로": { "": "데이터팩 함수가 들어갈 '네임스페이스:폴더/'. soundencoder: 이면 /function #soundencoder:clips/<클립>/play, my_datapack:soundencoder/ 이면 /function #my_datapack:soundencoder/clips/<클립>/play (a-z 0-9 _ . - 만)" },
    "기존 데이터팩에 병합": { "": "이전에 받은 데이터팩 zip을 고르면 그 안에 새 클립을 추가한 zip을 만듭니다. 기존 클립은 그대로 남습니다." },
};

/** Attach data-tip to every option label and button (call after the controls exist and after repaints). */
export function applyTips(root: ParentNode = document) {
    for (const row of root.querySelectorAll<HTMLElement>(".opt, .row")) {
        const label = row.querySelector<HTMLElement>(":scope > label");
        const tips = label && TIPS[label.dataset.ko ?? label.textContent!.trim()];
        if (!tips || !label) continue;
        label.setAttribute("data-tip", t(tips[""]));
        label.setAttribute("aria-description", t(tips[""]));
        label.classList.add("has-tip");
        for (const b of row.querySelectorAll<HTMLButtonElement>("button")) {
            const key = b.dataset.ko ?? b.textContent!.trim();
            const tip = b.dataset.custom ? CUSTOM : tips[key] ?? (b.closest(".custom") ? "" : tips[""]);
            // aria-description: the same text for screen readers (the floating tooltip is visual only)
            if (tip) { b.setAttribute("data-tip", t(tip)); b.setAttribute("aria-description", t(tip)); }
            else { b.removeAttribute("data-tip"); b.removeAttribute("aria-description"); }
        }
    }
}

/** One floating tooltip that follows the pointer over [data-tip] elements. */
export function installTooltip() {
    const tip = document.createElement("div");
    tip.className = "tooltip";
    document.body.appendChild(tip);
    let cur: Element | null = null;
    const place = (x: number, y: number) => {
        const r = tip.getBoundingClientRect();
        let left = x + 14, top = y + 16;
        if (left + r.width > innerWidth - 8) left = Math.max(8, innerWidth - r.width - 8);
        if (top + r.height > innerHeight - 8) top = y - r.height - 12;
        tip.style.left = `${left}px`; tip.style.top = `${top}px`;
    };
    document.addEventListener("pointerover", (e) => {
        const el = (e.target as Element).closest?.("[data-tip]");
        if (el === cur) return;
        cur = el;
        if (!el) { tip.classList.remove("show"); return; }
        tip.textContent = el.getAttribute("data-tip");
        tip.classList.add("show");
        place(e.clientX, e.clientY);
    });
    document.addEventListener("pointermove", (e) => { if (cur) place(e.clientX, e.clientY); });
    // touch / pen: a tap shows the tip for a few seconds (there is no hover)
    let hideTimer = 0;
    document.addEventListener("pointerdown", (e) => {
        clearTimeout(hideTimer);
        const el = e.pointerType === "mouse" ? null : (e.target as Element).closest?.("[data-tip]");
        cur = null;
        if (!el) { tip.classList.remove("show"); return; }
        tip.textContent = el.getAttribute("data-tip");
        tip.classList.add("show");
        place(e.clientX, e.clientY);
        hideTimer = window.setTimeout(() => tip.classList.remove("show"), 4000);
    });
    // keyboard: show the tip of the focused control under it
    document.addEventListener("focusin", (e) => {
        const el = (e.target as Element).closest?.("[data-tip]");
        cur = el;
        if (!el || !(e.target as Element).matches(":focus-visible")) { tip.classList.remove("show"); return; }
        tip.textContent = el.getAttribute("data-tip");
        tip.classList.add("show");
        const r = el.getBoundingClientRect();
        place(r.left, r.bottom);
    });
    document.addEventListener("focusout", () => { tip.classList.remove("show"); cur = null; });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") { tip.classList.remove("show"); cur = null; } });
}
