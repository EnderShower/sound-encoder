## ⚠️이 리포지토리는 바이브 코딩 되었으며 사람에 의해 리뷰되지 않았습니다.

---

# 사운드 인코더 for Minecraft (웹 / WebGPU)

입력 오디오를 마인크래프트 사운드 이벤트(`playsound` / `stopsound`, 20 TPS)의 조합으로 재구성해 데이터팩(zip)과 원커맨드 장치로 만듭니다.
서버 없이 모든 계산이 브라우저에서 실행됩니다.

## 사운드 에셋

* **자동 다운로드(기본)**: 선택한 버전의 `misode/mcmeta` `<버전>-assets` 브랜치에서 `sounds.json` 과 필요한 `.ogg` 만
  raw.githubusercontent.com(실패/제한 시 jsDelivr)으로 받아 브라우저 Cache Storage 에 저장합니다.
  GitHub 의 zip 아카이브(codeload)는 CORS 가 막혀 있어 브라우저에서 직접 받을 수 없기 때문입니다.
  랜덤 사운드를 제외하면(기본) 약 280개 · 6MB, 포함하면 비교용으로 약 4,800개 · 80MB 를 처음 한 번 받습니다.
* **zip 파일**: github.com/misode/mcmeta 에서 받은 `mcmeta-<버전>-assets.zip` 을 선택하면 zip 의 중앙 디렉터리만 읽고
  필요한 항목만 꺼냅니다(전체를 메모리에 올리지 않음).
* 버전 목록은 `misode/mcmeta` `summary` 브랜치의 `versions/data.json` 에서 가져오며, 데이터팩 포맷 번호도 여기서 정합니다.
  생성되는 명령은 26.3 문법(블록 상태 `id`, snake_case 게임 규칙 등)이라 이전 버전에서는 동작하지 않을 수 있습니다.

## 데이터팩 사용법

공개 API는 함수 태그로만 노출되므로 `/function #<함수 경로>` 자동완성에 짧은 목록만 나옵니다 (내부 구현은 `#<함수 경로>internal/` 와 일반 함수).
`<함수 경로>`는 옵션의 함수 경로입니다: 기본 `soundencoder:`, 다른 데이터팩 안에 넣을 때는 `my_datapack:soundencoder/` 처럼 `네임스페이스:폴더/`.

| 태그 | 동작 |
|---|---|
| `#<함수 경로>clips/<클립>/play` | 모든 플레이어의 귀 위치에서 재생 |
| `#<함수 경로>clips/<클립>/stop` | 그 클립의 전역 재생과 아이템 재생을 모두 정지 |
| `#<함수 경로>clips/<클립>/give_item` | 우클릭한 자리에서 재생하는 당근 낚싯대 |
| `#<함수 경로>clips/<클립>/give_machine` | 원커맨드 장치 부품 전부 (장치 지급 단위 = 전부) |
| `#<함수 경로>clips/<클립>/give_machine/next` · `/reset` | 다음 n개 (인벤토리 36 · 핫바 9 · 직접 설정), 끝나면 처음부터 · 처음으로 |
| `#<함수 경로>clips/<클립>/build_machine` | 실행 위치에 장치를 바로 설치 |
| `#<함수 경로>stop_all` | 팩의 모든 클립 정지 |

원커맨드 방식이 "둘 다"면 `give_machine/global`, `give_machine/item` (+ `/next`, `/reset`), `build_machine/global`, `build_machine/item` 도 생깁니다.