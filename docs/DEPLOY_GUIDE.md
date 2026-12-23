# BandPass 200D Android PWA 배포·사용 가이드

`QQQ 200D SMA (100-105-112-117) / Daily + 20% Deadband` 전략 전용 모바일 웹앱(PWA)입니다.  
**기존 PC용 `QQQ/BRK.B V2` 계기판과 완전히 분리**되어 있으며, 현금 자산은 **외화수시RP (USD)** 기준으로 기록합니다.

---

## 1. GitHub Pages 배포 (최초 1회, 5분)

1. GitHub에 저장소(예: `stock-bisang6`)를 생성하고 이 프로젝트 전체를 `main` 브랜치에 push합니다.
   - `docs/index.html`, `docs/app.js`, `docs/styles.css`, `docs/sw.js`, `docs/manifest.webmanifest`, `docs/icon-*.png`, `docs/data/signal.json`
   - `bandpass_pwa_build.py`, `disparity_softmax.py`
   - `.github/workflows/bandpass_pages.yml`
2. **프라이버시 안심**: GitHub에는 **공개 시세·이격도 데이터(`docs/data/signal.json`)**만 올라갑니다. 내 매매일지·외화수시RP 잔고는 안드로이드 브라우저 내부(`localStorage`)에만 저장됩니다.
3. GitHub 저장소 → **Settings → Pages → Build and deployment → Source**를 **`GitHub Actions`**로 변경합니다.
4. **Actions** 탭 → `Build and Deploy BandPass 200D PWA` → **`Run workflow`**로 첫 배포를 실행합니다.
5. 완료 후 표시되는 `https://<아이디>.github.io/<저장소명>/` 주소로 접속합니다.

> 이후에는 매일 미국 장 마감 직후(**화~토 오전 06:45 KST**, 서머타임/동절기 자동 대응) GitHub Actions가 자동으로 `QQQ`/`TQQQ` 종가를 수집해 `signal.json`을 갱신·배포합니다.

---

## 2. 안드로이드 홈 화면에 앱처럼 설치

1. 안드로이드 **Chrome**에서 배포된 `https://<아이디>.github.io/<저장소명>/` 주소를 엽니다.
2. 우측 상단 메뉴(**⋮**) → **홈 화면에 추가** (또는 **앱 설치**)를 누릅니다.
3. 홈 화면에 **BandPass 200D** 아이콘이 생성되며, 일반 앱처럼 전체 화면으로 실행됩니다.
4. 오프라인 상태에서도 이전에 받아 둔 최신 신호와 내 매매일지를 조회·기록할 수 있습니다.

---

## 3. (선택) 매일 아침 텔레그램 알림 설정

평소에는 앱을 매일 열지 않아도, 아침마다 장 마감 신호를 푸시로 받을 수 있습니다.

1. 텔레그램에서 `@BotFather`에게 `/newbot`으로 봇 생성 → **`TELEGRAM_BOT_TOKEN`** 발급
2. 생성한 봇에게 아무 메시지나 1번 보낸 뒤, `https://api.telegram.org/bot<TOKEN>/getUpdates`에서 **`chat.id`** 확인 → **`TELEGRAM_CHAT_ID`**
3. GitHub 저장소 → **Settings → Secrets and variables → Actions**에서 등록:
   - **Secrets**: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`
   - **Variables** (선택): `PWA_URL` = 배포된 GitHub Pages 주소

> 미국 휴장일·주말에는 `--only-if-today` 옵션으로 중복 알림이 자동 생략됩니다.

---

## 4. 실거래 일일 사용 루틴 (외화수시RP 기준)

1. **최초 1회**: 하단 **매매일지 → 초기 잔고** 탭에서 현재 보유 중인 `TQQQ` 주수·평균단가·외화수시RP(USD) 잔고를 입력합니다.
2. **매일 아침 신호 확인**: **신호** 탭에서 자동으로 계산된 `Daily + 20% Deadband` 판정을 확인합니다.
   - `전량 매도 (0% 경계)`: 이격도 `≤ 100` 또는 `≥ 117` → 데드밴드 무관 전량 매도 → 외화수시RP 전환
   - `전량 매수 (100% 경계)`: 이격도 `105 ~ 112` → 데드밴드 무관 전량 매수
   - `비중 확대/축소`: `100~105` / `112~117` 구간에서 `|목표% - 현재%| ≥ 20%p`일 때만 실행
   - `관망 (HOLD)`: 데드밴드 이내 → 매매 없음
3. **체결 후 기록**: 증권사 앱에서 실제 주문이 체결되면 **`체결 내역 기록하기 →`** 버튼을 눌러 확정된 **수량·단가·수수료**를 직접 입력합니다.
4. **RP 이자 / 입출금**: 외화수시RP 이자나 추가 원화 환전·입금은 **매매일지 → 외화RP** (`입금` / `RP이자` / `출금`)로 기록하면 잔고와 비중이 자동 반영됩니다.
5. **백업 습관**: 매매일지는 기기 내 저장이므로, **설정 → JSON 백업**을 주기적으로 저장해 두면 기기 변경 시 바로 복원할 수 있습니다.
