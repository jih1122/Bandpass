# QQQ · BRK.B V2 (Core 50% + 레짐 게이트 역추세 50%) 신호 계기판

27년 장기 스트레스 테스트(닷컴 버블·GFC·코로나·인플레이션 하락장)와 6개 교차 페어 Placebo 검증을 거쳐 개선된 **V2 확정 전략**의 일별 시세를 자동 수집·캐싱하고, **목표 비중 · `MA50/200` 이격률 · 3년 Robust Z-Score · 데드크로스 레짐**을 한 화면에 보여주는 Python 도구입니다.

외부 패키지 설치 없이 Python 표준 라이브러리만으로 동작하며, 생성된 HTML 계기판 역시 외부 CDN 없이 오프라인에서 바로 열립니다.

## 원클릭 실행

프로젝트 폴더의 **[run_dashboard.bat](run_dashboard.bat)** 를 더블클릭하면 최신 시세 수집 → V2 신호·목표 비중 계산 → `output/signal_dashboard.html` 생성 → 기본 브라우저 자동 열기가 한 번에 실행됩니다.

```powershell
# 기본 V2 신호 계기판 생성 및 브라우저 열기
py signal_dashboard.py --refresh

# 오프라인 캐시만으로 계기판 생성 (브라우저 열기 생략)
py signal_dashboard.py --offline --no-open

# 기존 터미널 표 출력 (Softmax 비중)
py disparity_softmax.py --tickers QQQ BRK.B --refresh

# 단위 테스트 실행
py -m unittest discover -s tests -v
```

## 확정 전략 규칙: V2 (Core-Satellite Regime-Gated Contrarian)

추가 지표 없이 기존 **`MA50`, `MA200`, 이격률(`(MA50 - MA200) / MA200`), 최근 3년 Robust Z-Score**만으로 구성됩니다.

1. **영구 코어(50%)**: `QQQ 25% + BRK.B 25%` (가능하면 건드리지 않고 장기 보유해 과세 이연·`BRK.B` 단일 기업 집중 완화)
2. **전술 슬리브(50%)** — 전일(`t-1`) 종가 기준:
   - **골든/데드크로스 레짐 게이트 (`±1.0%` 이격률 버퍼)**:
     - `이격률 < -1.0%` → **데드크로스(하락) 레짐**
     - `이격률 > +1.0%` → **상승 레짐 복귀**
   - **양쪽 모두 상승 레짐**: `argmin(Z_QQQ, Z_BRK.B)`에 전술 50% 배정 (단, 기존 보유 대비 `δ = 0.30` 이상 낮을 때만 교체) → **최종 `75% / 25%`**
   - **한쪽만 데드크로스**: 떨어지는 칼날 방지를 위해 **건강한 종목**에 전술 50% 배정 → **최종 `75% / 25%`**
   - **양쪽 모두 데드크로스(시스템 위기)**: 전술 50%를 **`BIL`**(1~3개월 미국 국채 ETF)로 대피 → **최종 `25% QQQ / 25% BRK.B / 50% BIL`**
3. **참고 지표**: `min(Robust Z) ∈ [+0.5, +1.0]` 구간은 기계적 매도가 아닌 **시장 과열 경고등**으로 표시

## 27년 스트레스 테스트 핵심 요약 (`2000-03 ~ 2026-12`, 5일 평균, 수수료 각 `0.07%`, 기준 `Spliced BIL`)

| 전략 | Pre-2013 OOS (CAGR/MDD/Shp) | Post-2013 (CAGR/MDD/Shp) | Full 27Y CAGR | Full MDD | Sharpe | Calmar | 세후 CAGR(22%) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **V2 (코어 리밸런싱)** | 5.8% / -38.4% / 0.29 | 16.7% / -28.9% / 0.86 | **10.94%** | **-38.4%** | **0.554** | **0.285** | 8.85% |
| **V2 (코어 미매도 분리)** | — | 16.5% / -29.2% / 0.83 | 10.44% | -40.5% | 0.532 | 0.258 | 8.76% |
| `B0` (기존 100/0 `argmin`) | 0.8% / -78.2% / 0.10 | 21.1% / -30.5% / 0.95 | 10.13% | -78.2% | 0.435 | 0.129 | 7.05% |
| `EQ(Q+B)` 월별 50/50 | 5.8% / -51.2% / 0.28 | 16.2% / -28.6% / 0.84 | 10.67% | -51.2% | 0.513 | 0.209 | **9.41%** |

- **6/6 Placebo 일반화 검증 통과**: 독립 6개 미국 ETF 페어(`QQQ/BRK.B`, `IWF/IWD`, `VUG/VTV`, `QQQ/VTV`, `QQQ/XLP`, `SPY/IWM`) **전체**에서 `EQ-50/50` 대비 **Sharpe·MDD·Calmar 동시 우위**
- **실전 계좌 팁**: 일반 과세 계좌에서는 한국 해외주식 양도세(22%)의 과세 이연 효과 때문에 `EQ`/단순 보유가 세후 CAGR에서 유리합니다. V2 전술 슬리브는 **ISA·연금저축·IRP 등 절세 계좌**에서 운용하거나, `-50%` 이상 낙폭 방어를 최우선으로 할 때 적합합니다.

## 주요 파일

| 파일 | 역할 |
| --- | --- |
| `run_dashboard.bat` | 원클릭 실행 배치 파일 (수집 → 계산 → 브라우저 열기, ASCII+CRLF) |
| `signal_dashboard.py` | V2 확정 전략 통합 신호 계기판 생성기 |
| `disparity_softmax.py` | 시세 자동 수집·캐싱 및 Robust Z-Score / Softmax 계산 엔진 |
| `research/` | 27년 장기 스트레스 테스트(`fetch_stress_data.py`, `audit_and_stress_test.py`, `evaluate_improvements.py`, `verify_v2.py`) |
| `output/signal_dashboard.html` | 생성된 인터랙티브 V2 계기판 HTML |

## 별도 도구: BandPass 200D (`100-105-112-117`) 안드로이드 PWA

기존 PC용 V2 계기판과 분리된 **`QQQ 200D SMA → TQQQ + 외화수시RP (USD)`** 전용 모바일 웹앱(GitHub Actions + GitHub Pages 자동 갱신, 수동 매매일지·한국 양도세 22% 트래커 포함)입니다.

- 신호/아이콘 생성기: [bandpass_pwa_build.py](bandpass_pwa_build.py)
- PWA 앱 파일: [docs/index.html](docs/index.html) (`docs/`)
- 배포·설치·텔레그램 알림 가이드: [docs/DEPLOY_GUIDE.md](docs/DEPLOY_GUIDE.md)
- 자동 갱신 워크플로: [.github/workflows/bandpass_pages.yml](.github/workflows/bandpass_pages.yml)

```powershell
# 로컬에서 BandPass 신호 JSON 및 PNG 아이콘 갱신
py bandpass_pwa_build.py --refresh --out-dir docs --ensure-icons
```

## 별도 도구: Ratchet 15-30/30 (`10% DB`) 안드로이드 PWA

BandPass 200D PWA와 완전히 분리된 **`QQQ -15%~-30% 위로 볼록 라쳇 손절(1-u², 추매 금지) + 30주 신고가 재진입 · 감축 10% DB`** 전용 독립 모바일 앱(`TQQQ`/`QLD` 선택 + `외화수시RP`)입니다.

- 신호/아이콘 생성기: [ratchet_pwa_build.py](ratchet_pwa_build.py)
- 독립 PWA 앱 파일: [docs/ratchet/index.html](docs/ratchet/index.html) (`docs/ratchet/`)
- 배포·설치 가이드: [docs/ratchet/DEPLOY_GUIDE.md](docs/ratchet/DEPLOY_GUIDE.md)

```powershell
# 로컬에서 Ratchet 신호 JSON 및 PNG 아이콘 갱신
py ratchet_pwa_build.py --refresh --out-dir docs/ratchet --ensure-icons
```
