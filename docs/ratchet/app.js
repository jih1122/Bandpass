/* Ratchet 15-30/30 (10% DB) standalone Android PWA — pure vanilla ES6 */
(function (root) {
  "use strict";

  const STORAGE_KEY_ENTRIES = "ratchet1530_entries_v1";
  const STORAGE_KEY_SETTINGS = "ratchet1530_settings_v1";
  const STORAGE_KEY_OVERRIDE = "ratchet1530_override_v1";
  const SIGNAL_URL = "./data/signal.json";
  const EPS = 1e-8;

  const DEFAULT_SETTINGS = {
    execTicker: "TQQQ",
    trimDeadbandPct: 10,
    feeRatePct: 0.07,
    fxKrw: 1400,
    deductionKrw: 2500000,
  };

  const DEFAULT_OVERRIDE = {
    enabled: false,
    peakPrice: null,
    floorWeightPct: null,
  };

  /* ---------------- Pure strategy & ledger math (unit-testable) ---------------- */

  function computeConcaveWeight(ddPct, d0 = 15, d1 = 30, power = 2) {
    const dd = Math.abs(Number(ddPct) || 0);
    if (dd <= d0) return 100;
    if (dd >= d1) return 0;
    const u = (dd - d0) / (d1 - d0);
    return Math.max(0, Math.min(100, (1 - Math.pow(u, power)) * 100));
  }

  function compareEntries(a, b) {
    if (a.date !== b.date) return a.date < b.date ? -1 : 1;
    const rank = (e) => (e.type === "init" ? 0 : e.type === "cash" ? 1 : 2);
    const ra = rank(a);
    const rb = rank(b);
    if (ra !== rb) return ra - rb;
    return (a.createdAt || 0) - (b.createdAt || 0);
  }

  function replayLedger(entries) {
    const sorted = (entries || []).slice().sort(compareEntries);
    let shares = 0;
    let avgCost = 0;
    let cashUsd = 0;
    let totalInterestUsd = 0;
    let totalFeesUsd = 0;
    const realizedByYear = {};
    const enriched = [];

    for (const raw of sorted) {
      const e = Object.assign({}, raw);
      const year = String(e.date || "").slice(0, 4) || "0000";
      let realizedPnl = null;
      let warning = null;

      if (e.type === "init") {
        shares = Math.max(0, Number(e.shares) || 0);
        avgCost = shares > EPS ? Math.max(0, Number(e.avgCost) || 0) : 0;
        cashUsd = Math.max(0, Number(e.cashUsd) || 0);
      } else if (e.type === "cash") {
        const amt = Math.max(0, Number(e.amount) || 0);
        if (e.subtype === "withdraw") {
          if (amt > cashUsd + 1e-6) warning = "출금액이 외화수시RP 잔고를 초과합니다.";
          cashUsd -= amt;
        } else {
          cashUsd += amt;
          if (e.subtype === "interest") totalInterestUsd += amt;
        }
      } else if (e.type === "buy") {
        const sh = Math.max(0, Number(e.shares) || 0);
        const px = Math.max(0, Number(e.price) || 0);
        const fee = Math.max(0, Number(e.fee) || 0);
        const totalCost = sh * px + fee;
        if (totalCost > cashUsd + 1e-4) warning = "매수 금액이 현재 외화수시RP 잔고를 초과합니다.";
        const prevBasis = shares * avgCost;
        const newShares = shares + sh;
        avgCost = newShares > EPS ? (prevBasis + totalCost) / newShares : 0;
        shares = newShares;
        cashUsd -= totalCost;
        totalFeesUsd += fee;
      } else if (e.type === "sell") {
        const shRaw = Math.max(0, Number(e.shares) || 0);
        const px = Math.max(0, Number(e.price) || 0);
        const fee = Math.max(0, Number(e.fee) || 0);
        let sh = shRaw;
        if (sh > shares + EPS) {
          warning = "매도 수량이 보유 수량을 초과합니다.";
          sh = shares;
        }
        const proceedsNet = sh * px - fee;
        realizedPnl = proceedsNet - sh * avgCost;
        shares -= sh;
        if (shares < EPS) {
          shares = 0;
          avgCost = 0;
        }
        cashUsd += proceedsNet;
        totalFeesUsd += fee;
        realizedByYear[year] = (realizedByYear[year] || 0) + realizedPnl;
      }

      if (Math.abs(cashUsd) < 1e-6) cashUsd = 0;

      enriched.push(
        Object.assign({}, e, {
          realizedPnl,
          afterShares: shares,
          afterAvgCost: avgCost,
          afterCashUsd: cashUsd,
          warning,
        })
      );
    }

    return {
      shares,
      avgCost,
      cashUsd,
      totalInterestUsd,
      totalFeesUsd,
      realizedByYear,
      enriched,
    };
  }

  function evaluateRatchetAction({
    shares,
    cashUsd,
    execPrice,
    execTicker = "TQQQ",
    ratchetWeightPct,
    curveWeightPct,
    isReentryToday = false,
    breakoutPrice = 0,
    breakoutPctDiff = 0,
    trimDeadbandPct = 10,
    feeRatePct = 0.07,
    depositUsd = 0,
  }) {
    const sh = Math.max(0, Number(shares) || 0);
    const cash = Number(cashUsd) || 0;
    const dep = Math.max(0, Number(depositUsd) || 0);
    const px = Math.max(0, Number(execPrice) || 0);
    const rW = Math.max(0, Math.min(100, Number(ratchetWeightPct) || 0));
    const db = Math.max(0, Number(trimDeadbandPct) || 0);
    const feeRate = Math.max(0, Number(feeRatePct) || 0) / 100;

    const effCash = cash + dep;
    const execVal = sh * px;
    const totalVal = execVal + effCash;

    if (px <= 0 || totalVal <= 1e-6) {
      return {
        code: "NO_HOLDINGS",
        label: "보유 잔고 없음",
        tone: "hold",
        reason: "매매일지 탭에서 초기 잔고 또는 외화수시RP 입금을 입력하면 자동 판정됩니다.",
        wCur: 0,
        ratchetW: rW,
        trimGap: 0,
        tradeSide: null,
        tradeUsd: 0,
        estFeeUsd: 0,
        estSharesExact: 0,
        estSharesInt: 0,
        cashDeltaUsd: 0,
        totalVal: 0,
        execVal: 0,
        effCash: 0,
      };
    }

    const wCur = (execVal / totalVal) * 100;
    const trimGap = wCur - rW; // positive means overweight -> candidate to trim

    let code = "HOLD_FULL";
    let label = "관망 (100% 보유 유지)";
    let tone = "hold";
    let reason = `현재 ${execTicker} 비중이 ${wCur.toFixed(1)}%로 정상 보유 구간입니다.`;
    let tradeSide = null;

    if (rW >= 99.999) {
      if (wCur < 99.5 && effCash > px * 0.01) {
        code = "BUY_FULL";
        label = isReentryToday ? "전량 매수 (30주 재진입)" : "전량 매수 (100% 풀투자)";
        tone = "buy";
        reason = isReentryToday
          ? "^NDX가 30주(150거래일) 신고가를 돌파했습니다! 기준 고점과 허용 비중이 100%로 초기화되어 전량 재진입합니다."
          : `정상 보유 구간(100%)입니다. 외화수시RP 가용액(${effCash.toFixed(2)} USD)을 ${execTicker}에 투입합니다.`;
        tradeSide = "buy";
      } else {
        code = "HOLD_FULL";
        label = "보유 유지 (100%)";
        tone = "hold";
        reason = `정상 상승/보유 구간이며 이미 ${execTicker} 풀투자(${wCur.toFixed(1)}%) 상태입니다.`;
      }
    } else if (rW <= 0.001) {
      if (wCur > 0.5 && sh > EPS) {
        code = "SELL_ALL";
        label = "전량 매도 (-30% 탈출)";
        tone = "sell";
        reason = `^NDX 낙폭이 -30%에 도달하여 데드밴드와 무관하게 ${execTicker} 전량을 외화수시RP로 전환합니다.`;
        tradeSide = "sell";
      } else {
        code = "HOLD_CASH";
        label = "현금 대기 (0%)";
        tone = "hold";
        const bpStr = Number(breakoutPrice).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
        reason = `30주 신고가(${bpStr}pt, ${breakoutPctDiff >= 0 ? "+" : ""}${Number(breakoutPctDiff).toFixed(2)}%) 돌파 전까지 외화수시RP 100% 관망합니다.`;
      }
    } else {
      // Active drawdown ratchet episode (0 < rW < 100): NEVER BUY!
      if (trimGap >= db && sh > EPS) {
        code = "TRIM_SELL";
        label = "부분 손절 (감축 돌파)";
        tone = "sell";
        reason = `현재 비중(${wCur.toFixed(1)}%)이 라쳇 상한(${rW.toFixed(1)}%)을 +${trimGap.toFixed(1)}%p 초과해 감축 데드밴드(${db.toFixed(0)}%p)를 돌파했습니다.`;
        tradeSide = "sell";
      } else if (trimGap > 0.05) {
        code = "HOLD_DEADBAND";
        label = "관망 (데드밴드 이내)";
        tone = "hold";
        reason = `라쳇 상한(${rW.toFixed(1)}%) 대비 초과분이 +${trimGap.toFixed(1)}%p로 감축 기준(${db.toFixed(0)}%p) 미만입니다. 추매 금지 · 관망 유지.`;
      } else {
        code = "HOLD_NO_BUY";
        label = "관망 (추매 금지)";
        tone = "hold";
        const cNote = typeof curveWeightPct === "number" && curveWeightPct > rW + 0.5
          ? ` (단순 곡선값 ${curveWeightPct.toFixed(1)}% 상승 무시)`
          : "";
        const depNote = dep > 0 ? " 추가 입금액은 30주 신고가 돌파 전까지 외화수시RP에 보관합니다." : "";
        reason = `현재 비중(${wCur.toFixed(1)}%)이 라쳇 상한(${rW.toFixed(1)}%) 이하입니다${cNote}. 30주 신고가 돌파 전까지 추매하지 않습니다.${depNote}`;
      }
    }

    let tradeUsd = 0;
    let estFeeUsd = 0;
    let estSharesExact = 0;
    let estSharesInt = 0;
    let cashDeltaUsd = 0;

    if (tradeSide === "buy") {
      tradeUsd = Math.max(0, effCash / (1 + feeRate));
      estFeeUsd = tradeUsd * feeRate;
      estSharesExact = tradeUsd / px;
      estSharesInt = Math.floor(estSharesExact + 1e-9);
      cashDeltaUsd = -(tradeUsd + estFeeUsd);
    } else if (tradeSide === "sell") {
      if (code === "SELL_ALL") {
        estSharesExact = sh;
        estSharesInt = Math.floor(sh + 1e-9);
        tradeUsd = sh * px;
      } else {
        const targetVal = totalVal * (rW / 100);
        tradeUsd = Math.min(execVal, Math.max(0, execVal - targetVal));
        estSharesExact = tradeUsd / px;
        estSharesInt = Math.min(Math.floor(sh + 1e-9), Math.round(estSharesExact));
      }
      estFeeUsd = tradeUsd * feeRate;
      cashDeltaUsd = tradeUsd - estFeeUsd;
    }

    return {
      code,
      label,
      tone,
      reason,
      wCur,
      ratchetW: rW,
      trimGap,
      tradeSide,
      tradeUsd,
      estFeeUsd,
      estSharesExact,
      estSharesInt,
      cashDeltaUsd,
      totalVal,
      execVal,
      effCash,
    };
  }

  function computeAnnualTax(realizedUsd, fxKrw = 1400, deductionKrw = 2500000) {
    const rUsd = Number(realizedUsd) || 0;
    const fx = Math.max(1, Number(fxKrw) || 1400);
    const ded = Math.max(0, Number(deductionKrw) || 2500000);
    const rKrw = rUsd * fx;
    const taxableKrw = Math.max(0, rKrw - ded);
    const estTaxKrw = taxableKrw * 0.22;
    const remainingKrw = Math.max(0, ded - Math.max(0, rKrw));
    const usagePct = ded > 0 ? Math.min(100, (Math.max(0, rKrw) / ded) * 100) : 100;
    return {
      realizedUsd: rUsd,
      realizedKrw: rKrw,
      deductionKrw: ded,
      taxableKrw,
      estTaxKrw,
      remainingKrw,
      usagePct,
      isOver: rKrw > ded,
    };
  }

  function csvCell(val) {
    const s = val === null || val === undefined ? "" : String(val);
    if (/[",\n\r]/.test(s)) return '"' + s.replace(/"/g, '""') + '"';
    return s;
  }

  function exportCsv(enrichedEntries, execTicker = "TQQQ") {
    const header = [
      "날짜",
      "종목",
      "유형",
      "세부구분",
      "수량(주)",
      "단가($)",
      "금액($)",
      "수수료($)",
      "실현손익($)",
      "거래후_보유(주)",
      "거래후_평단($)",
      "거래후_외화RP($)",
      "메모",
    ];
    const typeLabel = { buy: "매수", sell: "매도", cash: "외화수시RP", init: "초기 잔고" };
    const subLabel = { deposit: "입금", interest: "RP이자", withdraw: "출금" };
    const lines = [header.map(csvCell).join(",")];
    for (const e of enrichedEntries || []) {
      lines.push(
        [
          e.date,
          e.type === "cash" ? "USD_RP" : execTicker,
          typeLabel[e.type] || e.type,
          e.type === "cash" ? subLabel[e.subtype] || e.subtype : "",
          e.type === "buy" || e.type === "sell" || e.type === "init" ? e.shares : "",
          e.type === "buy" || e.type === "sell" ? e.price : e.type === "init" ? e.avgCost : "",
          e.type === "cash" ? e.amount : e.type === "init" ? e.cashUsd : "",
          e.type === "buy" || e.type === "sell" ? e.fee : "",
          e.realizedPnl !== null && e.realizedPnl !== undefined ? e.realizedPnl.toFixed(2) : "",
          e.afterShares.toFixed(4),
          e.afterAvgCost.toFixed(4),
          e.afterCashUsd.toFixed(2),
          e.memo || "",
        ]
          .map(csvCell)
          .join(",")
      );
    }
    return "\uFEFF" + lines.join("\r\n");
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      DEFAULT_SETTINGS,
      computeConcaveWeight,
      replayLedger,
      evaluateRatchetAction,
      computeAnnualTax,
      exportCsv,
    };
  }

  if (typeof document === "undefined" || typeof window === "undefined") {
    return;
  }

  /* ---------------- Browser App State ---------------- */

  const appState = {
    signal: null,
    entries: [],
    settings: Object.assign({}, DEFAULT_SETTINGS),
    override: Object.assign({}, DEFAULT_OVERRIDE),
    ledger: null,
    activeTab: "signal",
    chartRange: 252,
    chart2Mode: "weight", // "weight" | "qqq"
    entryType: "buy",
    editingId: null,
    taxYear: String(new Date().getFullYear()),
    depositPreviewUsd: 0,
  };

  const $ = (id) => document.getElementById(id);

  function fmtUsd(v, digits = 2) {
    const n = Number(v) || 0;
    const sign = n < 0 ? "-" : "";
    return sign + "$" + Math.abs(n).toLocaleString("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function fmtIdx(v, digits = 2) {
    const n = Number(v) || 0;
    return n.toLocaleString("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function fmtSignedUsd(v, digits = 2) {
    const n = Number(v) || 0;
    const sign = n > 0 ? "+" : n < 0 ? "-" : "";
    return sign + "$" + Math.abs(n).toLocaleString("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function fmtKrw(v) {
    const n = Math.round(Number(v) || 0);
    const sign = n < 0 ? "-" : "";
    return sign + "₩" + Math.abs(n).toLocaleString("ko-KR");
  }

  function fmtShares(v) {
    const n = Number(v) || 0;
    if (Math.abs(n - Math.round(n)) < 1e-6) return Math.round(n).toLocaleString("en-US");
    return n.toLocaleString("en-US", { minimumFractionDigits: 0, maximumFractionDigits: 4 });
  }

  function fmtPct(v, signed = false, digits = 1) {
    const n = Number(v) || 0;
    const sign = signed && n > 0 ? "+" : "";
    return sign + n.toFixed(digits) + "%";
  }

  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => el.classList.add("hidden"), 2300);
  }

  function setBanner(msg, kind = "info") {
    const el = $("status-banner");
    if (!msg) {
      el.classList.add("hidden");
      return;
    }
    el.textContent = msg;
    el.className = "banner " + kind;
  }

  function loadStorage() {
    try {
      const rawE = localStorage.getItem(STORAGE_KEY_ENTRIES);
      if (rawE) {
        const parsed = JSON.parse(rawE);
        if (Array.isArray(parsed)) appState.entries = parsed;
      }
    } catch (_) { appState.entries = []; }
    try {
      const rawS = localStorage.getItem(STORAGE_KEY_SETTINGS);
      if (rawS) {
        const parsed = JSON.parse(rawS);
        if (parsed && typeof parsed === "object") appState.settings = Object.assign({}, DEFAULT_SETTINGS, parsed);
      }
    } catch (_) { appState.settings = Object.assign({}, DEFAULT_SETTINGS); }
    try {
      const rawO = localStorage.getItem(STORAGE_KEY_OVERRIDE);
      if (rawO) {
        const parsed = JSON.parse(rawO);
        if (parsed && typeof parsed === "object") appState.override = Object.assign({}, DEFAULT_OVERRIDE, parsed);
      }
    } catch (_) { appState.override = Object.assign({}, DEFAULT_OVERRIDE); }
  }

  function saveEntries() {
    localStorage.setItem(STORAGE_KEY_ENTRIES, JSON.stringify(appState.entries));
    appState.ledger = replayLedger(appState.entries);
  }
  function saveSettings() {
    localStorage.setItem(STORAGE_KEY_SETTINGS, JSON.stringify(appState.settings));
  }
  function saveOverride() {
    localStorage.setItem(STORAGE_KEY_OVERRIDE, JSON.stringify(appState.override));
  }

  function getExecPriceAndChg(snap) {
    if (!snap) return { price: 0, chgPct: 0 };
    if (appState.settings.execTicker === "QLD") {
      return { price: Number(snap.qld_close) || 0, chgPct: Number(snap.qld_1d_pct) || 0 };
    }
    return { price: Number(snap.tqqq_close) || 0, chgPct: Number(snap.tqqq_1d_pct) || 0 };
  }

  function getEffectiveSignal(snap) {
    const ov = appState.override;
    const ndxClose = Number(snap.ndx_close ?? snap.qqq_close);
    const peakBase = Number(snap.peak_ndx ?? snap.peak_qqq);
    const base = {
      ndxClose,
      peakNdx: peakBase,
      ddPct: Number(snap.dd_pct),
      maxDdEpPct: Number(snap.max_dd_ep_pct),
      curveW: Number(snap.curve_weight_pct),
      ratchetW: Number(snap.ratchet_weight_pct),
      isOverride: false,
    };
    if (!ov || !ov.enabled) return base;
    let peak = ov.peakPrice > 0 ? Number(ov.peakPrice) : base.peakNdx;
    const ddPct = peak > 0 ? -Math.max(0, 1 - ndxClose / peak) * 100 : base.ddPct;
    const curveW = computeConcaveWeight(ddPct, 15, 30, 2);
    let ratchetW = curveW;
    if (ov.floorWeightPct !== null && ov.floorWeightPct !== undefined && ov.floorWeightPct !== "") {
      ratchetW = Math.min(curveW, Math.max(0, Math.min(100, Number(ov.floorWeightPct))));
    }
    if (snap.is_reentry_today) {
      ratchetW = 100;
    }
    return {
      ndxClose,
      peakNdx: peak,
      ddPct,
      maxDdEpPct: Math.min(ddPct, base.maxDdEpPct),
      curveW,
      ratchetW,
      isOverride: true,
    };
  }

  async function fetchSignal(forceRefresh = false) {
    const btn = $("btn-refresh");
    btn.classList.add("spinning");
    try {
      const url = forceRefresh ? `${SIGNAL_URL}?t=${Date.now()}` : SIGNAL_URL;
      const res = await fetch(url, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      appState.signal = data;
      if (data && data.snapshot && data.snapshot.date && !appState.entries.length) {
        appState.taxYear = String(data.snapshot.date).slice(0, 4);
      }
      setBanner("");
      renderAll();
      if (forceRefresh) showToast("최신 신호를 불러왔습니다.");
    } catch (err) {
      setBanner(`신호 데이터를 불러오지 못했습니다 (${err.message}). 오프라인 캐시가 있으면 이전 데이터를 표시합니다.`, "error");
    } finally {
      btn.classList.remove("spinning");
    }
  }

  /* ---------------- Rendering ---------------- */

  function renderAll() {
    appState.ledger = replayLedger(appState.entries);
    syncTickerLabels();
    renderHeader();
    renderSignalTab();
    renderLogTab();
    renderSettingsTab();
    if (appState.activeTab === "chart") renderCharts();
  }

  function syncTickerLabels() {
    const tk = appState.settings.execTicker || "TQQQ";
    $("hero-exec-sub").textContent = tk;
    $("pf-exec-label").textContent = `${tk} 보유`;
    $("pf-unreal-label").textContent = `${tk} 평가손익`;
    $("th-exec-price").textContent = tk;
    $("seg-buy-btn").textContent = `${tk} 매수`;
    $("seg-sell-btn").textContent = `${tk} 매도`;
    $("lbl-init-shares").textContent = `보유 ${tk} (주)`;
    document.querySelectorAll("#ticker-select-group .seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.ticker === tk);
    });
  }

  function renderHeader() {
    const snap = appState.signal && appState.signal.snapshot;
    if (!snap) {
      $("header-date").textContent = "신호 대기 중";
      return;
    }
    const gen = appState.signal.meta.generated_at_utc || "";
    const genShort = gen ? gen.slice(5, 16).replace("T", " ") + " UTC" : "";
    $("header-date").textContent = `미국 종가 ${snap.date}` + (genShort ? ` · ${genShort}` : "");
  }

  function renderSignalTab() {
    const ledger = appState.ledger;
    const snap = appState.signal && appState.signal.snapshot;
    const settings = appState.settings;
    const tk = settings.execTicker || "TQQQ";
    const { price: execPrice, chgPct: execChg } = getExecPriceAndChg(snap);

    const totalNoDep = ledger.shares * execPrice + ledger.cashUsd;
    $("empty-holdings-banner").classList.toggle("hidden", totalNoDep > 1e-6);

    if (!snap) return;

    const eff = getEffectiveSignal(snap);
    $("override-banner").classList.toggle("hidden", !eff.isOverride);
    if (eff.isOverride) {
      $("override-banner-text").textContent = `개인 기준점 적용 중 (고점 ${fmtIdx(eff.peakNdx)} · 상한 ${eff.ratchetW.toFixed(1)}%)`;
    }

    const breakoutVal = Number(snap.breakout_ndx ?? snap.breakout_qqq);
    const action = evaluateRatchetAction({
      shares: ledger.shares,
      cashUsd: ledger.cashUsd,
      execPrice,
      execTicker: tk,
      ratchetWeightPct: eff.ratchetW,
      curveWeightPct: eff.curveW,
      isReentryToday: Boolean(snap.is_reentry_today),
      breakoutPrice: breakoutVal,
      breakoutPctDiff: snap.breakout_pct_diff,
      trimDeadbandPct: settings.trimDeadbandPct,
      feeRatePct: settings.feeRatePct,
      depositUsd: appState.depositPreviewUsd,
    });
    appState._lastAction = action;

    const heroCard = $("hero-card");
    heroCard.classList.remove("action-buy", "action-sell", "action-hold");
    heroCard.classList.add(action.tone === "buy" ? "action-buy" : action.tone === "sell" ? "action-sell" : "action-hold");

    $("hero-rule-label").textContent = `감축 ${settings.trimDeadbandPct}% DB · 재진입 전 추매 금지`;
    $("hero-action-text").textContent = action.label;
    $("hero-reason-text").textContent = action.reason;
    const sBadge = $("hero-state-badge");
    sBadge.textContent = snap.state.label;
    sBadge.className = "badge " + snap.state.level;

    $("hero-w-cur").textContent = action.totalVal > 0 ? fmtPct(action.wCur, false, 1) : "-";
    $("hero-w-ratchet").textContent = fmtPct(eff.ratchetW, false, 1);
    $("hero-trim-gap").textContent =
      action.totalVal > 0 ? `${action.trimGap >= 0 ? "+" : ""}${action.trimGap.toFixed(1)}%p` : "-";
    $("hero-db-sub").textContent = `감축 ≥${settings.trimDeadbandPct}%p`;

    if (action.tradeSide === "buy") {
      $("order-summary").textContent = `${tk} 매수 ${fmtUsd(action.tradeUsd)}`;
      $("order-summary").className = "cyan";
      $("order-shares-label").textContent = `예상 수량 (${tk} 종가 기준)`;
      $("order-shares").textContent = `약 ${action.estSharesExact.toFixed(2)}주 (정수 ${action.estSharesInt}주)`;
      $("order-cash").textContent = `${fmtSignedUsd(action.cashDeltaUsd)} (수수료 ${fmtUsd(action.estFeeUsd)})`;
    } else if (action.tradeSide === "sell") {
      $("order-summary").textContent = `${tk} 매도 ${fmtUsd(action.tradeUsd)}`;
      $("order-summary").className = "neg";
      $("order-shares-label").textContent = `예상 수량 (${tk} 종가 기준)`;
      $("order-shares").textContent =
        action.code === "SELL_ALL"
          ? `전량 ${fmtShares(action.estSharesExact)}주`
          : `약 ${action.estSharesExact.toFixed(2)}주 (정수 ${action.estSharesInt}주)`;
      $("order-cash").textContent = `${fmtSignedUsd(action.cashDeltaUsd)} (수수료 ${fmtUsd(action.estFeeUsd)})`;
    } else {
      $("order-summary").textContent = "매매 없음";
      $("order-summary").className = "muted";
      $("order-shares-label").textContent = `예상 수량 (${tk})`;
      $("order-shares").textContent = "-";
      $("order-cash").textContent = "-";
    }

    // Portfolio strip
    const execVal = ledger.shares * execPrice;
    const totalVal = execVal + ledger.cashUsd;
    const wExec = totalVal > 0 ? (execVal / totalVal) * 100 : 0;
    const wCash = totalVal > 0 ? (ledger.cashUsd / totalVal) * 100 : 0;
    const unreal = ledger.shares > EPS ? execVal - ledger.shares * ledger.avgCost : 0;
    const unrealPct = ledger.shares > EPS && ledger.avgCost > 0 ? (execPrice / ledger.avgCost - 1) * 100 : 0;
    const curYear = String(snap.date).slice(0, 4);
    const realizedYear = ledger.realizedByYear[curYear] || 0;

    $("portfolio-total-label").textContent = `총 자산 ${fmtUsd(totalVal)}`;
    $("pf-exec-val").textContent = fmtUsd(execVal);
    $("pf-exec-sub").textContent = `${fmtShares(ledger.shares)}주 · 비중 ${wExec.toFixed(1)}%`;
    $("pf-cash-val").textContent = fmtUsd(ledger.cashUsd);
    $("pf-cash-sub").textContent = `비중 ${wCash.toFixed(1)}%`;

    const uEl = $("pf-unreal-val");
    uEl.textContent = fmtSignedUsd(unreal);
    uEl.className = "val num " + (unreal > 0.005 ? "pos" : unreal < -0.005 ? "neg" : "");
    $("pf-avg-cost").textContent =
      ledger.shares > EPS ? `평단 ${fmtUsd(ledger.avgCost)} (${fmtPct(unrealPct, true, 1)})` : "평단가 -";

    const rEl = $("pf-realized-val");
    $("pf-realized-label").textContent = `${curYear}년 실현손익`;
    rEl.textContent = fmtSignedUsd(realizedYear);
    rEl.className = "val num " + (realizedYear > 0.005 ? "pos" : realizedYear < -0.005 ? "neg" : "");
    $("pf-rp-interest").textContent = `RP이자 누적 ${fmtUsd(ledger.totalInterestUsd)}`;

    // Signal curve & triggers
    $("sig-streak").textContent = `현재 상태 ${snap.streak_days}거래일째`;
    $("sig-ndx-close").textContent = fmtIdx(eff.ndxClose);
    $("sig-peak-sub").textContent = `고점 ${fmtIdx(eff.peakNdx)} (${eff.isOverride ? "수동" : snap.peak_date})`;
    $("sig-dd").textContent = `${eff.ddPct.toFixed(2)}%`;
    $("sig-maxdd-sub").textContent = `사이클 최악 ${eff.maxDdEpPct.toFixed(2)}%`;
    $("sig-breakout-px").textContent = fmtIdx(breakoutVal);
    $("sig-breakout-diff").textContent = `${snap.breakout_pct_diff >= 0 ? "+" : ""}${snap.breakout_pct_diff.toFixed(2)}% 필요`;
    $("sig-exec-px-note").textContent = `${tk} 종가 ${fmtUsd(execPrice)} (${fmtPct(execChg, true, 2)})`;

    drawConcaveCurve(eff.ddPct, eff.ratchetW);

    const grid = $("trigger-grid");
    grid.innerHTML = "";
    const triggers = snap.triggers || [];
    for (const tr of triggers) {
      const chip = document.createElement("div");
      const isBreakout = tr.key === "breakout";
      chip.className = "boundary-chip" + (isBreakout ? " active-chip" : "");
      const cls = tr.pct_diff >= 0 ? "pos" : "neg";
      chip.innerHTML = `
        <div class="top">
          <span>${tr.label}</span>
          <span class="num ${cls}">${tr.pct_diff >= 0 ? "+" : ""}${tr.pct_diff.toFixed(2)}%</span>
        </div>
        <div class="price num">${fmtIdx(tr.trigger_price)} <span class="small muted">→ ${tr.target_pct.toFixed(0)}%</span></div>
      `;
      grid.appendChild(chip);
    }
  }

  /* ---------------- Canvas Charts ---------------- */

  function setupCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(200, Math.round(rect.width));
    const h = Math.max(150, Math.round(rect.height));
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function drawConcaveCurve(curDdPct, ratchetW) {
    const canvas = $("chart-curve");
    const { ctx, w, h } = setupCanvas(canvas);
    const pad = { l: 38, r: 14, t: 16, b: 24 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const minDd = 10;
    const maxDd = 33;
    const xOf = (d) => pad.l + ((d - minDd) / (maxDd - minDd)) * pw;
    const yOf = (wt) => pad.t + (1 - wt / 100) * ph;

    ctx.clearRect(0, 0, w, h);

    // Horizontal grid lines
    ctx.font = "10px sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const wt of [0, 50, 90, 100]) {
      const y = yOf(wt);
      ctx.strokeStyle = "rgba(50,62,109,0.5)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + pw, y);
      ctx.stroke();
      ctx.fillStyle = "#9aa4c4";
      ctx.fillText(wt + "%", pad.l - 5, y);
    }

    // X ticks
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const d of [15, 20, 25, 30]) {
      ctx.fillStyle = "#9aa4c4";
      ctx.fillText("-" + d + "%", xOf(d), pad.t + ph + 6);
    }

    // Area under curve
    ctx.beginPath();
    ctx.moveTo(xOf(minDd), yOf(0));
    for (let i = 0; i <= 60; i++) {
      const d = minDd + ((maxDd - minDd) * i) / 60;
      ctx.lineTo(xOf(d), yOf(computeConcaveWeight(d, 15, 30, 2)));
    }
    ctx.lineTo(xOf(maxDd), yOf(0));
    ctx.closePath();
    ctx.fillStyle = "rgba(129, 140, 248, 0.16)";
    ctx.fill();

    // Concave curve line
    ctx.strokeStyle = "#a5b4fc";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    for (let i = 0; i <= 60; i++) {
      const d = minDd + ((maxDd - minDd) * i) / 60;
      const x = xOf(d);
      const y = yOf(computeConcaveWeight(d, 15, 30, 2));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Locked ratchet floor horizontal dashed line
    if (ratchetW < 99.9) {
      const yr = yOf(ratchetW);
      ctx.save();
      ctx.strokeStyle = "rgba(245, 158, 11, 0.9)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.l, yr);
      ctx.lineTo(pad.l + pw, yr);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "#fcd34d";
      ctx.textAlign = "left";
      ctx.textBaseline = "bottom";
      ctx.fillText(`잠긴 상한 ${ratchetW.toFixed(1)}%`, pad.l + 4, Math.max(pad.t + 12, yr - 3));
    }

    // Current drawdown dot
    const ddAbs = Math.max(minDd, Math.min(maxDd, Math.abs(curDdPct)));
    const cw = computeConcaveWeight(Math.abs(curDdPct), 15, 30, 2);
    const px = xOf(ddAbs);
    const py = yOf(cw);
    ctx.fillStyle = "rgba(34, 211, 238, 0.25)";
    ctx.beginPath();
    ctx.arc(px, py, 10, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#22d3ee";
    ctx.beginPath();
    ctx.arc(px, py, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#eef2ff";
    ctx.lineWidth = 1.8;
    ctx.stroke();
  }

  function getSlicedSeries() {
    if (!appState.signal || !appState.signal.series) return null;
    const s = appState.signal.series;
    const n = s.dates.length;
    const count = appState.chartRange > 0 ? Math.min(n, appState.chartRange) : n;
    const start = n - count;
    const idxArr = s.ndx || s.qqq || [];
    const peakArr = s.peak_ndx || s.peak_qqq || [];
    return {
      dates: s.dates.slice(start),
      ndx: idxArr.slice(start),
      peak_ndx: peakArr.slice(start),
      breakout_150d: s.breakout_150d.slice(start),
      dd_pct: s.dd_pct.slice(start),
      ratchet_weight_pct: s.ratchet_weight_pct.slice(start),
      tqqq: s.tqqq.slice(start),
      qld: s.qld.slice(start),
    };
  }

  function drawDrawdownChart(sl, hoverIdx = null) {
    const canvas = $("chart-dd");
    if (!sl || !sl.dates.length) return;
    const { ctx, w, h } = setupCanvas(canvas);
    const pad = { l: 40, r: 10, t: 14, b: 22 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const vals = sl.dd_pct;
    const minV = Math.min(-33, ...vals) - 2;
    const maxV = 2;
    const xOf = (i) => pad.l + (sl.dates.length === 1 ? pw / 2 : (i / (sl.dates.length - 1)) * pw);
    const yOf = (v) => pad.t + (1 - (v - minV) / (maxV - minV)) * ph;

    ctx.clearRect(0, 0, w, h);

    // -15% ~ -30% shaded stop band
    const y1 = yOf(-15);
    const y2 = yOf(-30);
    ctx.fillStyle = "rgba(248, 113, 113, 0.12)";
    ctx.fillRect(pad.l, y1, pw, y2 - y1);

    ctx.font = "10px sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const [lv, col] of [[0, "rgba(154,164,196,0.45)"], [-15, "rgba(245,158,11,0.75)"], [-30, "rgba(248,113,113,0.8)"]]) {
      const y = yOf(lv);
      ctx.save();
      ctx.strokeStyle = col;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + pw, y);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "#9aa4c4";
      ctx.fillText(lv + "%", pad.l - 5, y);
    }

    // DD line
    ctx.strokeStyle = "#a5b4fc";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (let i = 0; i < vals.length; i++) {
      if (i === 0) ctx.moveTo(xOf(i), yOf(vals[i]));
      else ctx.lineTo(xOf(i), yOf(vals[i]));
    }
    ctx.stroke();

    // Trade markers
    const dateIdx = new Map();
    sl.dates.forEach((d, i) => dateIdx.set(d, i));
    for (const e of appState.entries) {
      if (e.type !== "buy" && e.type !== "sell") continue;
      const idx = dateIdx.get(e.date);
      if (idx === undefined) continue;
      const x = xOf(idx);
      const y = yOf(vals[idx]);
      ctx.fillStyle = e.type === "buy" ? "#22d3ee" : "#f87171";
      ctx.beginPath();
      if (e.type === "buy") {
        ctx.moveTo(x, y - 8);
        ctx.lineTo(x - 5, y + 1);
        ctx.lineTo(x + 5, y + 1);
      } else {
        ctx.moveTo(x, y + 8);
        ctx.lineTo(x - 5, y - 1);
        ctx.lineTo(x + 5, y - 1);
      }
      ctx.closePath();
      ctx.fill();
    }

    ctx.fillStyle = "#667196";
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillText(sl.dates[0].slice(2), pad.l, pad.t + ph + 6);
    ctx.textAlign = "right";
    ctx.fillText(sl.dates[sl.dates.length - 1].slice(2), pad.l + pw, pad.t + ph + 6);

    const tt = $("tt-dd");
    if (hoverIdx !== null && hoverIdx >= 0 && hoverIdx < sl.dates.length) {
      const hx = xOf(hoverIdx);
      const hy = yOf(vals[hoverIdx]);
      ctx.strokeStyle = "rgba(238,242,255,0.45)";
      ctx.beginPath();
      ctx.moveTo(hx, pad.t);
      ctx.lineTo(hx, pad.t + ph);
      ctx.stroke();
      ctx.fillStyle = "#eef2ff";
      ctx.beginPath();
      ctx.arc(hx, hy, 4, 0, Math.PI * 2);
      ctx.fill();
      tt.textContent = `${sl.dates[hoverIdx]} · 낙폭 ${vals[hoverIdx].toFixed(2)}% · 라쳇 ${sl.ratchet_weight_pct[hoverIdx].toFixed(1)}%`;
      tt.classList.remove("hidden");
    } else {
      tt.classList.add("hidden");
    }
  }

  function drawSecondaryChart(sl, hoverIdx = null) {
    const canvas = $("chart-secondary");
    if (!sl || !sl.dates.length) return;
    const { ctx, w, h } = setupCanvas(canvas);
    const pad = { l: 42, r: 10, t: 14, b: 22 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const xOf = (i) => pad.l + (sl.dates.length === 1 ? pw / 2 : (i / (sl.dates.length - 1)) * pw);

    ctx.clearRect(0, 0, w, h);
    const tt = $("tt-secondary");

    if (appState.chart2Mode === "weight") {
      $("chart2-title").textContent = "라쳇 허용 비중 (추매 금지 %)";
      $("btn-toggle-chart2").textContent = "^NDX/고점 보기";
      const vals = sl.ratchet_weight_pct;
      const yOf = (v) => pad.t + (1 - v / 100) * ph;

      ctx.font = "10px sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (const lv of [0, 50, 100]) {
        const y = yOf(lv);
        ctx.strokeStyle = "rgba(50,62,109,0.6)";
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(pad.l + pw, y);
        ctx.stroke();
        ctx.fillStyle = "#9aa4c4";
        ctx.fillText(lv + "%", pad.l - 5, y);
      }

      ctx.beginPath();
      ctx.moveTo(xOf(0), yOf(0));
      for (let i = 0; i < vals.length; i++) ctx.lineTo(xOf(i), yOf(vals[i]));
      ctx.lineTo(xOf(vals.length - 1), yOf(0));
      ctx.closePath();
      ctx.fillStyle = "rgba(34, 211, 238, 0.20)";
      ctx.fill();

      ctx.strokeStyle = "#22d3ee";
      ctx.lineWidth = 1.9;
      ctx.beginPath();
      for (let i = 0; i < vals.length; i++) {
        if (i === 0) ctx.moveTo(xOf(i), yOf(vals[i]));
        else ctx.lineTo(xOf(i), yOf(vals[i]));
      }
      ctx.stroke();

      if (hoverIdx !== null && hoverIdx >= 0 && hoverIdx < sl.dates.length) {
        const hx = xOf(hoverIdx);
        ctx.strokeStyle = "rgba(238,242,255,0.45)";
        ctx.beginPath();
        ctx.moveTo(hx, pad.t);
        ctx.lineTo(hx, pad.t + ph);
        ctx.stroke();
        const tk = appState.settings.execTicker || "TQQQ";
        const px = tk === "QLD" ? sl.qld[hoverIdx] : sl.tqqq[hoverIdx];
        tt.textContent = `${sl.dates[hoverIdx]} · 라쳇 ${vals[hoverIdx].toFixed(1)}% · ${tk} ${fmtUsd(px)}`;
        tt.classList.remove("hidden");
      } else {
        tt.classList.add("hidden");
      }
    } else {
      $("chart2-title").textContent = "^NDX vs 기준 고점 · 30주 신고가";
      $("btn-toggle-chart2").textContent = "라쳇 비중 보기";
      const allV = sl.ndx.concat(sl.peak_ndx, sl.breakout_150d);
      const minV = Math.min(...allV) * 0.96;
      const maxV = Math.max(...allV) * 1.04;
      const yOf = (v) => pad.t + (1 - (v - minV) / (maxV - minV)) * ph;

      ctx.font = "10px sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (let k = 0; k <= 2; k++) {
        const val = minV + ((maxV - minV) * k) / 2;
        const y = yOf(val);
        ctx.strokeStyle = "rgba(50,62,109,0.55)";
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(pad.l + pw, y);
        ctx.stroke();
        ctx.fillStyle = "#9aa4c4";
        ctx.fillText(Math.round(val).toLocaleString("en-US"), pad.l - 5, y);
      }

      // Peak line
      ctx.strokeStyle = "rgba(248,113,113,0.75)";
      ctx.lineWidth = 1.3;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      for (let i = 0; i < sl.peak_ndx.length; i++) {
        if (i === 0) ctx.moveTo(xOf(i), yOf(sl.peak_ndx[i]));
        else ctx.lineTo(xOf(i), yOf(sl.peak_ndx[i]));
      }
      ctx.stroke();

      // 30W breakout line
      ctx.strokeStyle = "rgba(34,211,238,0.85)";
      ctx.lineWidth = 1.3;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      for (let i = 0; i < sl.breakout_150d.length; i++) {
        if (i === 0) ctx.moveTo(xOf(i), yOf(sl.breakout_150d[i]));
        else ctx.lineTo(xOf(i), yOf(sl.breakout_150d[i]));
      }
      ctx.stroke();
      ctx.setLineDash([]);

      // ^NDX close
      ctx.strokeStyle = "#eef2ff";
      ctx.lineWidth = 1.7;
      ctx.beginPath();
      for (let i = 0; i < sl.ndx.length; i++) {
        if (i === 0) ctx.moveTo(xOf(i), yOf(sl.ndx[i]));
        else ctx.lineTo(xOf(i), yOf(sl.ndx[i]));
      }
      ctx.stroke();

      if (hoverIdx !== null && hoverIdx >= 0 && hoverIdx < sl.dates.length) {
        const hx = xOf(hoverIdx);
        ctx.strokeStyle = "rgba(238,242,255,0.45)";
        ctx.beginPath();
        ctx.moveTo(hx, pad.t);
        ctx.lineTo(hx, pad.t + ph);
        ctx.stroke();
        tt.textContent = `${sl.dates[hoverIdx]} · ^NDX ${fmtIdx(sl.ndx[hoverIdx])} · 고점 ${fmtIdx(sl.peak_ndx[hoverIdx])}`;
        tt.classList.remove("hidden");
      } else {
        tt.classList.add("hidden");
      }
    }

    ctx.fillStyle = "#667196";
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillText(sl.dates[0].slice(2), pad.l, pad.t + ph + 6);
    ctx.textAlign = "right";
    ctx.fillText(sl.dates[sl.dates.length - 1].slice(2), pad.l + pw, pad.t + ph + 6);
  }

  function renderCharts() {
    const sl = getSlicedSeries();
    drawDrawdownChart(sl);
    drawSecondaryChart(sl);
    renderEpisodes();
    renderRecentTable();
  }

  function renderEpisodes() {
    const eps = (appState.signal && appState.signal.episodes) || [];
    $("episode-count").textContent = `${eps.length}건`;
    const list = $("episode-list");
    list.innerHTML = "";
    if (!eps.length) {
      list.innerHTML = `<div class="muted small" style="text-align:center;padding:12px 0;">기간 내 -15% 이상 감축 사이클이 없습니다.</div>`;
      return;
    }
    for (const ep of eps) {
      const isOpen = ep.status === "open";
      const item = document.createElement("div");
      item.className = "history-item num";
      item.innerHTML = `
        <div class="history-top">
          <span><strong>${ep.start_date} → ${isOpen ? "진행 중" : ep.end_date}</strong></span>
          <span class="badge ${isOpen ? "warning" : "reentry"}">${isOpen ? "진행 중" : "재진입 완료"}</span>
        </div>
        <div class="small muted">기준 고점일 ${ep.peak_date} · 최악 낙폭 <strong class="neg">${ep.max_dd_pct.toFixed(2)}%</strong> · 최저 라쳇 <strong>${ep.min_weight_pct.toFixed(1)}%</strong></div>
      `;
      list.appendChild(item);
    }
  }

  function renderRecentTable() {
    const rows = (appState.signal && appState.signal.recent_rows) || [];
    const tk = appState.settings.execTicker || "TQQQ";
    const tbody = $("recent-tbody");
    tbody.innerHTML = "";
    for (const r of rows) {
      const px = tk === "QLD" ? r.qld_close : r.tqqq_close;
      const tr = document.createElement("tr");
      tr.className = "num";
      tr.innerHTML = `
        <td>${r.date.slice(2)}</td>
        <td>${fmtIdx(r.ndx_close ?? r.qqq_close)}</td>
        <td class="muted">${fmtIdx(r.peak_ndx ?? r.peak_qqq)}</td>
        <td class="${r.dd_pct <= -15 ? "neg" : ""}">${r.dd_pct.toFixed(2)}%</td>
        <td><strong>${r.ratchet_weight_pct.toFixed(1)}%</strong></td>
        <td>${fmtUsd(px)}</td>
      `;
      tbody.appendChild(tr);
    }
  }

  function attachCrosshair(canvasId, drawFn, padLeft, padRight) {
    const canvas = $(canvasId);
    const handle = (clientX) => {
      const sl = getSlicedSeries();
      if (!sl || !sl.dates.length) return;
      const rect = canvas.getBoundingClientRect();
      const rel = (clientX - rect.left - padLeft) / Math.max(1, rect.width - padLeft - padRight);
      const idx = Math.round(Math.max(0, Math.min(1, rel)) * (sl.dates.length - 1));
      drawFn(sl, idx);
    };
    canvas.addEventListener("pointerdown", (e) => handle(e.clientX));
    canvas.addEventListener("pointermove", (e) => {
      if (e.buttons > 0 || e.pointerType === "mouse") handle(e.clientX);
    });
    canvas.addEventListener("pointerup", () => drawFn(getSlicedSeries(), null));
    canvas.addEventListener("pointerleave", () => drawFn(getSlicedSeries(), null));
  }

  /* ---------------- Trade Log & Tax ---------------- */

  function syncFormFields() {
    const t = appState.entryType;
    document.querySelectorAll("#entry-type-group .seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.type === t);
    });
    document.querySelectorAll(".field-trade").forEach((el) => el.classList.toggle("hidden", t !== "buy" && t !== "sell"));
    document.querySelectorAll(".field-cash").forEach((el) => el.classList.toggle("hidden", t !== "cash"));
    document.querySelectorAll(".field-init").forEach((el) => el.classList.toggle("hidden", t !== "init"));
    $("fee-rate-hint").textContent = `${appState.settings.feeRatePct}%`;
    updateEntryPreview();
  }

  function collectDraftEntry() {
    const date = $("f-date").value || (appState.signal && appState.signal.snapshot.date) || new Date().toISOString().slice(0, 10);
    const memo = $("f-memo").value.trim();
    const base = { id: appState.editingId || "draft", type: appState.entryType, date, memo, createdAt: Date.now() };
    if (base.type === "buy" || base.type === "sell") {
      base.shares = Number($("f-shares").value) || 0;
      base.price = Number($("f-price").value) || 0;
      base.fee = Number($("f-fee").value) || 0;
    } else if (base.type === "cash") {
      base.subtype = $("f-cash-subtype").value;
      base.amount = Number($("f-amount").value) || 0;
    } else {
      base.shares = Number($("f-init-shares").value) || 0;
      base.avgCost = Number($("f-init-avg").value) || 0;
      base.cashUsd = Number($("f-init-cash").value) || 0;
    }
    return base;
  }

  function updateEntryPreview() {
    const tk = appState.settings.execTicker || "TQQQ";
    const draft = collectDraftEntry();
    const others = appState.editingId ? appState.entries.filter((e) => e.id !== appState.editingId) : appState.entries;
    const sim = replayLedger(others.concat([draft]));
    const draftOut = sim.enriched.find((e) => e.id === draft.id) || {};
    const { price: curPx } = getExecPriceAndChg(appState.signal && appState.signal.snapshot);
    const px = draft.price > 0 ? draft.price : curPx;
    const tot = sim.shares * px + sim.cashUsd;
    const wt = tot > 0 ? ((sim.shares * px) / tot) * 100 : 0;

    let rows = `
      <div class="preview-row"><span class="muted">저장 후 ${tk}</span><span>${fmtShares(sim.shares)}주 (평단 ${sim.shares > EPS ? fmtUsd(sim.avgCost) : "-"})</span></div>
      <div class="preview-row"><span class="muted">저장 후 외화수시RP</span><span>${fmtUsd(sim.cashUsd)}</span></div>
      <div class="preview-row"><span class="muted">저장 후 ${tk} 비중</span><span>${wt.toFixed(1)}%</span></div>
    `;
    if (draft.type === "sell" && draftOut.realizedPnl !== null && draftOut.realizedPnl !== undefined) {
      const cls = draftOut.realizedPnl >= 0 ? "pos" : "neg";
      rows += `<div class="preview-row"><span class="muted">이번 매도 실현손익</span><strong class="${cls}">${fmtSignedUsd(draftOut.realizedPnl)}</strong></div>`;
    }
    if (draftOut.warning) {
      rows += `<div class="preview-row"><span class="neg">⚠ ${draftOut.warning}</span></div>`;
    }
    $("entry-preview").innerHTML = rows;
  }

  function autoFillFee() {
    const sh = Number($("f-shares").value) || 0;
    const px = Number($("f-price").value) || 0;
    const rate = (Number(appState.settings.feeRatePct) || 0) / 100;
    $("f-fee").value = sh > 0 && px > 0 ? (sh * px * rate).toFixed(2) : "";
  }

  function resetFormDefaults(prefill = null) {
    appState.editingId = null;
    $("form-card-title").textContent = "체결 내역 기록";
    $("btn-submit-entry").textContent = "기록 저장";
    $("btn-cancel-edit").classList.add("hidden");

    const { price: curPx } = getExecPriceAndChg(appState.signal && appState.signal.snapshot);
    $("f-date").value = (prefill && prefill.date) || (appState.signal && appState.signal.snapshot.date) || new Date().toISOString().slice(0, 10);
    $("f-shares").value = prefill && prefill.shares ? String(prefill.shares) : "";
    $("f-price").value = prefill && prefill.price ? Number(prefill.price).toFixed(2) : curPx > 0 ? curPx.toFixed(2) : "";
    $("f-amount").value = "";
    $("f-init-shares").value = "";
    $("f-init-avg").value = "";
    $("f-init-cash").value = "";
    $("f-memo").value = "";
    if (prefill && prefill.type) appState.entryType = prefill.type;
    autoFillFee();
    syncFormFields();
  }

  function renderLogTab() {
    const ledger = appState.ledger;
    const tk = appState.settings.execTicker || "TQQQ";
    const yearSet = new Set(Object.keys(ledger.realizedByYear));
    const curYear = appState.signal ? String(appState.signal.snapshot.date).slice(0, 4) : String(new Date().getFullYear());
    yearSet.add(curYear);
    if (!yearSet.has(appState.taxYear)) appState.taxYear = curYear;
    const years = Array.from(yearSet).sort().reverse();
    const sel = $("tax-year-select");
    sel.innerHTML = "";
    for (const y of years) {
      const opt = document.createElement("option");
      opt.value = y;
      opt.textContent = y + "년";
      if (y === appState.taxYear) opt.selected = true;
      sel.appendChild(opt);
    }

    const tax = computeAnnualTax(ledger.realizedByYear[appState.taxYear] || 0, appState.settings.fxKrw, appState.settings.deductionKrw);
    const tu = $("tax-realized-usd");
    tu.textContent = fmtSignedUsd(tax.realizedUsd);
    tu.className = "val num " + (tax.realizedUsd > 0.005 ? "pos" : tax.realizedUsd < -0.005 ? "neg" : "");
    $("tax-realized-krw").textContent = fmtKrw(tax.realizedKrw);
    $("tax-est-krw").textContent = fmtKrw(tax.estTaxKrw);
    $("tax-rem-krw").textContent = tax.isOver ? `공제 초과 ${fmtKrw(tax.taxableKrw)}` : `공제 잔여 ${fmtKrw(tax.remainingKrw)}`;
    const fill = $("tax-progress-fill");
    fill.style.width = tax.usagePct.toFixed(1) + "%";
    fill.classList.toggle("over", tax.isOver);
    $("tax-progress-label").firstElementChild.textContent = `기본공제 소진율 ${tax.usagePct.toFixed(1)}%`;
    $("tax-fx-note").textContent = `환율 ${Number(appState.settings.fxKrw).toLocaleString("ko-KR")}원 · 공제 ${fmtKrw(appState.settings.deductionKrw)}`;

    const list = $("history-list");
    const rev = ledger.enriched.slice().reverse();
    $("history-count").textContent = `${rev.length}건`;
    list.innerHTML = "";
    if (!rev.length) {
      list.innerHTML = `<div class="muted small" style="text-align:center;padding:16px 0;">아직 기록된 내역이 없습니다. 위 폼에서 첫 기록을 추가하세요.</div>`;
      return;
    }

    const badgeMap = {
      buy: [`${tk} 매수`, "reentry"],
      sell: [`${tk} 매도`, "danger"],
      cash: ["외화수시RP", "neutral"],
      init: ["초기 잔고", "bull"],
    };
    const subMap = { deposit: "입금", interest: "RP이자", withdraw: "출금" };

    for (const e of rev) {
      const [bText, bCls] = badgeMap[e.type] || [e.type, "neutral"];
      let body = "";
      if (e.type === "buy" || e.type === "sell") {
        body = `${fmtShares(e.shares)}주 × ${fmtUsd(e.price)} <span class="muted">(수수료 ${fmtUsd(e.fee)})</span>`;
        if (e.realizedPnl !== null && e.realizedPnl !== undefined) {
          const pc = e.realizedPnl >= 0 ? "pos" : "neg";
          body += ` · 실현 <strong class="${pc}">${fmtSignedUsd(e.realizedPnl)}</strong>`;
        }
      } else if (e.type === "cash") {
        const sign = e.subtype === "withdraw" ? "-" : "+";
        const cls = e.subtype === "withdraw" ? "neg" : "pos";
        body = `${subMap[e.subtype] || e.subtype} <strong class="${cls}">${sign}${fmtUsd(e.amount)}</strong>`;
      } else {
        body = `${tk} ${fmtShares(e.shares)}주 (평단 ${fmtUsd(e.avgCost)}) · 외화RP ${fmtUsd(e.cashUsd)}`;
      }
      const memoHtml = e.memo ? `<div class="small muted" style="margin-top:3px;">${escapeHtml(e.memo)}</div>` : "";
      const item = document.createElement("div");
      item.className = "history-item num";
      item.innerHTML = `
        <div class="history-top">
          <span><strong>${e.date}</strong></span>
          <span class="badge ${bCls}">${bText}</span>
        </div>
        <div class="history-body">${body}</div>
        <div class="small muted" style="margin-top:4px;">잔고: ${tk} ${fmtShares(e.afterShares)}주 · 외화RP ${fmtUsd(e.afterCashUsd)}</div>
        ${memoHtml}
        <div class="history-actions">
          <button type="button" class="btn btn-sm" data-edit="${e.id}">수정</button>
          <button type="button" class="btn btn-danger btn-sm" data-del="${e.id}">삭제</button>
        </div>
      `;
      list.appendChild(item);
    }
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
  }

  function renderSettingsTab() {
    $("s-deadband").value = appState.settings.trimDeadbandPct;
    $("s-fee").value = appState.settings.feeRatePct;
    $("s-fx").value = appState.settings.fxKrw;
    $("s-deduction").value = appState.settings.deductionKrw;
    $("ov-enabled").checked = Boolean(appState.override.enabled);
    $("ov-peak").value = appState.override.peakPrice || "";
    $("ov-floor").value = appState.override.floorWeightPct !== null && appState.override.floorWeightPct !== undefined ? appState.override.floorWeightPct : "";
  }

  function switchTab(tabName) {
    appState.activeTab = tabName;
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
    $("tab-" + tabName).classList.add("active");
    if (tabName === "chart") renderCharts();
    else if (tabName === "signal" && appState.signal) drawConcaveCurve(getEffectiveSignal(appState.signal.snapshot).ddPct, getEffectiveSignal(appState.signal.snapshot).ratchetW);
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  function downloadBlob(content, filename, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  /* ---------------- Event Wiring ---------------- */

  function initEvents() {
    document.querySelectorAll(".nav-btn").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
    $("btn-refresh").addEventListener("click", () => fetchSignal(true));

    $("preview-deposit").addEventListener("input", (e) => {
      appState.depositPreviewUsd = Math.max(0, Number(e.target.value) || 0);
      renderSignalTab();
    });

    $("btn-go-init").addEventListener("click", () => {
      switchTab("log");
      resetFormDefaults({ type: "init" });
    });

    $("btn-go-log").addEventListener("click", () => {
      const a = appState._lastAction;
      switchTab("log");
      if (a && a.tradeSide === "buy") resetFormDefaults({ type: "buy", shares: a.estSharesInt > 0 ? a.estSharesInt : "" });
      else if (a && a.tradeSide === "sell") {
        const sh = a.code === "SELL_ALL" ? Number(a.estSharesExact.toFixed(4)) : a.estSharesInt;
        resetFormDefaults({ type: "sell", shares: sh > 0 ? sh : "" });
      } else resetFormDefaults({ type: "sell" });
    });

    $("btn-quick-clear-override").addEventListener("click", () => {
      appState.override = Object.assign({}, DEFAULT_OVERRIDE);
      saveOverride();
      renderAll();
      showToast("시장 기준 사이클로 복귀했습니다.");
    });

    document.querySelectorAll("#range-row .pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        appState.chartRange = Number(btn.dataset.range) || 0;
        document.querySelectorAll("#range-row .pill-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderCharts();
      });
    });

    $("btn-toggle-chart2").addEventListener("click", () => {
      appState.chart2Mode = appState.chart2Mode === "weight" ? "ndx" : "weight";
      drawSecondaryChart(getSlicedSeries());
    });

    attachCrosshair("chart-dd", drawDrawdownChart, 40, 10);
    attachCrosshair("chart-secondary", drawSecondaryChart, 42, 10);
    window.addEventListener("resize", () => {
      if (appState.activeTab === "chart") renderCharts();
      else if (appState.activeTab === "signal" && appState.signal) {
        const eff = getEffectiveSignal(appState.signal.snapshot);
        drawConcaveCurve(eff.ddPct, eff.ratchetW);
      }
    });

    document.querySelectorAll("#entry-type-group .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        appState.entryType = btn.dataset.type;
        syncFormFields();
      });
    });

    $("f-shares").addEventListener("input", () => { autoFillFee(); updateEntryPreview(); });
    $("f-price").addEventListener("input", () => { autoFillFee(); updateEntryPreview(); });
    ["f-date", "f-fee", "f-cash-subtype", "f-amount", "f-init-shares", "f-init-avg", "f-init-cash", "f-memo"].forEach((id) => {
      $(id).addEventListener("input", updateEntryPreview);
      $(id).addEventListener("change", updateEntryPreview);
    });
    $("btn-cancel-edit").addEventListener("click", () => resetFormDefaults());

    $("ledger-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const draft = collectDraftEntry();
      if (!draft.date) return showToast("날짜를 입력해 주세요.");
      if ((draft.type === "buy" || draft.type === "sell") && (draft.shares <= 0 || draft.price <= 0)) {
        return showToast("수량과 체결 단가를 0보다 크게 입력하세요.");
      }
      if (draft.type === "cash" && draft.amount <= 0) return showToast("금액을 0보다 크게 입력하세요.");

      if (appState.editingId) {
        const idx = appState.entries.findIndex((x) => x.id === appState.editingId);
        if (idx >= 0) {
          draft.id = appState.editingId;
          draft.createdAt = appState.entries[idx].createdAt || draft.createdAt;
          appState.entries[idx] = draft;
        }
        showToast("기록이 수정되었습니다.");
      } else {
        draft.id = "r_" + Date.now() + "_" + Math.random().toString(36).slice(2, 7);
        appState.entries.push(draft);
        showToast("기록이 저장되었습니다.");
      }
      saveEntries();
      resetFormDefaults();
      renderAll();
    });

    $("tax-year-select").addEventListener("change", (e) => {
      appState.taxYear = e.target.value;
      renderLogTab();
    });

    $("history-list").addEventListener("click", (e) => {
      const delId = e.target.dataset && e.target.dataset.del;
      const editId = e.target.dataset && e.target.dataset.edit;
      if (delId) {
        if (!confirm("이 기록을 삭제할까요? 이후 잔고와 실현손익이 자동 재계산됩니다.")) return;
        appState.entries = appState.entries.filter((x) => x.id !== delId);
        saveEntries();
        renderAll();
        showToast("삭제되었습니다.");
      } else if (editId) {
        const item = appState.entries.find((x) => x.id === editId);
        if (!item) return;
        appState.editingId = item.id;
        appState.entryType = item.type;
        $("form-card-title").textContent = "기록 수정";
        $("btn-submit-entry").textContent = "수정 저장";
        $("btn-cancel-edit").classList.remove("hidden");
        $("f-date").value = item.date;
        $("f-memo").value = item.memo || "";
        if (item.type === "buy" || item.type === "sell") {
          $("f-shares").value = item.shares;
          $("f-price").value = item.price;
          $("f-fee").value = item.fee;
        } else if (item.type === "cash") {
          $("f-cash-subtype").value = item.subtype || "deposit";
          $("f-amount").value = item.amount;
        } else {
          $("f-init-shares").value = item.shares;
          $("f-init-avg").value = item.avgCost;
          $("f-init-cash").value = item.cashUsd;
        }
        syncFormFields();
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    });

    document.querySelectorAll("#ticker-select-group .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        appState.settings.execTicker = btn.dataset.ticker;
        saveSettings();
        resetFormDefaults();
        renderAll();
        showToast(`실행 종목이 ${btn.dataset.ticker}(으)로 변경되었습니다.`);
      });
    });

    $("settings-form").addEventListener("submit", (e) => {
      e.preventDefault();
      appState.settings = Object.assign({}, appState.settings, {
        trimDeadbandPct: Math.max(0, Math.min(40, Number($("s-deadband").value) || 0)),
        feeRatePct: Math.max(0, Math.min(2, Number($("s-fee").value) || 0)),
        fxKrw: Math.max(1, Number($("s-fx").value) || 1400),
        deductionKrw: Math.max(0, Number($("s-deduction").value) || 2500000),
      });
      saveSettings();
      renderAll();
      showToast("설정이 저장되었습니다.");
    });

    $("override-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const enabled = $("ov-enabled").checked;
      const pk = $("ov-peak").value !== "" ? Number($("ov-peak").value) : null;
      const fl = $("ov-floor").value !== "" ? Number($("ov-floor").value) : null;
      appState.override = {
        enabled,
        peakPrice: pk && pk > 0 ? pk : null,
        floorWeightPct: fl !== null && fl >= 0 && fl <= 100 ? fl : null,
      };
      saveOverride();
      renderAll();
      showToast(enabled ? "개인 사이클 기준점을 적용했습니다." : "시장 기준 사이클을 사용합니다.");
    });

    $("btn-clear-override").addEventListener("click", () => {
      appState.override = Object.assign({}, DEFAULT_OVERRIDE);
      saveOverride();
      renderAll();
      showToast("시장 기준 사이클로 복귀했습니다.");
    });

    $("btn-export-json").addEventListener("click", () => {
      const stamp = new Date().toISOString().slice(0, 10);
      const data = JSON.stringify({
        version: 1,
        strategy: "ratchet-15-30-30",
        exportedAt: new Date().toISOString(),
        settings: appState.settings,
        override: appState.override,
        entries: appState.entries,
      }, null, 2);
      downloadBlob(data, `ratchet1530_backup_${stamp}.json`, "application/json");
      showToast("JSON 백업 파일을 저장했습니다.");
    });

    $("btn-import-json").addEventListener("click", () => $("file-import-json").click());
    $("file-import-json").addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const parsed = JSON.parse(String(reader.result));
          if (!parsed || !Array.isArray(parsed.entries)) throw new Error("유효하지 않은 백업 형식");
          appState.entries = parsed.entries;
          if (parsed.settings && typeof parsed.settings === "object") {
            appState.settings = Object.assign({}, DEFAULT_SETTINGS, parsed.settings);
          }
          if (parsed.override && typeof parsed.override === "object") {
            appState.override = Object.assign({}, DEFAULT_OVERRIDE, parsed.override);
          }
          saveEntries();
          saveSettings();
          saveOverride();
          renderAll();
          showToast(`복원 완료 (${appState.entries.length}건)`);
        } catch (err) {
          showToast("복원 실패: " + err.message);
        } finally {
          e.target.value = "";
        }
      };
      reader.readAsText(file, "utf-8");
    });

    $("btn-export-csv").addEventListener("click", () => {
      const stamp = new Date().toISOString().slice(0, 10);
      const csv = exportCsv(appState.ledger.enriched, appState.settings.execTicker || "TQQQ");
      downloadBlob(csv, `ratchet1530_log_${stamp}.csv`, "text/csv;charset=utf-8");
      showToast("CSV 파일을 저장했습니다.");
    });

    $("btn-reset-all").addEventListener("click", () => {
      if (!confirm("Ratchet PWA의 모든 매매일지와 설정을 초기화할까요?")) return;
      appState.entries = [];
      appState.settings = Object.assign({}, DEFAULT_SETTINGS);
      appState.override = Object.assign({}, DEFAULT_OVERRIDE);
      saveEntries();
      saveSettings();
      saveOverride();
      resetFormDefaults();
      renderAll();
      showToast("초기화되었습니다.");
    });
  }

  function registerSW() {
    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("./sw.js").catch(() => {});
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    loadStorage();
    appState.ledger = replayLedger(appState.entries);
    initEvents();
    resetFormDefaults();
    renderAll();
    fetchSignal(false);
    registerSW();
  });
})(typeof globalThis !== "undefined" ? globalThis : window);
