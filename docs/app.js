/* BandPass 200D Android PWA — pure vanilla ES6 (zero external deps) */
(function (root) {
  "use strict";

  const STORAGE_KEY_ENTRIES = "bp200_entries_v1";
  const STORAGE_KEY_SETTINGS = "bp200_settings_v1";
  const SIGNAL_URL = "./data/signal.json";
  const EPS = 1e-8;

  const DEFAULT_SETTINGS = {
    deadbandPct: 20,
    feeRatePct: 0.07,
    fxKrw: 1400,
    deductionKrw: 2500000,
  };

  /* ---------------- Pure financial / ledger helpers (unit-testable) ---------------- */

  function compareEntries(a, b) {
    if (a.date !== b.date) return a.date < b.date ? -1 : 1;
    // Ensure init entries run before trades/cash on the same day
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
        const gross = sh * px;
        const totalCost = gross + fee;
        if (totalCost > cashUsd + 1e-4) {
          warning = "매수 금액이 현재 외화수시RP 잔고를 초과합니다.";
        }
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
        const basisSold = sh * avgCost;
        realizedPnl = proceedsNet - basisSold;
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

  function evaluateDeadbandAction({
    shares,
    cashUsd,
    tqqqPrice,
    targetWeightPct,
    deadbandPct = 20,
    feeRatePct = 0.07,
    depositUsd = 0,
  }) {
    const sh = Math.max(0, Number(shares) || 0);
    const cash = Number(cashUsd) || 0;
    const dep = Math.max(0, Number(depositUsd) || 0);
    const px = Math.max(0, Number(tqqqPrice) || 0);
    const wTgt = Math.max(0, Math.min(100, Number(targetWeightPct) || 0));
    const db = Math.max(0, Number(deadbandPct) || 0);
    const feeRate = Math.max(0, Number(feeRatePct) || 0) / 100;

    const effCash = cash + dep;
    const tqqqVal = sh * px;
    const totalVal = tqqqVal + effCash;

    if (px <= 0 || totalVal <= 1e-6) {
      return {
        code: "NO_HOLDINGS",
        label: "보유 잔고 없음",
        tone: "hold",
        reason: "매매일지 탭에서 초기 잔고 또는 외화수시RP 입금을 입력하면 자동 판정됩니다.",
        wCur: 0,
        wTgt,
        diffPct: wTgt,
        tradeSide: null,
        tradeUsd: 0,
        estFeeUsd: 0,
        estSharesExact: 0,
        estSharesInt: 0,
        cashDeltaUsd: 0,
        totalVal: 0,
        tqqqVal: 0,
        effCash: 0,
      };
    }

    const wCur = (tqqqVal / totalVal) * 100;
    const diffPct = wTgt - wCur;
    const absDiff = Math.abs(diffPct);

    let code = "HOLD";
    let label = "관망 (HOLD)";
    let tone = "hold";
    let reason = `현재 비중(${wCur.toFixed(1)}%)과 목표 비중(${wTgt.toFixed(1)}%)의 괴리가 ${absDiff.toFixed(1)}%p로 데드밴드(±${db.toFixed(0)}%p) 이내입니다.`;
    let tradeSide = null;

    if (wTgt <= 0.001 && wCur > 0.5) {
      code = "SELL_ALL";
      label = "전량 매도 (0% 경계)";
      tone = "sell";
      reason = "이격도가 0% 경계(100 이하 또는 117 이상)에 도달하여 데드밴드와 무관하게 TQQQ 전량을 외화수시RP로 전환합니다.";
      tradeSide = "sell";
    } else if (wTgt >= 99.999 && wCur < 99.5) {
      code = "BUY_ALL";
      label = "전량 매수 (100% 경계)";
      tone = "buy";
      reason = "이격도가 100% 풀투자 구간(105~112)에 있어 데드밴드와 무관하게 외화수시RP 가용액을 TQQQ로 투입합니다.";
      tradeSide = "buy";
    } else if (wTgt > 0.001 && wTgt < 99.999 && absDiff >= db) {
      if (diffPct > 0) {
        code = "REBALANCE_BUY";
        label = "비중 확대 (매수)";
        tone = "buy";
        reason = `목표 비중이 현재보다 +${absDiff.toFixed(1)}%p 높아 데드밴드(+${db.toFixed(0)}%p)를 돌파했습니다.`;
        tradeSide = "buy";
      } else {
        code = "REBALANCE_SELL";
        label = "비중 축소 (매도)";
        tone = "sell";
        reason = `목표 비중이 현재보다 -${absDiff.toFixed(1)}%p 낮아 데드밴드(-${db.toFixed(0)}%p)를 돌파했습니다.`;
        tradeSide = "sell";
      }
    }

    let tradeUsd = 0;
    let estFeeUsd = 0;
    let estSharesExact = 0;
    let estSharesInt = 0;
    let cashDeltaUsd = 0;

    if (tradeSide === "buy") {
      if (code === "BUY_ALL") {
        // Reserve buy fee so cash doesn't go negative
        tradeUsd = Math.max(0, effCash / (1 + feeRate));
      } else {
        const targetVal = totalVal * (wTgt / 100);
        const maxBuy = Math.max(0, effCash / (1 + feeRate));
        tradeUsd = Math.min(Math.max(0, targetVal - tqqqVal), maxBuy);
      }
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
        const targetVal = totalVal * (wTgt / 100);
        tradeUsd = Math.min(tqqqVal, Math.max(0, tqqqVal - targetVal));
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
      wTgt,
      diffPct,
      tradeSide,
      tradeUsd,
      estFeeUsd,
      estSharesExact,
      estSharesInt,
      cashDeltaUsd,
      totalVal,
      tqqqVal,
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

  function exportCsv(enrichedEntries) {
    const header = [
      "날짜",
      "유형",
      "세부구분",
      "수량(주)",
      "단가($)",
      "금액($)",
      "수수료($)",
      "실현손익($)",
      "거래후_TQQQ(주)",
      "거래후_평단($)",
      "거래후_외화RP($)",
      "메모",
    ];
    const typeLabel = {
      buy: "TQQQ 매수",
      sell: "TQQQ 매도",
      cash: "외화수시RP",
      init: "초기 잔고",
    };
    const subLabel = {
      deposit: "입금",
      interest: "RP이자",
      withdraw: "출금",
    };
    const lines = [header.map(csvCell).join(",")];
    for (const e of enrichedEntries || []) {
      lines.push(
        [
          e.date,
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

  // CommonJS export for deterministic Node.js unit checks
  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      DEFAULT_SETTINGS,
      replayLedger,
      evaluateDeadbandAction,
      computeAnnualTax,
      exportCsv,
    };
  }

  // Stop here when running outside a browser (e.g. Node.js tests)
  if (typeof document === "undefined" || typeof window === "undefined") {
    return;
  }

  /* ---------------- Browser App State & Helpers ---------------- */

  const appState = {
    signal: null,
    entries: [],
    settings: Object.assign({}, DEFAULT_SETTINGS),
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
    } catch (_) {
      appState.entries = [];
    }
    try {
      const rawS = localStorage.getItem(STORAGE_KEY_SETTINGS);
      if (rawS) {
        const parsed = JSON.parse(rawS);
        if (parsed && typeof parsed === "object") {
          appState.settings = Object.assign({}, DEFAULT_SETTINGS, parsed);
        }
      }
    } catch (_) {
      appState.settings = Object.assign({}, DEFAULT_SETTINGS);
    }
  }

  function saveEntries() {
    localStorage.setItem(STORAGE_KEY_ENTRIES, JSON.stringify(appState.entries));
    appState.ledger = replayLedger(appState.entries);
  }

  function saveSettings() {
    localStorage.setItem(STORAGE_KEY_SETTINGS, JSON.stringify(appState.settings));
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
      if (data && data.snapshot && data.snapshot.date) {
        const sigYear = String(data.snapshot.date).slice(0, 4);
        if (!appState.entries.length) appState.taxYear = sigYear;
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
    renderHeader();
    renderSignalTab();
    renderLogTab();
    renderSettingsTab();
    if (appState.activeTab === "chart") renderCharts();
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
    const tqqqPrice = snap ? Number(snap.tqqq_close) : 0;

    const totalAssetNoDep = ledger.shares * tqqqPrice + ledger.cashUsd;
    $("empty-holdings-banner").classList.toggle("hidden", totalAssetNoDep > 1e-6);

    if (!snap) return;

    const action = evaluateDeadbandAction({
      shares: ledger.shares,
      cashUsd: ledger.cashUsd,
      tqqqPrice,
      targetWeightPct: snap.target_weight_pct,
      deadbandPct: settings.deadbandPct,
      feeRatePct: settings.feeRatePct,
      depositUsd: appState.depositPreviewUsd,
    });

    const heroCard = $("hero-card");
    heroCard.classList.remove("action-buy", "action-sell", "action-hold");
    heroCard.classList.add(action.tone === "buy" ? "action-buy" : action.tone === "sell" ? "action-sell" : "action-hold");

    $("hero-rule-label").textContent = `Daily + ${settings.deadbandPct}% Deadband 판정`;
    $("hero-action-text").textContent = action.label;
    $("hero-reason-text").textContent = action.reason;
    const zBadge = $("hero-zone-badge");
    zBadge.textContent = snap.zone.label;
    zBadge.className = "badge " + snap.zone.level;

    $("hero-w-cur").textContent = action.totalVal > 0 ? fmtPct(action.wCur, false, 1) : "-";
    $("hero-w-tgt").textContent = fmtPct(action.wTgt, false, 1);
    $("hero-w-diff").textContent = action.totalVal > 0 ? fmtPct(action.diffPct, true, 1).replace("%", "%p") : "-";
    $("hero-db-sub").textContent = `기준 ±${settings.deadbandPct}%p`;

    if (action.tradeSide === "buy") {
      $("order-summary").textContent = `TQQQ 매수 ${fmtUsd(action.tradeUsd)}`;
      $("order-summary").className = "pos";
      $("order-shares").textContent = `약 ${action.estSharesExact.toFixed(2)}주 (정수 ${action.estSharesInt}주)`;
      $("order-cash").textContent = `${fmtSignedUsd(action.cashDeltaUsd)} (수수료 ${fmtUsd(action.estFeeUsd)})`;
    } else if (action.tradeSide === "sell") {
      $("order-summary").textContent = `TQQQ 매도 ${fmtUsd(action.tradeUsd)}`;
      $("order-summary").className = "neg";
      $("order-shares").textContent =
        action.code === "SELL_ALL"
          ? `전량 ${fmtShares(action.estSharesExact)}주`
          : `약 ${action.estSharesExact.toFixed(2)}주 (정수 ${action.estSharesInt}주)`;
      $("order-cash").textContent = `${fmtSignedUsd(action.cashDeltaUsd)} (수수료 ${fmtUsd(action.estFeeUsd)})`;
    } else {
      $("order-summary").textContent = "매매 없음";
      $("order-summary").className = "muted";
      $("order-shares").textContent = "-";
      $("order-cash").textContent = "-";
    }

    // Store suggested action for 1-tap jump to trade log
    appState._lastAction = action;

    // Portfolio summary strip
    const tqqqVal = ledger.shares * tqqqPrice;
    const totalVal = tqqqVal + ledger.cashUsd;
    const wTqqq = totalVal > 0 ? (tqqqVal / totalVal) * 100 : 0;
    const wCash = totalVal > 0 ? (ledger.cashUsd / totalVal) * 100 : 0;
    const unreal = ledger.shares > EPS ? tqqqVal - ledger.shares * ledger.avgCost : 0;
    const unrealPct = ledger.shares > EPS && ledger.avgCost > 0 ? (tqqqPrice / ledger.avgCost - 1) * 100 : 0;
    const curYear = String(snap.date).slice(0, 4);
    const realizedYear = ledger.realizedByYear[curYear] || 0;

    $("portfolio-total-label").textContent = `총 자산 ${fmtUsd(totalVal)}`;
    $("pf-tqqq-val").textContent = fmtUsd(tqqqVal);
    $("pf-tqqq-sub").textContent = `${fmtShares(ledger.shares)}주 · 비중 ${wTqqq.toFixed(1)}%`;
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

    // Market Signal Card
    $("sig-streak").textContent = `현재 구간 ${snap.streak_days}거래일째`;
    $("sig-qqq-close").textContent = fmtUsd(snap.qqq_close);
    $("sig-qqq-sub").textContent = `SMA200 ${fmtUsd(snap.sma200)} · 전일 ${fmtPct(snap.qqq_1d_pct, true, 2)}`;
    $("sig-disp").textContent = snap.disparity.toFixed(2);
    const dispDeltaSign = snap.disp_delta > 0 ? "+" : "";
    $("sig-disp-sub").textContent = `전일 대비 ${dispDeltaSign}${snap.disp_delta.toFixed(2)} (전일 ${snap.prev_disparity.toFixed(2)})`;
    $("sig-tqqq-close").textContent = fmtUsd(snap.tqqq_close);
    const tcEl = $("sig-tqqq-chg");
    tcEl.textContent = `전일 ${fmtPct(snap.tqqq_1d_pct, true, 2)}`;
    tcEl.className = "num " + (snap.tqqq_1d_pct >= 0 ? "pos" : "neg");

    // Band meter bar maps disparity [95, 122] -> [0%, 100%]
    const minD = 95;
    const maxD = 122;
    const pinPct = Math.max(2, Math.min(98, ((snap.disparity - minD) / (maxD - minD)) * 100));
    $("band-pin").style.left = pinPct.toFixed(2) + "%";

    // Boundary chips
    const grid = $("boundary-grid");
    grid.innerHTML = "";
    for (const b of snap.boundaries || []) {
      const chip = document.createElement("div");
      chip.className = "boundary-chip";
      const cls = b.pct_diff >= 0 ? "pos" : "neg";
      chip.innerHTML = `
        <div class="top">
          <span>${b.label} (${b.threshold})</span>
          <span class="num ${cls}">${b.pct_diff >= 0 ? "+" : ""}${b.pct_diff.toFixed(2)}%</span>
        </div>
        <div class="price num">${fmtUsd(b.trigger_price)}</div>
      `;
      grid.appendChild(chip);
    }
  }

  /* ---------------- Charts (Canvas, DPR-scaled, touch crosshair) ---------------- */

  function getSlicedSeries() {
    if (!appState.signal || !appState.signal.series) return null;
    const s = appState.signal.series;
    const n = s.dates.length;
    const count = appState.chartRange > 0 ? Math.min(n, appState.chartRange) : n;
    const start = n - count;
    return {
      dates: s.dates.slice(start),
      qqq: s.qqq.slice(start),
      sma200: s.sma200.slice(start),
      disparity: s.disparity.slice(start),
      target_weight_pct: s.target_weight_pct.slice(start),
      tqqq: s.tqqq.slice(start),
    };
  }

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

  function drawDisparityChart(sl, hoverIdx = null) {
    const canvas = $("chart-disparity");
    if (!sl || !sl.dates.length) return;
    const { ctx, w, h } = setupCanvas(canvas);
    const pad = { l: 38, r: 10, t: 14, b: 22 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const vals = sl.disparity;
    const minV = Math.min(94, ...vals) - 1.5;
    const maxV = Math.max(121, ...vals) + 1.5;
    const xOf = (i) => pad.l + (sl.dates.length === 1 ? pw / 2 : (i / (sl.dates.length - 1)) * pw);
    const yOf = (v) => pad.t + (1 - (v - minV) / (maxV - minV)) * ph;

    ctx.clearRect(0, 0, w, h);

    // Shaded bandpass zones
    const fillZone = (lo, hi, color) => {
      const y1 = Math.max(pad.t, yOf(hi));
      const y2 = Math.min(pad.t + ph, yOf(lo));
      if (y2 > y1) {
        ctx.fillStyle = color;
        ctx.fillRect(pad.l, y1, pw, y2 - y1);
      }
    };
    fillZone(105, 112, "rgba(16, 185, 129, 0.14)");
    fillZone(100, 105, "rgba(245, 158, 11, 0.10)");
    fillZone(112, 117, "rgba(245, 158, 11, 0.10)");

    // Dashed threshold lines
    ctx.font = "10px sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const [thr, col] of [
      [100, "rgba(239,68,68,0.65)"],
      [105, "rgba(16,185,129,0.65)"],
      [112, "rgba(16,185,129,0.65)"],
      [117, "rgba(239,68,68,0.65)"],
    ]) {
      const y = yOf(thr);
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + pw, y);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "#94a3b8";
      ctx.fillText(String(thr), pad.l - 5, y);
    }

    // Disparity line
    ctx.strokeStyle = "#38d9a9";
    ctx.lineWidth = 1.9;
    ctx.beginPath();
    for (let i = 0; i < vals.length; i++) {
      const x = xOf(i);
      const y = yOf(vals[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // User trade markers (buy ▲ / sell ▼)
    const dateIdx = new Map();
    sl.dates.forEach((d, i) => dateIdx.set(d, i));
    for (const e of appState.entries) {
      if (e.type !== "buy" && e.type !== "sell") continue;
      const idx = dateIdx.get(e.date);
      if (idx === undefined) continue;
      const x = xOf(idx);
      const y = yOf(vals[idx]);
      ctx.fillStyle = e.type === "buy" ? "#10b981" : "#ef4444";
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

    // X-axis labels
    ctx.fillStyle = "#64748b";
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillText(sl.dates[0].slice(2), pad.l, pad.t + ph + 6);
    ctx.textAlign = "right";
    ctx.fillText(sl.dates[sl.dates.length - 1].slice(2), pad.l + pw, pad.t + ph + 6);

    // Crosshair
    const tt = $("tt-disparity");
    if (hoverIdx !== null && hoverIdx >= 0 && hoverIdx < sl.dates.length) {
      const hx = xOf(hoverIdx);
      const hy = yOf(vals[hoverIdx]);
      ctx.strokeStyle = "rgba(226,232,240,0.45)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, pad.t);
      ctx.lineTo(hx, pad.t + ph);
      ctx.stroke();
      ctx.fillStyle = "#f8fafc";
      ctx.beginPath();
      ctx.arc(hx, hy, 4, 0, Math.PI * 2);
      ctx.fill();
      tt.textContent = `${sl.dates[hoverIdx]} · 이격도 ${vals[hoverIdx].toFixed(2)} · 목표 ${sl.target_weight_pct[hoverIdx].toFixed(1)}%`;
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
      $("chart2-title").textContent = "이론 목표 비중 (TQQQ %)";
      $("btn-toggle-chart2").textContent = "QQQ/SMA 보기";
      const vals = sl.target_weight_pct;
      const yOf = (v) => pad.t + (1 - v / 100) * ph;

      ctx.strokeStyle = "rgba(42,60,95,0.65)";
      ctx.lineWidth = 1;
      ctx.font = "10px sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (const lv of [0, 50, 100]) {
        const y = yOf(lv);
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(pad.l + pw, y);
        ctx.stroke();
        ctx.fillStyle = "#94a3b8";
        ctx.fillText(lv + "%", pad.l - 5, y);
      }

      ctx.beginPath();
      ctx.moveTo(xOf(0), yOf(0));
      for (let i = 0; i < vals.length; i++) ctx.lineTo(xOf(i), yOf(vals[i]));
      ctx.lineTo(xOf(vals.length - 1), yOf(0));
      ctx.closePath();
      ctx.fillStyle = "rgba(56, 189, 248, 0.22)";
      ctx.fill();

      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      for (let i = 0; i < vals.length; i++) {
        if (i === 0) ctx.moveTo(xOf(i), yOf(vals[i]));
        else ctx.lineTo(xOf(i), yOf(vals[i]));
      }
      ctx.stroke();

      if (hoverIdx !== null && hoverIdx >= 0 && hoverIdx < sl.dates.length) {
        const hx = xOf(hoverIdx);
        ctx.strokeStyle = "rgba(226,232,240,0.45)";
        ctx.beginPath();
        ctx.moveTo(hx, pad.t);
        ctx.lineTo(hx, pad.t + ph);
        ctx.stroke();
        tt.textContent = `${sl.dates[hoverIdx]} · 목표 비중 ${vals[hoverIdx].toFixed(1)}% · TQQQ ${fmtUsd(sl.tqqq[hoverIdx])}`;
        tt.classList.remove("hidden");
      } else {
        tt.classList.add("hidden");
      }
    } else {
      $("chart2-title").textContent = "QQQ 종가 vs 200D SMA";
      $("btn-toggle-chart2").textContent = "목표 비중 보기";
      const allV = sl.qqq.concat(sl.sma200);
      const minV = Math.min(...allV) * 0.96;
      const maxV = Math.max(...allV) * 1.04;
      const yOf = (v) => pad.t + (1 - (v - minV) / (maxV - minV)) * ph;

      ctx.font = "10px sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (let k = 0; k <= 2; k++) {
        const val = minV + ((maxV - minV) * k) / 2;
        const y = yOf(val);
        ctx.strokeStyle = "rgba(42,60,95,0.55)";
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(pad.l + pw, y);
        ctx.stroke();
        ctx.fillStyle = "#94a3b8";
        ctx.fillText("$" + Math.round(val), pad.l - 5, y);
      }

      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      for (let i = 0; i < sl.sma200.length; i++) {
        if (i === 0) ctx.moveTo(xOf(i), yOf(sl.sma200[i]));
        else ctx.lineTo(xOf(i), yOf(sl.sma200[i]));
      }
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.strokeStyle = "#eef2ff";
      ctx.lineWidth = 1.7;
      ctx.beginPath();
      for (let i = 0; i < sl.qqq.length; i++) {
        if (i === 0) ctx.moveTo(xOf(i), yOf(sl.qqq[i]));
        else ctx.lineTo(xOf(i), yOf(sl.qqq[i]));
      }
      ctx.stroke();

      if (hoverIdx !== null && hoverIdx >= 0 && hoverIdx < sl.dates.length) {
        const hx = xOf(hoverIdx);
        ctx.strokeStyle = "rgba(226,232,240,0.45)";
        ctx.beginPath();
        ctx.moveTo(hx, pad.t);
        ctx.lineTo(hx, pad.t + ph);
        ctx.stroke();
        tt.textContent = `${sl.dates[hoverIdx]} · QQQ ${fmtUsd(sl.qqq[hoverIdx])} · SMA ${fmtUsd(sl.sma200[hoverIdx])}`;
        tt.classList.remove("hidden");
      } else {
        tt.classList.add("hidden");
      }
    }

    ctx.fillStyle = "#64748b";
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillText(sl.dates[0].slice(2), pad.l, pad.t + ph + 6);
    ctx.textAlign = "right";
    ctx.fillText(sl.dates[sl.dates.length - 1].slice(2), pad.l + pw, pad.t + ph + 6);
  }

  function renderCharts() {
    const sl = getSlicedSeries();
    drawDisparityChart(sl);
    drawSecondaryChart(sl);
    renderRecentTable();
  }

  function renderRecentTable() {
    const rows = (appState.signal && appState.signal.recent_rows) || [];
    const tbody = $("recent-tbody");
    tbody.innerHTML = "";
    for (const r of rows) {
      const tr = document.createElement("tr");
      tr.className = "num";
      tr.innerHTML = `
        <td>${r.date.slice(2)}</td>
        <td>${fmtUsd(r.qqq_close)}</td>
        <td class="muted">${fmtUsd(r.sma200)}</td>
        <td><strong>${r.disparity.toFixed(2)}</strong></td>
        <td>${r.target_weight_pct.toFixed(0)}%</td>
        <td>${fmtUsd(r.tqqq_close)}</td>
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
      const clamped = Math.max(0, Math.min(1, rel));
      const idx = Math.round(clamped * (sl.dates.length - 1));
      drawFn(sl, idx);
    };
    canvas.addEventListener("pointerdown", (e) => handle(e.clientX));
    canvas.addEventListener("pointermove", (e) => {
      if (e.buttons > 0 || e.pointerType === "mouse") handle(e.clientX);
    });
    canvas.addEventListener("pointerup", () => drawFn(getSlicedSeries(), null));
    canvas.addEventListener("pointerleave", () => drawFn(getSlicedSeries(), null));
  }

  /* ---------------- Trade Log & Tax Tab ---------------- */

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
    const base = {
      id: appState.editingId || "draft",
      type: appState.entryType,
      date,
      memo,
      createdAt: Date.now(),
    };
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
    const box = $("entry-preview");
    const draft = collectDraftEntry();
    const others = appState.editingId
      ? appState.entries.filter((e) => e.id !== appState.editingId)
      : appState.entries;
    const sim = replayLedger(others.concat([draft]));
    const draftOut = sim.enriched.find((e) => e.id === draft.id) || {};
    const snap = appState.signal && appState.signal.snapshot;
    const px = draft.price > 0 ? draft.price : snap ? snap.tqqq_close : 0;
    const tot = sim.shares * px + sim.cashUsd;
    const wt = tot > 0 ? ((sim.shares * px) / tot) * 100 : 0;

    let rows = `
      <div class="preview-row"><span class="muted">저장 후 TQQQ</span><span>${fmtShares(sim.shares)}주 (평단 ${sim.shares > EPS ? fmtUsd(sim.avgCost) : "-"})</span></div>
      <div class="preview-row"><span class="muted">저장 후 외화수시RP</span><span>${fmtUsd(sim.cashUsd)}</span></div>
      <div class="preview-row"><span class="muted">저장 후 TQQQ 비중</span><span>${wt.toFixed(1)}%</span></div>
    `;
    if (draft.type === "sell" && draftOut.realizedPnl !== null && draftOut.realizedPnl !== undefined) {
      const cls = draftOut.realizedPnl >= 0 ? "pos" : "neg";
      rows += `<div class="preview-row"><span class="muted">이번 매도 실현손익</span><strong class="${cls}">${fmtSignedUsd(draftOut.realizedPnl)}</strong></div>`;
    }
    if (draftOut.warning) {
      rows += `<div class="preview-row"><span class="neg">⚠ ${draftOut.warning}</span></div>`;
    }
    box.innerHTML = rows;
  }

  function autoFillFee() {
    const sh = Number($("f-shares").value) || 0;
    const px = Number($("f-price").value) || 0;
    const rate = (Number(appState.settings.feeRatePct) || 0) / 100;
    if (sh > 0 && px > 0) {
      $("f-fee").value = (sh * px * rate).toFixed(2);
    } else {
      $("f-fee").value = "";
    }
  }

  function resetFormDefaults(prefill = null) {
    appState.editingId = null;
    $("form-card-title").textContent = "체결 내역 기록";
    $("btn-submit-entry").textContent = "기록 저장";
    $("btn-cancel-edit").classList.add("hidden");

    const defDate =
      (prefill && prefill.date) ||
      (appState.signal && appState.signal.snapshot.date) ||
      new Date().toISOString().slice(0, 10);
    $("f-date").value = defDate;
    $("f-shares").value = prefill && prefill.shares ? String(prefill.shares) : "";
    $("f-price").value =
      prefill && prefill.price
        ? Number(prefill.price).toFixed(2)
        : appState.signal
        ? Number(appState.signal.snapshot.tqqq_close).toFixed(2)
        : "";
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
    // Year selector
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

    const tax = computeAnnualTax(
      ledger.realizedByYear[appState.taxYear] || 0,
      appState.settings.fxKrw,
      appState.settings.deductionKrw
    );
    const tu = $("tax-realized-usd");
    tu.textContent = fmtSignedUsd(tax.realizedUsd);
    tu.className = "val num " + (tax.realizedUsd > 0.005 ? "pos" : tax.realizedUsd < -0.005 ? "neg" : "");
    $("tax-realized-krw").textContent = fmtKrw(tax.realizedKrw);
    $("tax-est-krw").textContent = fmtKrw(tax.estTaxKrw);
    $("tax-rem-krw").textContent = tax.isOver
      ? `공제 초과 ${fmtKrw(tax.taxableKrw)}`
      : `공제 잔여 ${fmtKrw(tax.remainingKrw)}`;
    const fill = $("tax-progress-fill");
    fill.style.width = tax.usagePct.toFixed(1) + "%";
    fill.classList.toggle("over", tax.isOver);
    $("tax-progress-label").firstElementChild.textContent = `기본공제 소진율 ${tax.usagePct.toFixed(1)}%`;
    $("tax-fx-note").textContent = `환율 ${Number(appState.settings.fxKrw).toLocaleString("ko-KR")}원 · 공제 ${fmtKrw(appState.settings.deductionKrw)}`;

    // History list (newest first)
    const list = $("history-list");
    const rev = ledger.enriched.slice().reverse();
    $("history-count").textContent = `${rev.length}건`;
    list.innerHTML = "";
    if (!rev.length) {
      list.innerHTML = `<div class="muted small" style="text-align:center;padding:16px 0;">아직 기록된 내역이 없습니다. 위 폼에서 첫 기록을 추가하세요.</div>`;
      return;
    }

    const badgeMap = {
      buy: ["TQQQ 매수", "bull"],
      sell: ["TQQQ 매도", "danger"],
      cash: ["외화수시RP", "hold"],
      init: ["초기 잔고", "neutral"],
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
      } else if (e.type === "init") {
        body = `TQQQ ${fmtShares(e.shares)}주 (평단 ${fmtUsd(e.avgCost)}) · 외화RP ${fmtUsd(e.cashUsd)}`;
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
        <div class="small muted" style="margin-top:4px;">잔고: TQQQ ${fmtShares(e.afterShares)}주 · 외화RP ${fmtUsd(e.afterCashUsd)}</div>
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
    $("s-deadband").value = appState.settings.deadbandPct;
    $("s-fee").value = appState.settings.feeRatePct;
    $("s-fx").value = appState.settings.fxKrw;
    $("s-deduction").value = appState.settings.deductionKrw;
  }

  function switchTab(tabName) {
    appState.activeTab = tabName;
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
    $("tab-" + tabName).classList.add("active");
    if (tabName === "chart") renderCharts();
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
    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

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
      if (a && a.tradeSide === "buy") {
        resetFormDefaults({ type: "buy", shares: a.estSharesInt > 0 ? a.estSharesInt : "" });
      } else if (a && a.tradeSide === "sell") {
        const sh = a.code === "SELL_ALL" ? Number(a.estSharesExact.toFixed(4)) : a.estSharesInt;
        resetFormDefaults({ type: "sell", shares: sh > 0 ? sh : "" });
      } else {
        resetFormDefaults({ type: "buy" });
      }
    });

    // Charts
    document.querySelectorAll("#range-row .pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        appState.chartRange = Number(btn.dataset.range) || 0;
        document.querySelectorAll("#range-row .pill-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderCharts();
      });
    });

    $("btn-toggle-chart2").addEventListener("click", () => {
      appState.chart2Mode = appState.chart2Mode === "weight" ? "qqq" : "weight";
      drawSecondaryChart(getSlicedSeries());
    });

    attachCrosshair("chart-disparity", drawDisparityChart, 38, 10);
    attachCrosshair("chart-secondary", drawSecondaryChart, 42, 10);
    window.addEventListener("resize", () => {
      if (appState.activeTab === "chart") renderCharts();
    });

    // Ledger form
    document.querySelectorAll("#entry-type-group .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        appState.entryType = btn.dataset.type;
        syncFormFields();
      });
    });

    $("f-shares").addEventListener("input", () => {
      autoFillFee();
      updateEntryPreview();
    });
    $("f-price").addEventListener("input", () => {
      autoFillFee();
      updateEntryPreview();
    });
    ["f-date", "f-fee", "f-cash-subtype", "f-amount", "f-init-shares", "f-init-avg", "f-init-cash", "f-memo"].forEach((id) => {
      $(id).addEventListener("input", updateEntryPreview);
      $(id).addEventListener("change", updateEntryPreview);
    });

    $("btn-cancel-edit").addEventListener("click", () => resetFormDefaults());

    $("ledger-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const draft = collectDraftEntry();
      if (!draft.date) {
        showToast("날짜를 입력해 주세요.");
        return;
      }
      if ((draft.type === "buy" || draft.type === "sell") && (draft.shares <= 0 || draft.price <= 0)) {
        showToast("수량과 체결 단가를 0보다 크게 입력하세요.");
        return;
      }
      if (draft.type === "cash" && draft.amount <= 0) {
        showToast("금액을 0보다 크게 입력하세요.");
        return;
      }

      if (appState.editingId) {
        const idx = appState.entries.findIndex((x) => x.id === appState.editingId);
        if (idx >= 0) {
          draft.id = appState.editingId;
          draft.createdAt = appState.entries[idx].createdAt || draft.createdAt;
          appState.entries[idx] = draft;
        }
        showToast("기록이 수정되었습니다.");
      } else {
        draft.id = "e_" + Date.now() + "_" + Math.random().toString(36).slice(2, 7);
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

    // Settings
    $("settings-form").addEventListener("submit", (e) => {
      e.preventDefault();
      appState.settings = {
        deadbandPct: Math.max(0, Math.min(50, Number($("s-deadband").value) || 0)),
        feeRatePct: Math.max(0, Math.min(2, Number($("s-fee").value) || 0)),
        fxKrw: Math.max(1, Number($("s-fx").value) || 1400),
        deductionKrw: Math.max(0, Number($("s-deduction").value) || 2500000),
      };
      saveSettings();
      renderAll();
      showToast("설정이 저장되었습니다.");
    });

    $("btn-export-json").addEventListener("click", () => {
      const stamp = new Date().toISOString().slice(0, 10);
      const data = JSON.stringify({ version: 1, exportedAt: new Date().toISOString(), settings: appState.settings, entries: appState.entries }, null, 2);
      downloadBlob(data, `bandpass200_backup_${stamp}.json`, "application/json");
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
          saveEntries();
          saveSettings();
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
      const csv = exportCsv(appState.ledger.enriched);
      downloadBlob(csv, `bandpass200_log_${stamp}.csv`, "text/csv;charset=utf-8");
      showToast("CSV 파일을 저장했습니다.");
    });

    $("btn-reset-all").addEventListener("click", () => {
      if (!confirm("모든 매매일지와 설정을 초기화할까요? 미리 JSON 백업을 권장합니다.")) return;
      appState.entries = [];
      appState.settings = Object.assign({}, DEFAULT_SETTINGS);
      saveEntries();
      saveSettings();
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
