(() => {
  const I18N = window.KalanchI18n;
  const t = (key, params) => I18N.t(key, params);
  const THEME_STORAGE_KEY = "floriia_theme";
  const LEGACY_THEME_STORAGE_KEY = "kalanchai_theme";

  const state = {
    theme: "light",
    selectedFile: null,
    selectedPreviewUrl: null,
    lastResult: null,
    history: [],
    statusData: null,
    datasetSummary: null,
    stagingItems: null,
    presentationMode: false,

    // Optical Module state
    optSourceMode: "upload",
    optStatusKey: "optical.statusReady",
    optSession: null,
    optActiveFile: null,
    optViewMode: "processed",
    optZoom: 1.0,
    optPanX: 0,
    optPanY: 0,
    optDragging: false,
    optDragStartX: 0,
    optDragStartY: 0,
    calProfile: null,
    calHistory: [],
    pendingCalAction: null,

    // Camera state
    cameraStream: null,
    cameraCaptures: [],
    activeCaptureId: null,
    lastCameraErrorKeys: null,
  };

  const els = {
    appShell: document.getElementById("appShell"),
    btnThemeSwitch: document.getElementById("btnThemeSwitch"),
    btnLangSwitch: document.getElementById("btnLangSwitch"),
    btnPresentation: document.getElementById("btnPresentation"),
    btnSettingsPresentation: document.getElementById("btnSettingsPresentation"),
    btnReloadModel: document.getElementById("btnReloadModel"),
    modelWarning: document.getElementById("modelWarning"),
    modelBadge: document.getElementById("modelBadge"),

    // Dashboard
    sciMappingTableBody: document.getElementById("sciMappingTableBody"),
    dashModelVal: document.getElementById("dashModelVal"),
    dashModelSub: document.getElementById("dashModelSub"),
    dashDatasetTotalVal: document.getElementById("dashDatasetTotalVal"),
    dashDatasetBreakdown: document.getElementById("dashDatasetBreakdown"),
    dashDatasetDots: document.getElementById("dashDatasetDots"),
    dashCalVal: document.getElementById("dashCalVal"),
    dashHistoryVal: document.getElementById("dashHistoryVal"),
    legendItems: document.getElementById("legendItems"),
    btnDashToOptical: document.getElementById("btnDashToOptical"),
    btnDashToAnalysis: document.getElementById("btnDashToAnalysis"),
    btnDashToPerformance: document.getElementById("btnDashToPerformance"),

    // Optical Module — Acquisition & Controls
    optStatusChip: document.getElementById("optStatusChip"),
    btnModeUpload: document.getElementById("btnModeUpload"),
    btnModeCamera: document.getElementById("btnModeCamera"),
    paneUpload: document.getElementById("paneUpload"),
    paneCamera: document.getElementById("paneCamera"),
    optDropzone: document.getElementById("optDropzone"),
    optFileInput: document.getElementById("optFileInput"),
    optDropEmpty: document.getElementById("optDropEmpty"),
    optFileLoaded: document.getElementById("optFileLoaded"),
    optFileBadge: document.getElementById("optFileBadge"),
    btnOptChooseFile: document.getElementById("btnOptChooseFile"),
    btnOptReplace: document.getElementById("btnOptReplace"),
    btnOptClear: document.getElementById("btnOptClear"),
    optProgress: document.getElementById("optProgress"),
    optProgressText: document.getElementById("optProgressText"),

    // Camera
    cameraVideo: document.getElementById("cameraVideo"),
    cameraCanvas: document.getElementById("cameraCanvas"),
    cameraReticle: document.getElementById("cameraReticle"),
    cameraPlaceholder: document.getElementById("cameraPlaceholder"),
    cameraErrorBox: document.getElementById("cameraErrorBox"),
    cameraErrorTitle: document.getElementById("cameraErrorTitle"),
    cameraErrorMsg: document.getElementById("cameraErrorMsg"),
    btnCameraFallbackUpload: document.getElementById("btnCameraFallbackUpload"),
    btnCamStart: document.getElementById("btnCamStart"),
    btnCamCapture: document.getElementById("btnCamCapture"),
    btnCamStop: document.getElementById("btnCamStop"),
    captureStripWrap: document.getElementById("captureStripWrap"),
    captureStrip: document.getElementById("captureStrip"),
    btnCamClearCaptures: document.getElementById("btnCamClearCaptures"),

    // Preprocessing & Calibration
    chkWhiteBalance: document.getElementById("chkWhiteBalance"),
    chkBrightness: document.getElementById("chkBrightness"),
    chkContrast: document.getElementById("chkContrast"),
    chkDenoise: document.getElementById("chkDenoise"),
    chkLensUndistort: document.getElementById("chkLensUndistort"),
    chkIllumNorm: document.getElementById("chkIllumNorm"),
    chkSharpen: document.getElementById("chkSharpen"),
    btnOptReprocess: document.getElementById("btnOptReprocess"),
    calStatusPill: document.getElementById("calStatusPill"),
    calFileInput: document.getElementById("calFileInput"),
    btnCalWbCard: document.getElementById("btnCalWbCard"),
    btnCalColorChart: document.getElementById("btnCalColorChart"),
    btnCalIllum: document.getElementById("btnCalIllum"),
    btnCalCamera: document.getElementById("btnCalCamera"),
    btnCalReset: document.getElementById("btnCalReset"),
    calFeedback: document.getElementById("calFeedback"),
    calSummaryGrid: document.getElementById("calSummaryGrid"),
    calHistoryList: document.getElementById("calHistoryList"),

    // Optical Viewport & Telemetry (Unified inside Floral Analysis)
    optInspectorWrap: document.getElementById("optInspectorWrap"),
    optSessionMeta: document.getElementById("optSessionMeta"),
    optPanStage: document.getElementById("optPanStage"),
    optDisplayImg: document.getElementById("optDisplayImg"),
    optModeBadge: document.getElementById("optModeBadge"),
    optCompareStage: document.getElementById("optCompareStage"),
    optCompareBefore: document.getElementById("optCompareBefore"),
    optCompareAfter: document.getElementById("optCompareAfter"),
    compareBeforeClip: document.getElementById("compareBeforeClip"),
    compareDivider: document.getElementById("compareDivider"),
    compareSlider: document.getElementById("compareSlider"),
    btnViewOriginal: document.getElementById("btnViewOriginal"),
    btnViewProcessed: document.getElementById("btnViewProcessed"),
    btnViewCompare: document.getElementById("btnViewCompare"),
    btnZoomOut: document.getElementById("btnZoomOut"),
    btnZoomIn: document.getElementById("btnZoomIn"),
    btnZoomFit: document.getElementById("btnZoomFit"),
    zoomLabel: document.getElementById("zoomLabel"),
    optTelemetry: document.getElementById("optTelemetry"),
    optQualityBanner: document.getElementById("optQualityBanner"),
    optQualityLabel: document.getElementById("optQualityLabel"),
    optQualitySummary: document.getElementById("optQualitySummary"),
    optQualityScore: document.getElementById("optQualityScore"),
    optMetricsGrid: document.getElementById("optMetricsGrid"),
    optAdviceList: document.getElementById("optAdviceList"),
    optOpsLog: document.getElementById("optOpsLog"),
    chkSendProcessed: document.getElementById("chkSendProcessed"),

    // Unified Floral Analysis Controls & Results
    scanOverlay: document.getElementById("scanOverlay"),
    scanStatusText: document.getElementById("scanStatusText"),
    btnAnalyze: document.getElementById("btnAnalyze"),
    btnReset: document.getElementById("btnReset"),
    samplesBox: document.getElementById("samplesBox"),
    samplesRow: document.getElementById("samplesRow"),
    resultPlaceholder: document.getElementById("resultPlaceholder"),
    resultContent: document.getElementById("resultContent"),
    reliabilityBar: document.getElementById("reliabilityBar"),
    reliabilityText: document.getElementById("reliabilityText"),
    latencyChip: document.getElementById("latencyChip"),
    opticalContextStrip: document.getElementById("opticalContextStrip"),
    optCtxBadge: document.getElementById("optCtxBadge"),
    ctxOrigImg: document.getElementById("ctxOrigImg"),
    ctxProcImg: document.getElementById("ctxProcImg"),
    diagnosisHero: document.getElementById("diagnosisHero"),
    heroCondition: document.getElementById("heroCondition"),
    heroSubdetail: document.getElementById("heroSubdetail"),
    confidenceBadge: document.getElementById("confidenceBadge"),
    confValue: document.getElementById("confValue"),
    factMainColor: document.getElementById("factMainColor"),
    factAdditionalColors: document.getElementById("factAdditionalColors"),
    countingPanel: document.getElementById("countingPanel"),
    colorSummaryBanner: document.getElementById("colorSummaryBanner"),
    totalFlowersBadge: document.getElementById("totalFlowersBadge"),
    annotatedFlowersImg: document.getElementById("annotatedFlowersImg"),
    countsGrid: document.getElementById("countsGrid"),
    detectionsListWrap: document.getElementById("detectionsListWrap"),
    detectionsChips: document.getElementById("detectionsChips"),
    btnSaveYolo: document.getElementById("btnSaveYolo"),
    yoloSaveStatus: document.getElementById("yoloSaveStatus"),
    multiDetectSection: document.getElementById("multiDetectSection"),
    multiDetectTitle: document.getElementById("multiDetectTitle"),
    multiDetectGrid: document.getElementById("multiDetectGrid"),
    uncertaintyBox: document.getElementById("uncertaintyBox"),
    uncertaintyList: document.getElementById("uncertaintyList"),
    resultExplanation: document.getElementById("resultExplanation"),
    roiPanel: document.getElementById("roiPanel"),
    roiStatsChip: document.getElementById("roiStatsChip"),
    roiOverlayImg: document.getElementById("roiOverlayImg"),
    roiIsolatedWrap: document.getElementById("roiIsolatedWrap"),
    roiIsolatedImg: document.getElementById("roiIsolatedImg"),
    probSectionTitle: document.getElementById("probSectionTitle"),
    probBars: document.getElementById("probBars"),
    techGrid: document.getElementById("techGrid"),

    // Model Performance (Redesigned)
    perfKpiGrid: document.getElementById("perfKpiGrid"),
    scienceArchBadge: document.getElementById("scienceArchBadge"),
    perfPerClassContainer: document.getElementById("perfPerClassContainer"),
    perfTestCountBadge: document.getElementById("perfTestCountBadge"),
    perfConfusionContainer: document.getElementById("perfConfusionContainer"),
    perfVersionsContainer: document.getElementById("perfVersionsContainer"),
    perfDetectionContainer: document.getElementById("perfDetectionContainer"),
    opticalValidationMini: document.getElementById("opticalValidationMini"),
    scienceDisclaimer: document.getElementById("scienceDisclaimer"),
    perfLimitationsList: document.getElementById("perfLimitationsList"),

    // History, Dataset, Settings
    datasetTotalNum: document.getElementById("datasetTotalNum"),
    datasetTotalWithAugNum: document.getElementById("datasetTotalWithAugNum"),
    datasetOriginalNum: document.getElementById("datasetOriginalNum"),
    datasetOriginalNote: document.getElementById("datasetOriginalNote"),
    datasetAugmentedNum: document.getElementById("datasetAugmentedNum"),
    datasetTotalEquationNote: document.getElementById("datasetTotalEquationNote"),
    datasetPlantnetNum: document.getElementById("datasetPlantnetNum"),
    datasetBaselineRef: document.getElementById("datasetBaselineRef"),
    datasetPendingNum: document.getElementById("datasetPendingNum"),
    datasetRejectedNum: document.getElementById("datasetRejectedNum"),
    datasetBoxesNum: document.getElementById("datasetBoxesNum"),
    datasetCountsGrid: document.getElementById("datasetCountsGrid"),
    datasetDistBar: document.getElementById("datasetDistBar"),
    datasetDistMeta: document.getElementById("datasetDistMeta"),
    btnRefreshDatasetSummary: document.getElementById("btnRefreshDatasetSummary"),
    historyEmpty: document.getElementById("historyEmpty"),
    historyStrip: document.getElementById("historyStrip"),
    btnClearHistory: document.getElementById("btnClearHistory"),
    stageForm: document.getElementById("stageForm"),
    stageLicense: document.getElementById("stageLicense"),
    stageFeedback: document.getElementById("stageFeedback"),
    stagingList: document.getElementById("stagingList"),
    btnRefreshStaging: document.getElementById("btnRefreshStaging"),
    hardwareCompatContainer: document.getElementById("hardwareCompatContainer"),
  };

  // -------------------------------------------------------------------------
  // Theme (Light / Dark) Persistence & Reactive Toggle
  // -------------------------------------------------------------------------
  function applyTheme(theme) {
    state.theme = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", state.theme);
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, state.theme);
    } catch {
      // Ignore storage errors
    }
    updateThemeButtonLabel();
  }

  function updateThemeButtonLabel() {
    if (!els.btnThemeSwitch) return;
    els.btnThemeSwitch.textContent =
      state.theme === "dark" ? t("header.themeToLight") : t("header.themeToDark");
    els.btnThemeSwitch.title = t("header.themeTitle");
  }

  function initTheme() {
    let saved = "light";
    try {
      const s = window.localStorage.getItem(THEME_STORAGE_KEY) || window.localStorage.getItem(LEGACY_THEME_STORAGE_KEY);
      if (s === "dark" || s === "light") saved = s;
    } catch {
      // Ignore
    }
    applyTheme(saved);
  }

  function setOptStatus(key) {
    state.optStatusKey = key;
    if (els.optStatusChip) els.optStatusChip.textContent = t(key);
  }

  // -------------------------------------------------------------------------
  // Zero-Reload Live Re-Translation Across All Dynamic Views
  // -------------------------------------------------------------------------
  function refreshDynamicTranslations() {
    updateThemeButtonLabel();
    els.btnPresentation.textContent = state.presentationMode
      ? t("header.exitPresentation")
      : t("header.presentationMode");

    if (els.optStatusChip) els.optStatusChip.textContent = t(state.optStatusKey);
    if (els.btnCamStart) {
      els.btnCamStart.textContent = state.cameraStream ? t("optical.btnCamActive") : t("optical.btnCamStart");
    }
    if (state.lastCameraErrorKeys && !els.cameraErrorBox.classList.contains("hidden")) {
      els.cameraErrorTitle.textContent = t(state.lastCameraErrorKeys.titleKey);
      els.cameraErrorMsg.textContent = t(state.lastCameraErrorKeys.msgKey);
    }
    if (els.stageLicense) {
      const val = els.stageLicense.value.trim();
      if (val === "User-contributed (GEPIT)" || val === "Contribuição do usuário (GEPIT)" || val === "") {
        els.stageLicense.value = t("dataset.defaultLicense");
      }
    }

    if (state.statusData) renderStatusDrivenViews(state.statusData);
    if (state.datasetSummary) renderDatasetSummary(state.datasetSummary);
    if (state.calProfile) renderCalibrationState(state.calProfile, state.calHistory);
    if (state.optSession) renderOpticalSession(state.optSession);
    if (state.cameraCaptures.length > 0) renderCaptureStrip();
    if (state.lastResult) renderResult(state.lastResult);
    renderHistory();
    if (state.stagingItems !== null) renderStagingList(state.stagingItems);
  }

  // -------------------------------------------------------------------------
  // Navigation & Global Controls
  // -------------------------------------------------------------------------
  function switchTab(target) {
    const resolved = target === "optical" ? "analysis" : target;
    document.querySelectorAll(".nav-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === resolved);
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${resolved}`);
    });
    if (resolved === "dataset") {
      loadDatasetSummary();
      loadStagingQueue();
    }
    if (resolved !== "analysis" && state.cameraStream) stopCameraStream();
  }

  function togglePresentationMode() {
    state.presentationMode = !state.presentationMode;
    els.appShell.classList.toggle("presentation-mode", state.presentationMode);
    els.btnPresentation.classList.toggle("active-mode", state.presentationMode);
    els.btnPresentation.textContent = state.presentationMode
      ? t("header.exitPresentation")
      : t("header.presentationMode");
    if (state.presentationMode) switchTab("analysis");
  }

  function setupNavigation() {
    if (els.btnThemeSwitch) {
      els.btnThemeSwitch.addEventListener("click", () => {
        applyTheme(state.theme === "dark" ? "light" : "dark");
      });
    }
    if (els.btnLangSwitch) {
      els.btnLangSwitch.addEventListener("click", () => I18N.toggleLanguage());
    }
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    if (els.btnDashToAnalysis) {
      els.btnDashToAnalysis.addEventListener("click", () => {
        setOpticalSourceMode("upload");
        switchTab("analysis");
      });
    }
    if (els.btnDashToOptical) {
      els.btnDashToOptical.addEventListener("click", () => {
        setOpticalSourceMode("camera");
        switchTab("analysis");
      });
    }
    if (els.btnDashToPerformance) {
      els.btnDashToPerformance.addEventListener("click", () => switchTab("performance"));
    }

    els.btnPresentation.addEventListener("click", togglePresentationMode);
    if (els.btnSettingsPresentation) {
      els.btnSettingsPresentation.addEventListener("click", togglePresentationMode);
    }

    els.btnReloadModel.addEventListener("click", async () => {
      els.btnReloadModel.disabled = true;
      els.btnReloadModel.textContent = t("settings.btnReloading");
      try {
        await fetch("/api/reload-model", { method: "POST" });
        await loadStatus();
        els.btnReloadModel.textContent = t("settings.btnReloaded");
        setTimeout(() => {
          els.btnReloadModel.textContent = t("settings.btnReload");
          els.btnReloadModel.disabled = false;
        }, 1200);
      } catch (err) {
        alert(t("settings.reloadError", { msg: err.message }));
        els.btnReloadModel.textContent = t("settings.btnReload");
        els.btnReloadModel.disabled = false;
      }
    });
  }

  // -------------------------------------------------------------------------
  // Platform Status, Scientific Mapping Table, Samples & Performance Dashboard
  // -------------------------------------------------------------------------
  async function loadStatus() {
    const res = await fetch("/api/status");
    const data = await res.json();
    state.statusData = data;
    renderStatusDrivenViews(data);
  }

  function renderScientificMappingTable(legendItems) {
    if (!els.sciMappingTableBody) return;
    const coreOrder = ["pink_magenta", "yellow", "orange", "red", "white"];
    const byId = {};
    (legendItems || []).forEach((it) => {
      byId[it.class_id] = it;
    });

    els.sciMappingTableBody.innerHTML = coreOrder
      .filter((cid) => byId[cid])
      .map((cid) => {
        const it = byId[cid];
        const uc = it.ui_color;
        const cLabel = I18N.translateColor(cid, it.flower_color_label);
        const dLabel = I18N.translateDisplayLabel(cid, it.display_label);
        const bCond = I18N.translateBeanCondition(cid, it.simulated_condition);
        const meaning = t(`mapping.meaning_${cid}`);
        return `
          <tr>
            <td>
              <span class="color-cell">
                <span class="legend-swatch" style="background:${uc.primary}"></span>
                <span>${cLabel}</span>
              </span>
            </td>
            <td>
              <span class="state-badge" style="background:${uc.soft_bg}; border-color:${uc.border}; color:${uc.text}">
                ${dLabel}
              </span>
              <div class="history-sub" style="margin-top:2px">${bCond}</div>
            </td>
            <td class="history-sub">${meaning}</td>
          </tr>
        `;
      })
      .join("");
  }

  function renderProxyMappingBar(legendItems) {
    if (!els.legendItems) return;
    els.legendItems.innerHTML = "";
    (legendItems || []).forEach((item) => {
      const pill = document.createElement("span");
      pill.className = "proxy-pill";
      pill.style.setProperty("--pill-primary", item.ui_color.primary);
      pill.style.setProperty("--pill-bg", item.ui_color.soft_bg);
      pill.style.setProperty("--pill-border", item.ui_color.border);
      pill.style.setProperty("--pill-text", item.ui_color.text);
      const cLabel = I18N.translateColor(item.class_id, item.flower_color_label);
      const dLabel = I18N.translateDisplayLabel(item.class_id, item.display_label);
      pill.innerHTML =
        `<span class="proxy-pill-dot" aria-hidden="true"></span>` +
        `<span>${cLabel} &rarr; <strong>${dLabel}</strong></span>`;
      els.legendItems.appendChild(pill);
    });
  }

  async function loadDatasetSummary() {
    try {
      const res = await fetch("/api/dataset/summary");
      if (!res.ok) return;
      const ds = await res.json();
      state.datasetSummary = ds;
      renderDatasetSummary(ds);
    } catch {
      // Non-fatal
    }
  }

  function renderDatasetSummary(ds) {
    if (!ds) return;
    const origTotal = ds.original_images ?? ds.total_images ?? 0;
    const augTotal = ds.augmented_images ?? 0;
    const grandTotal = ds.total_images_with_augmentation ?? origTotal + augTotal;
    const cats = ds.categories || [];
    const uncOrig = ds.unclassified_count || 0;
    const uncAug = ds.unclassified_augmented_count || 0;
    const uncTotal = ds.unclassified_total_count ?? uncOrig + uncAug;

    // 1. Compact Dashboard KPI — shows formatted Total + explicit original / +augmented
    const fmtDash = (n) => Number(n || 0).toLocaleString(I18N.getLanguage() === "en-US" ? "en-US" : "pt-BR");
    if (els.dashDatasetTotalVal) {
      els.dashDatasetTotalVal.textContent = t("dashboard.kpiDatasetTotalValue", { total: fmtDash(grandTotal) });
    }
    if (els.dashDatasetBreakdown) {
      els.dashDatasetBreakdown.textContent = t("dashboard.kpiDatasetBreakdown", {
        orig: fmtDash(origTotal),
        aug: fmtDash(augTotal),
      });
    }
    if (els.dashDatasetDots) {
      els.dashDatasetDots.innerHTML = cats
        .map((c) => {
          const cOrig = c.original_count ?? c.count ?? 0;
          const cAug = c.augmented_count ?? 0;
          const cTot = c.total_count ?? cOrig + cAug;
          const tip = `${I18N.translateColor(c.class_id, c.flower_color_label)}: ${cTot} (${cOrig} + ${cAug})`;
          return (
            `<span class="dash-ds-chip" title="${tip}">` +
            `<span class="legend-swatch" style="background:${c.ui_color.primary}"></span>${cTot}` +
            `</span>`
          );
        })
        .join("");
    }

    // 2. Dataset Section — Dual Totals + Pl@ntNet & GBIF Provenance Strip
    const fmt = (n) => Number(n || 0).toLocaleString(I18N.getLanguage() === "en-US" ? "en-US" : "pt-BR");
    const baseOrig = ds.baseline_original_images ?? origTotal;
    const pnImported = ds.plantnet_imported_images ?? 0;
    const gbifImported = ds.gbif_imported_images ?? 0;
    const baseRef = ds.baseline_reference || { original_images: 169, total_images_with_augmentation: 515 };

    if (els.datasetTotalNum) els.datasetTotalNum.textContent = fmt(grandTotal);
    if (els.datasetTotalWithAugNum) els.datasetTotalWithAugNum.textContent = fmt(grandTotal);
    if (els.datasetOriginalNum) els.datasetOriginalNum.textContent = fmt(origTotal);
    if (els.datasetOriginalNote) {
      if (pnImported > 0 && gbifImported > 0) {
        els.datasetOriginalNote.textContent = t("dataset.kpiOriginalWithPlantnetAndGbif", {
          base: fmt(baseOrig),
          pn: fmt(pnImported),
          gbif: fmt(gbifImported),
        });
      } else if (pnImported > 0) {
        els.datasetOriginalNote.textContent = t("dataset.kpiOriginalWithPlantnet", {
          base: fmt(baseOrig),
          pn: fmt(pnImported),
        });
      } else {
        els.datasetOriginalNote.textContent = t("dataset.kpiOriginalNote");
      }
    }
    if (els.datasetAugmentedNum) els.datasetAugmentedNum.textContent = fmt(augTotal);
    if (els.datasetTotalEquationNote) {
      els.datasetTotalEquationNote.textContent = t("dataset.kpiTotalIncludesOrig", {
        orig: fmt(origTotal),
        aug: fmt(augTotal),
        total: fmt(grandTotal),
      });
    }
    if (els.datasetPlantnetNum) els.datasetPlantnetNum.textContent = fmt(pnImported);
    if (els.datasetBaselineRef) {
      els.datasetBaselineRef.textContent = t("dataset.provBaselineValue", {
        orig: fmt(baseRef.original_images),
        total: fmt(baseRef.total_images_with_augmentation),
      });
    }
    if (els.datasetPendingNum) els.datasetPendingNum.textContent = fmt(ds.pending_review_count ?? 0);
    if (els.datasetRejectedNum) els.datasetRejectedNum.textContent = fmt(ds.rejected_count ?? 0);
    if (els.datasetBoxesNum) els.datasetBoxesNum.textContent = fmt(ds.plantnet_annotated_boxes ?? 0);

    // 3. Per-Category Classification Counters (Original vs. Total with Augmentation)
    if (els.datasetCountsGrid) {
      const cards = cats.map((c) => {
        const uc = c.ui_color;
        const cLabel = I18N.translateColor(c.class_id, c.flower_color_label);
        const cOrig = c.original_count ?? c.count ?? 0;
        const cAug = c.augmented_count ?? 0;
        const cTot = c.total_count ?? cOrig + cAug;
        const cShare = c.total_share_pct ?? c.share_pct ?? 0;
        return `
          <div class="dataset-count-tile" style="--tile-primary:${uc.primary}; --tile-bg:${uc.soft_bg}; --tile-border:${uc.border}; --tile-text:${uc.text}">
            <div class="dataset-count-head">
              <strong class="dataset-count-num">${cTot}</strong>
              <span class="dataset-count-pct">${cShare}%</span>
            </div>
            <span class="dataset-count-label">
              <span class="legend-swatch" style="background:${uc.primary}"></span>
              <span>${cLabel}</span>
            </span>
            <div class="dataset-cat-breakdown">
              <span>${t("dataset.catOriginalShort", { n: cOrig })}</span>
              <span>${t("dataset.catAugShort", { n: cAug })}</span>
            </div>
          </div>
        `;
      });

      if (uncTotal > 0) {
        cards.push(`
          <div class="dataset-count-tile" style="--tile-primary:#64748B; --tile-bg:#F8FAFC; --tile-border:#CBD5E1; --tile-text:#334155">
            <div class="dataset-count-head">
              <strong class="dataset-count-num">${uncTotal}</strong>
              <span class="dataset-count-pct">${ds.unclassified_total_share_pct ?? ds.unclassified_share_pct ?? 0}%</span>
            </div>
            <span class="dataset-count-label">
              <span class="legend-swatch" style="background:#64748B"></span>
              <span>${t("dataset.unclassifiedLabel")}</span>
            </span>
            <div class="dataset-cat-breakdown">
              <span>${t("dataset.catOriginalShort", { n: uncOrig })}</span>
              <span>${t("dataset.catAugShort", { n: uncAug })}</span>
            </div>
          </div>
        `);
      }
      els.datasetCountsGrid.innerHTML = cards.join("");
    }

    // 4. Distribution Bar (proportional across complete dataset)
    if (els.datasetDistBar) {
      const segs = cats
        .filter((c) => (c.total_count ?? c.count ?? 0) > 0)
        .map((c) => {
          const cLabel = I18N.translateColor(c.class_id, c.flower_color_label);
          const cOrig = c.original_count ?? c.count ?? 0;
          const cAug = c.augmented_count ?? 0;
          const cTot = c.total_count ?? cOrig + cAug;
          const cShare = c.total_share_pct ?? c.share_pct ?? 0;
          return `<div class="dataset-dist-seg" style="width:${cShare}%; background:${c.ui_color.primary}" title="${cLabel}: ${cTot} (${cOrig} orig + ${cAug} aug · ${cShare}%)"></div>`;
        });
      if (uncTotal > 0) {
        const uShare = ds.unclassified_total_share_pct ?? ds.unclassified_share_pct ?? 0;
        segs.push(
          `<div class="dataset-dist-seg" style="width:${uShare}%; background:#64748B" title="${t("dataset.unclassifiedLabel")}: ${uncTotal} (${uShare}%)"></div>`
        );
      }
      els.datasetDistBar.innerHTML = segs.join("");
    }
    if (els.datasetDistMeta) {
      els.datasetDistMeta.innerHTML = `
        <span>${t("dataset.distMetaText", { orig: origTotal, aug: augTotal, total: grandTotal })}</span>
        <span>${t("dataset.distUpdatedAt", { time: ds.computed_at || "" })}</span>
      `;
    }
  }

  function renderStatusDrivenViews(data) {
    els.modelBadge.textContent = data.model_loaded
      ? t("analysis.modelBadgeText", { epoch: data.checkpoint_epoch })
      : t("analysis.modelNotTrained");
    if (els.scienceDisclaimer) els.scienceDisclaimer.textContent = t("performance.disclaimerText");
    if (els.scienceArchBadge) els.scienceArchBadge.textContent = data.arch || "ColorAwareMobileNetV3";

    if (!data.model_loaded) {
      els.modelWarning.textContent = t("legend.modelMissing");
      els.modelWarning.classList.remove("hidden");
    } else {
      els.modelWarning.classList.add("hidden");
    }

    // Dashboard KPIs & Scientific Mapping Reference Table
    els.dashModelVal.textContent = data.model_loaded
      ? t("dashboard.kpiModelLoaded", { epoch: data.checkpoint_epoch })
      : t("dashboard.kpiModelNotTrained");
    els.dashModelSub.textContent = `${data.arch} · ${data.device}`;
    els.dashHistoryVal.textContent = String(state.history.length);

    renderScientificMappingTable(data.legend || []);
    renderProxyMappingBar(data.legend || []);
    if (data.dataset_summary) {
      state.datasetSummary = data.dataset_summary;
      renderDatasetSummary(data.dataset_summary);
    }

    // Quick Demo buttons (Unified Floral Analysis)
    els.samplesRow.innerHTML = "";
    if (data.samples && data.samples.length > 0) {
      els.samplesBox.classList.remove("hidden");
      data.samples.forEach((sample) => {
        const sColor = I18N.translateColor(sample.class_id, sample.flower_color_label);

        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-btn";
        btn.innerHTML = `<span class="legend-swatch" style="background:${sample.ui_color}"></span>${sColor}`;
        btn.addEventListener("click", () => loadSampleIntoOptical(sample));
        els.samplesRow.appendChild(btn);
      });
    } else {
      els.samplesBox.classList.add("hidden");
    }

    renderModelPerformanceDashboard(data);
    renderHardwareCompatibility(data.hardware_compatibility);
  }

  // -------------------------------------------------------------------------
  // REDESIGNED MODEL PERFORMANCE DASHBOARD (CLEAN AI METRICS — ZERO AUG NOISE)
  // -------------------------------------------------------------------------
  function renderModelPerformanceDashboard(data) {
    const evalSummary = data.evaluation_summary || null;
    const v7Cmp = data.v7_comparison || null;
    const detBench = data.detection_benchmark || null;
    const bench = data.optical_benchmark || null;
    const optEval =
      (bench && bench.comparison && bench.comparison.optimized_optical_plus_flower_first) || null;
    const testMulti = (evalSummary && evalSummary.evaluation && evalSummary.evaluation.test) || null;
    const valMulti = (evalSummary && evalSummary.evaluation && evalSummary.evaluation.val) || null;
    const isV7Active = Boolean(evalSummary && String(evalSummary.version || "").startsWith("v7") && testMulti);

    if (!evalSummary && !optEval) {
      els.perfKpiGrid.innerHTML = `<div class="card"><p class="helper-copy">${t("performance.noMetrics")}</p></div>`;
      return;
    }

    const accPct = isV7Active
      ? (testMulti.hamming_accuracy * 100).toFixed(1) + "%"
      : optEval
        ? (optEval.accuracy * 100).toFixed(1) + "%"
        : "—";
    const accSub = isV7Active
      ? `Exact ${(testMulti.exact_match_ratio * 100).toFixed(1)}% · n=${testMulti.num_samples}`
      : optEval
        ? `${optEval.correct_count} / ${optEval.num_samples}`
        : "";
    const macroF1 = isV7Active
      ? (testMulti.macro_f1 * 100).toFixed(1) + "%"
      : optEval
        ? (optEval.macro_f1 * 100).toFixed(1) + "%"
        : testMulti
          ? (testMulti.macro_f1 * 100).toFixed(1) + "%"
          : "—";
    const macroPR = isV7Active
      ? `${(testMulti.macro_precision * 100).toFixed(1)}% / ${(testMulti.macro_recall * 100).toFixed(1)}%`
      : optEval
        ? `${(optEval.macro_precision * 100).toFixed(1)}% / ${(optEval.macro_recall * 100).toFixed(1)}%`
        : testMulti
          ? `${(testMulti.macro_precision * 100).toFixed(1)}% / ${(testMulti.macro_recall * 100).toFixed(1)}%`
          : "—";
    const mApVal = testMulti ? (testMulti.mAP * 100).toFixed(1) + "%" : "—";

    els.perfKpiGrid.innerHTML = `
      <div class="perf-kpi-tile accent-botanical">
        <span class="fact-label">${t("performance.kpiAccuracy")}</span>
        <strong class="perf-kpi-num">${accPct}</strong>
        <span class="history-sub">${accSub}</span>
      </div>
      <div class="perf-kpi-tile accent-purple">
        <span class="fact-label">${t("performance.kpiMacroF1")}</span>
        <strong class="perf-kpi-num">${macroF1}</strong>
        <span class="history-sub">${t("performance.kpiPrecisionRecall")}: ${macroPR}</span>
      </div>
      <div class="perf-kpi-tile accent-pink">
        <span class="fact-label">${t("performance.kpiMap")}</span>
        <strong class="perf-kpi-num">${mApVal}</strong>
        <span class="history-sub">Hamming ${testMulti ? (testMulti.hamming_accuracy * 100).toFixed(1) + "%" : "—"}</span>
      </div>
      <div class="perf-kpi-tile accent-botanical">
        <span class="fact-label">${t("performance.kpiVerifier")}</span>
        <strong class="perf-kpi-num">100.0%</strong>
        <span class="history-sub">${t("performance.kpiVerifierSub")}</span>
      </div>
    `;

    // 1. Per-Color Class Performance Table (active model held-out test set)
    const perCls = isV7Active
      ? (testMulti && testMulti.per_class) || {}
      : (optEval && optEval.per_class) || (testMulti && testMulti.per_class) || {};
    const legendById = {};
    (data.legend || []).forEach((it) => {
      legendById[it.class_id] = it;
    });
    const order = ["pink_magenta", "yellow", "orange", "red", "white"];
    const rowsHtml = order
      .filter((cid) => perCls[cid])
      .map((cid) => {
        const m = perCls[cid];
        const uc = (legendById[cid] && legendById[cid].ui_color) || { primary: "#64748B" };
        return `
          <tr>
            <td><span class="color-cell"><span class="legend-swatch" style="background:${uc.primary}"></span>${I18N.translateColor(cid, cid)}</span></td>
            <td>${I18N.translateDisplayLabel(cid, cid)}</td>
            <td><strong>${(m.precision * 100).toFixed(1)}%</strong></td>
            <td><strong>${(m.recall * 100).toFixed(1)}%</strong></td>
            <td><strong>${(m.f1_score * 100).toFixed(1)}%</strong></td>
            <td>${m.support ?? "—"}</td>
          </tr>
        `;
      })
      .join("");

    els.perfPerClassContainer.innerHTML = `
      <table class="sci-table">
        <thead>
          <tr>
            <th>${t("performance.colColor")}</th>
            <th>${t("performance.colBean")}</th>
            <th>${t("performance.colPrecision")}</th>
            <th>${t("performance.colRecall")}</th>
            <th>${t("performance.colF1")}</th>
            <th>${t("performance.colSupport")}</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    `;

    // 2. Confusion Matrix (Held-Out Test Set)
    if (isV7Active && testMulti.per_class) {
      els.perfTestCountBadge.textContent = t("performance.cmTestBadge", { n: testMulti.num_samples });
      const cmRows = order
        .filter((cid) => testMulti.per_class[cid] && testMulti.per_class[cid].confusion_2x2)
        .map((cid) => {
          const c2 = testMulti.per_class[cid].confusion_2x2;
          const uc = (legendById[cid] && legendById[cid].ui_color) || { primary: "#64748B" };
          return `
            <tr>
              <th><span class="color-cell"><span class="legend-swatch" style="background:${uc.primary}"></span>${I18N.translateColor(cid, cid).split(" / ")[0]}</span></th>
              <td class="cm-diag">${c2.tp}</td>
              <td class="${c2.fp > 0 ? "cm-err" : "cm-zero"}">${c2.fp}</td>
              <td class="${c2.fn > 0 ? "cm-err" : "cm-zero"}">${c2.fn}</td>
              <td class="cm-zero">${c2.tn}</td>
            </tr>
          `;
        })
        .join("");
      els.perfConfusionContainer.innerHTML = `
        <table class="cm-table">
          <thead>
            <tr>
              <th>${t("performance.colColor")}</th>
              <th>${t("performance.cmMultiHeaderTp")}</th>
              <th>${t("performance.cmMultiHeaderFp")}</th>
              <th>${t("performance.cmMultiHeaderFn")}</th>
              <th>${t("performance.cmMultiHeaderTn")}</th>
            </tr>
          </thead>
          <tbody>${cmRows}</tbody>
        </table>
      `;
    } else if (optEval && optEval.confusion_matrix && optEval.confusion_matrix_labels) {
      els.perfTestCountBadge.textContent = t("performance.cmTestBadge", { n: optEval.num_samples });
      const labels = optEval.confusion_matrix_labels;
      const cm = optEval.confusion_matrix;
      const headCols = labels
        .map((l) => `<th>${I18N.translateColor(l, l).split(" / ")[0]}</th>`)
        .join("");
      const bodyRows = labels
        .slice(0, 5)
        .map((rowLbl, rIdx) => {
          const cells = cm[rIdx]
            .map((val, cIdx) => {
              const cls = val === 0 ? "cm-zero" : rIdx === cIdx ? "cm-diag" : "cm-err";
              return `<td class="${cls}">${val}</td>`;
            })
            .join("");
          return `<tr><th>${I18N.translateColor(rowLbl, rowLbl).split(" / ")[0]}</th>${cells}</tr>`;
        })
        .join("");
      els.perfConfusionContainer.innerHTML = `
        <table class="cm-table">
          <thead><tr><th>${t("performance.cmActualPred")}</th>${headCols}</tr></thead>
          <tbody>${bodyRows}</tbody>
        </table>
      `;
    } else {
      els.perfConfusionContainer.innerHTML = `<p class="helper-copy">${t("performance.noMetrics")}</p>`;
    }

    // 3. Model Version Comparison Table (Clean — apples-to-apples evolution, no aug clutter!)
    const vRows = [];
    if (v7Cmp && v7Cmp.v7_expanded_test_set) {
      const e6 = v7Cmp.v7_expanded_test_set.v6_originals_plus_aug;
      const e7 = v7Cmp.v7_expanded_test_set.v7_plantnet;
      const e71 = v7Cmp.v7_expanded_test_set.v7_1_refined;
      const s6 = v7Cmp.shared_22_test_set && v7Cmp.shared_22_test_set.v6_originals_plus_aug;
      const s7 = v7Cmp.shared_22_test_set && v7Cmp.shared_22_test_set.v7_plantnet;
      const nShared = v7Cmp.v7_expanded_test_set.num_samples;
      const activeId = v7Cmp.active_model || (v7Cmp.promoted_to_active ? "v7_plantnet" : "v6_originals_plus_aug");
      if (e6) {
        vRows.push({
          name: `v6 · Previous Baseline (n=${nShared})`,
          valF1: s6 ? s6.macro_f1 : null,
          testF1: e6.macro_f1,
          testMap: e6.mAP,
          active: activeId === "v6_originals_plus_aug",
        });
      }
      if (e7) {
        vRows.push({
          name: `v7 · Pl@ntNet Expanded (n=${nShared})`,
          valF1: s7 ? s7.macro_f1 : null,
          testF1: e7.macro_f1,
          testMap: e7.mAP,
          active: activeId === "v7_plantnet",
        });
      }
      if (e71) {
        vRows.push({
          name: `v7.1 · Refined + Balanced (n=${nShared})`,
          valF1: valMulti ? valMulti.macro_f1 : null,
          testF1: e71.macro_f1,
          testMap: e71.mAP,
          active: activeId === "v7_1_refined",
        });
      }
    } else {
      const cmp = (evalSummary && evalSummary.comparison_vs_previous) || {};
      if (cmp.v1_single_label) {
        vRows.push({ name: "v1 · Single-Label", valF1: cmp.v1_single_label.val_macro_f1, testF1: cmp.v1_single_label.test_macro_f1, testMap: null });
      }
      const v2 = cmp.v2_multilabel_rgb_only || cmp.v2_multilabel;
      if (v2) {
        vRows.push({ name: "v2 · RGB Multi-Label", valF1: v2.val_macro_f1, testF1: v2.test_macro_f1, testMap: v2.test_mAP });
      }
      if (cmp.v4_flower_first) {
        vRows.push({ name: "v4 · Flower-First CIELAB", valF1: cmp.v4_flower_first.val_macro_f1, testF1: cmp.v4_flower_first.test_macro_f1, testMap: cmp.v4_flower_first.test_mAP });
      }
      if (valMulti && testMulti) {
        vRows.push({ name: "v6 · Active Color-Aware", valF1: valMulti.macro_f1, testF1: optEval ? optEval.macro_f1 : testMulti.macro_f1, testMap: testMulti.mAP, active: true });
      }
    }
    els.perfVersionsContainer.innerHTML = `
      <table class="sci-table">
        <thead>
          <tr>
            <th>${t("performance.colVersion")}</th>
            <th>${t("performance.colValF1")}</th>
            <th>${t("performance.colTestF1")}</th>
            <th>${t("performance.colTestMap")}</th>
          </tr>
        </thead>
        <tbody>
          ${vRows
            .map(
              (r) => `
              <tr style="${r.active ? "background:var(--botanical-50); font-weight:700" : ""}">
                <td>${r.name}</td>
                <td>${r.valF1 != null ? (r.valF1 * 100).toFixed(1) + "%" : "—"}</td>
                <td>${r.testF1 != null ? (r.testF1 * 100).toFixed(1) + "%" : "—"}</td>
                <td>${r.testMap != null ? (r.testMap * 100).toFixed(1) + "%" : "—"}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>
    `;

    // 4. Detection & Counting Reliability (live from detection_benchmark_report.json)
    const yolo = data.yolo_annotations || {};
    const pnBoxes = (data.dataset_summary && data.dataset_summary.plantnet_annotated_boxes) || 0;
    const prec = detBench ? (detBench.mean_loc_precision * 100).toFixed(1) : "80.0";
    const rec = detBench ? (detBench.mean_loc_recall * 100).toFixed(1) : "65.3";
    const f1d = detBench ? (detBench.mean_cls_f1 * 100).toFixed(1) : "66.9";
    const iou = detBench ? detBench.mean_iou.toFixed(3) : "0.481";
    const mae = detBench ? detBench.counting_mae.toFixed(2) : "1.33";
    els.perfDetectionContainer.innerHTML = `
      <ul class="science-list">
        <li>${t("performance.detVerifierLine")}</li>
        <li>${t("performance.detLocLine", { prec, rec, f1: f1d, iou, mae })}</li>
        <li>${t("performance.detYoloLine", {
          imgs: yolo.annotated_images_total ?? 0,
          boxes: yolo.annotated_boxes_total ?? 0,
          pnBoxes: pnBoxes.toLocaleString(I18N.getLanguage() === "en-US" ? "en-US" : "pt-BR"),
        })}</li>
      </ul>
    `;

    // 5. Secondary Optical Validation & Limitations (inside expandable details)
    const cal = (bench && bench.calibration_validation) || null;
    if (cal && els.opticalValidationMini) {
      const wb = cal.white_balance_neutral_card || {};
      const ch = cal.color_chart_6patch || {};
      const ill = cal.illumination_flatfield || {};
      const cb = cal.camera_checkerboard_intrinsics || {};
      els.opticalValidationMini.innerHTML = `
        <ul class="science-list">
          <li>${t("performance.optValWb", { b: wb.before_delta_ab ?? "—", a: wb.after_delta_ab ?? "—" })}</li>
          <li>${t("performance.optValChart", { b: ch.before_delta_ab ?? "—", a: ch.after_delta_ab ?? "—" })}</li>
          <li>${t("performance.optValIllum", { b: ill.before_uniformity ?? "—", a: ill.after_uniformity ?? "—" })}</li>
          <li>${t("performance.optValChecker", { c: cb.corners_found ?? 0, e: cb.grid_regularity_error_px ?? "—" })}</li>
        </ul>
      `;
    }
    if (els.perfLimitationsList && evalSummary && evalSummary.limitations) {
      els.perfLimitationsList.innerHTML = evalSummary.limitations
        .map((l) => `<li>${I18N.translateLimitation(l)}</li>`)
        .join("");
    }
  }

  function renderHardwareCompatibility(hw) {
    if (!hw || !els.hardwareCompatContainer) return;
    const fut = hw.future_hardware_extension || {};
    els.hardwareCompatContainer.innerHTML = `
      <div class="hw-card">
        <div class="hw-head">
          <strong>${t("settings.hwCameraName")}</strong>
          <span class="hw-badge-ok">${t("settings.hwOperational")}</span>
        </div>
        <p class="history-sub" style="margin:0">${t("settings.hwCameraReq")}</p>
      </div>
      <div class="hw-card">
        <div class="hw-head">
          <strong>${t("settings.hwUploadName")}</strong>
          <span class="hw-badge-ok">${t("settings.hwOperational")}</span>
        </div>
        <p class="history-sub" style="margin:0">${t("settings.hwUploadReq")}</p>
      </div>
      <div class="hw-card">
        <div class="hw-head">
          <strong>${t("settings.hwExtTitle")}</strong>
          <span class="hw-badge-future">${t("settings.hwFuture")}</span>
        </div>
        <p class="history-sub" style="margin:4px 0">${t("settings.hwExtInterface")} <code>${fut.adapter_class || "HardwareCameraAdapter"}</code></p>
        <p class="history-sub" style="margin:0"><strong>${t("settings.hwDisclaimerLabel")}</strong> ${t("settings.hwDisclaimerText")}</p>
      </div>
    `;
  }

  // -------------------------------------------------------------------------
  // OPTICAL MODULE — ACQUISITION, CAMERA, VIEWPORT, QUALITY & CALIBRATION
  // -------------------------------------------------------------------------
  function setOpticalSourceMode(mode) {
    state.optSourceMode = mode;
    els.btnModeUpload.classList.toggle("active", mode === "upload");
    els.btnModeCamera.classList.toggle("active", mode === "camera");
    els.paneUpload.classList.toggle("hidden", mode !== "upload");
    els.paneCamera.classList.toggle("hidden", mode !== "camera");
    if (mode !== "camera" && state.cameraStream) stopCameraStream();
  }

  function getOpticalPreprocessFormFields() {
    return {
      lens_undistort: els.chkLensUndistort && els.chkLensUndistort.checked ? "true" : "false",
      white_balance: els.chkWhiteBalance.checked ? "true" : "false",
      illumination_norm: els.chkIllumNorm && els.chkIllumNorm.checked ? "true" : "false",
      brightness_norm: els.chkBrightness.checked ? "true" : "false",
      contrast_enhance: els.chkContrast.checked ? "true" : "false",
      denoise: els.chkDenoise.checked ? "true" : "false",
      sharpen_enhance: els.chkSharpen && els.chkSharpen.checked ? "true" : "false",
      resize_max_side: "1024",
    };
  }

  function validateClientImageFile(file) {
    if (!file) return t("optical.errNoFile");
    const allowedExt = /\.(jpg|jpeg|png|webp)$/i;
    const allowedMime = ["image/jpeg", "image/png", "image/webp"];
    if (!allowedExt.test(file.name || "") && !allowedMime.includes(file.type)) return t("optical.errBadFormat");
    if (file.size > 20 * 1024 * 1024) return t("optical.errMaxSize");
    return null;
  }

  async function prepareOpticalImage(file, sourceType) {
    const err = validateClientImageFile(file);
    if (err) {
      alert(err);
      return;
    }
    state.optActiveFile = file;
    els.optProgress.classList.remove("hidden");
    els.optProgressText.textContent = t("optical.progressPrepare");
    setOptStatus("optical.statusProcessing");

    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("source_type", sourceType);
      Object.entries(getOpticalPreprocessFormFields()).forEach(([k, v]) => fd.append(k, v));

      const res = await fetch("/api/optical/prepare", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Optical preparation failed.");

      state.optSession = data;
      state.selectedFile = file;
      els.optFileBadge.textContent = `${data.acquisition.original_filename} (${data.acquisition.width}×${data.acquisition.height})`;
      els.optDropEmpty.classList.add("hidden");
      els.optFileLoaded.classList.remove("hidden");
      els.btnOptReprocess.disabled = false;
      els.btnReset.classList.remove("hidden");
      els.btnAnalyze.disabled = !(state.statusData && state.statusData.model_loaded);
      setOptStatus("optical.statusReadyAI");

      resetOpticalZoomPan();
      renderOpticalSession(data);
    } catch (e) {
      setOptStatus("optical.statusError");
      alert(t("optical.errPreparePrefix", { msg: e.message }));
    } finally {
      els.optProgress.classList.add("hidden");
    }

    // Automatically run floral analysis right after image upload or camera capture
    if (state.optSession && state.statusData && state.statusData.model_loaded) {
      await sendOpticalToAI();
    }
  }

  async function reprocessOpticalSession() {
    if (!state.optSession) return;
    els.optProgress.classList.remove("hidden");
    els.optProgressText.textContent = t("optical.progressReprocess");
    els.btnOptReprocess.disabled = true;
    try {
      const fd = new FormData();
      Object.entries(getOpticalPreprocessFormFields()).forEach(([k, v]) => fd.append(k, v));
      const res = await fetch(`/api/optical/reprocess/${state.optSession.session_id}`, {
        method: "POST",
        body: fd,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Reprocessing failed.");
      state.optSession = data;
      renderOpticalSession(data);
    } catch (e) {
      alert(t("optical.errReprocessPrefix", { msg: e.message }));
    } finally {
      els.optProgress.classList.add("hidden");
      els.btnOptReprocess.disabled = false;
    }

    // Automatically re-analyze after applying updated optical image adjustments
    if (state.optSession && state.statusData && state.statusData.model_loaded) {
      await sendOpticalToAI();
    }
  }

  function clearOpticalSession() {
    state.optSession = null;
    state.optActiveFile = null;
    state.selectedFile = null;
    state.lastResult = null;
    els.optFileInput.value = "";
    els.optDropEmpty.classList.remove("hidden");
    els.optFileLoaded.classList.add("hidden");
    els.btnOptReprocess.disabled = true;
    els.btnAnalyze.disabled = true;
    els.btnReset.classList.add("hidden");
    setOptStatus(state.cameraStream ? "optical.statusLiveCamera" : "optical.statusReady");
    els.optSessionMeta.textContent = t("optical.noSpecimenMeta");
    if (els.optInspectorWrap) els.optInspectorWrap.classList.add("hidden");
    els.optPanStage.classList.add("hidden");
    els.optCompareStage.classList.add("hidden");
    els.optTelemetry.classList.add("hidden");
    els.resultPlaceholder.classList.remove("hidden");
    els.resultContent.classList.add("hidden");
    resetOpticalZoomPan();
  }

  async function loadSampleIntoOptical(sample) {
    setOpticalSourceMode("upload");
    const resp = await fetch(sample.sample_url);
    const blob = await resp.blob();
    const file = new File([blob], sample.filename, { type: blob.type || "image/jpeg" });
    await prepareOpticalImage(file, "upload");
  }

  async function startCameraStream() {
    els.cameraErrorBox.classList.add("hidden");
    state.lastCameraErrorKeys = null;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showCameraError("optical.errApiTitle", "optical.errApiMsg");
      return;
    }
    els.btnCamStart.disabled = true;
    els.btnCamStart.textContent = t("optical.btnCamRequesting");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 960 } },
        audio: false,
      });
      state.cameraStream = stream;
      els.cameraVideo.srcObject = stream;
      await els.cameraVideo.play();
      els.cameraVideo.classList.remove("hidden");
      els.cameraReticle.classList.remove("hidden");
      els.cameraPlaceholder.classList.add("hidden");
      els.btnCamCapture.disabled = false;
      els.btnCamStop.disabled = false;
      els.btnCamStart.textContent = t("optical.btnCamActive");
      setOptStatus("optical.statusLiveCamera");
    } catch (err) {
      let titleKey = "optical.errGenericTitle";
      let msgKey = "optical.errGenericMsg";
      if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
        titleKey = "optical.errDeniedTitle";
        msgKey = "optical.errDeniedMsg";
      } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
        titleKey = "optical.errNotFoundTitle";
        msgKey = "optical.errNotFoundMsg";
      } else if (err.name === "NotReadableError") {
        titleKey = "optical.errBusyTitle";
        msgKey = "optical.errBusyMsg";
      }
      showCameraError(titleKey, msgKey);
      els.btnCamStart.disabled = false;
      els.btnCamStart.textContent = t("optical.btnCamStart");
    }
  }

  function showCameraError(titleKey, msgKey) {
    state.lastCameraErrorKeys = { titleKey, msgKey };
    els.cameraErrorTitle.textContent = t(titleKey);
    els.cameraErrorMsg.textContent = t(msgKey);
    els.cameraErrorBox.classList.remove("hidden");
  }

  function stopCameraStream() {
    if (state.cameraStream) {
      state.cameraStream.getTracks().forEach((tr) => tr.stop());
      state.cameraStream = null;
    }
    els.cameraVideo.srcObject = null;
    els.cameraVideo.classList.add("hidden");
    els.cameraReticle.classList.add("hidden");
    els.cameraPlaceholder.classList.remove("hidden");
    els.btnCamStart.disabled = false;
    els.btnCamStart.textContent = t("optical.btnCamStart");
    els.btnCamCapture.disabled = true;
    els.btnCamStop.disabled = true;
    if (!state.optSession) setOptStatus("optical.statusReady");
  }

  function captureCameraFrame() {
    if (!state.cameraStream || !els.cameraVideo.videoWidth) return;
    const w = els.cameraVideo.videoWidth;
    const h = els.cameraVideo.videoHeight;
    els.cameraCanvas.width = w;
    els.cameraCanvas.height = h;
    els.cameraCanvas.getContext("2d").drawImage(els.cameraVideo, 0, 0, w, h);

    els.cameraCanvas.toBlob(
      async (blob) => {
        if (!blob) return;
        const ts = Date.now();
        const file = new File([blob], `floriia_cam_${ts}.jpg`, { type: "image/jpeg" });
        const previewUrl = URL.createObjectURL(blob);
        const cap = { id: ts, file, previewUrl, timestamp: new Date().toLocaleTimeString() };
        state.cameraCaptures.unshift(cap);
        if (state.cameraCaptures.length > 8) {
          const old = state.cameraCaptures.pop();
          if (old) URL.revokeObjectURL(old.previewUrl);
        }
        state.activeCaptureId = cap.id;
        renderCaptureStrip();
        await prepareOpticalImage(file, "camera");
      },
      "image/jpeg",
      0.93
    );
  }

  function renderCaptureStrip() {
    if (state.cameraCaptures.length === 0) {
      els.captureStripWrap.classList.add("hidden");
      return;
    }
    els.captureStripWrap.classList.remove("hidden");
    els.captureStrip.innerHTML = "";
    state.cameraCaptures.forEach((cap) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `capture-thumb-btn ${cap.id === state.activeCaptureId ? "active" : ""}`;
      btn.title = t("optical.capturedAtTitle", { time: cap.timestamp });
      btn.innerHTML = `<img src="${cap.previewUrl}" alt="Captured frame" />`;
      btn.addEventListener("click", async () => {
        state.activeCaptureId = cap.id;
        renderCaptureStrip();
        await prepareOpticalImage(cap.file, "camera");
      });
      els.captureStrip.appendChild(btn);
    });
  }

  function applyOpticalTransform() {
    els.optDisplayImg.style.transform = `translate(${state.optPanX}px, ${state.optPanY}px) scale(${state.optZoom})`;
    els.zoomLabel.textContent = `${Math.round(state.optZoom * 100)}%`;
  }

  function resetOpticalZoomPan() {
    state.optZoom = 1.0;
    state.optPanX = 0;
    state.optPanY = 0;
    applyOpticalTransform();
  }

  function setOpticalViewMode(mode) {
    state.optViewMode = mode;
    [els.btnViewOriginal, els.btnViewProcessed, els.btnViewCompare].forEach((b) => {
      b.classList.toggle("active", b.dataset.vmode === mode);
    });
    if (!state.optSession) return;

    if (mode === "compare") {
      els.optPanStage.classList.add("hidden");
      els.optCompareStage.classList.remove("hidden");
      els.optCompareBefore.src = state.optSession.original_preview_data_url;
      els.optCompareAfter.src = state.optSession.processed_preview_data_url;
      updateCompareSlider(Number(els.compareSlider.value));
    } else {
      els.optCompareStage.classList.add("hidden");
      els.optPanStage.classList.remove("hidden");
      if (mode === "original") {
        els.optDisplayImg.src = state.optSession.original_preview_data_url;
        els.optModeBadge.textContent = t("optical.tagOriginal");
      } else {
        els.optDisplayImg.src = state.optSession.processed_preview_data_url;
        els.optModeBadge.textContent = t("optical.tagProcessed");
      }
      applyOpticalTransform();
    }
  }

  function updateCompareSlider(pct) {
    const clamped = Math.max(5, Math.min(95, pct));
    els.compareBeforeClip.style.clipPath = `inset(0 ${100 - clamped}% 0 0)`;
    els.compareDivider.style.left = `${clamped}%`;
  }

  function renderOpticalSession(data) {
    if (els.optInspectorWrap) els.optInspectorWrap.classList.remove("hidden");
    els.optTelemetry.classList.remove("hidden");

    const acq = data.acquisition;
    const prep = data.preprocessing;
    const q = data.quality;
    const srcLabel = acq.source_type === "camera" ? t("optical.sourceCamera") : t("optical.sourceUpload");
    els.optSessionMeta.textContent = t("optical.sessionMeta", {
      source: srcLabel,
      w: acq.width,
      h: acq.height,
      pw: prep.processed_dimensions[0],
      ph: prep.processed_dimensions[1],
      time: acq.captured_at,
    });

    setOpticalViewMode(state.optViewMode);

    const statusClass =
      q.status === "suitable"
        ? "status-suitable"
        : q.status === "suitable_with_limitations"
          ? "status-limitations"
          : "status-insufficient";
    els.optQualityBanner.className = `quality-banner ${statusClass}`;
    els.optQualityLabel.textContent = I18N.translateQualityStatus(q.status, q.status_label);
    const cf = prep.color_fidelity || {};
    els.optQualitySummary.textContent = t("optical.qualityColorSummary", {
      delta: cf.delta_ab ?? 0,
      limit: cf.max_allowed_delta_ab ?? 9.0,
      state: cf.color_preserved ? t("optical.colorPreservedOk") : t("optical.colorGuardTriggered"),
    });
    els.optQualityScore.textContent = `${q.score_pct} / 100`;

    const m = q.metrics || {};
    const csLab = prep.color_space_summary && prep.color_space_summary.median_cielab_LabC;
    const csStr = csLab ? `L*${Math.round(csLab[0])} a*${Math.round(csLab[1])} b*${Math.round(csLab[2])}` : "—";
    els.optMetricsGrid.innerHTML = `
      <div class="opt-metric-tile"><span>${t("optical.metricResolution")}</span><strong>${m.width}&times;${m.height}</strong></div>
      <div class="opt-metric-tile"><span>${t("optical.metricSharpness")}</span><strong>${m.sharpness_laplacian_var}</strong></div>
      <div class="opt-metric-tile"><span>${t("optical.metricLuminance")}</span><strong>${Math.round((m.mean_luminance || 0) * 100)}%</strong></div>
      <div class="opt-metric-tile"><span>${t("optical.metricUniformity")}</span><strong>${Math.round((m.illumination_uniformity || 0) * 100)}%</strong></div>
      <div class="opt-metric-tile"><span>${t("optical.metricReflections")}</span><strong>${m.reflection_hotspot_pct ?? 0}%</strong></div>
      <div class="opt-metric-tile"><span>${t("optical.metricNoise")}</span><strong>${m.noise_sigma}</strong></div>
      <div class="opt-metric-tile"><span>${t("optical.metricFlowerCoverage")}</span><strong>${m.flower_visible ? `${m.flower_coverage_pct}%` : t("optical.flowerNotIsolated")}</strong></div>
      <div class="opt-metric-tile"><span>${t("optical.metricDeltaAb")}</span><strong>${cf.delta_ab ?? 0}</strong></div>
      <div class="opt-metric-tile"><span>${t("optical.metricColorSpace")}</span><strong>${csStr}</strong></div>
    `;

    const sevMap = {
      high: t("optical.severityHigh"),
      medium: t("optical.severityMedium"),
      low: t("optical.severityLow"),
    };
    const rows = [];
    (q.issues || []).forEach((iss) => {
      const sevText = sevMap[iss.severity] || String(iss.severity || "").toUpperCase();
      rows.push(`<li><strong>[${sevText}]</strong> ${I18N.translateQualityIssue(iss, m)}</li>`);
    });
    I18N.translateQualityRecommendations(q.issues, q.recommendations).forEach((rec) => {
      rows.push(`<li><em>${t("optical.recommendationPrefix")}</em> ${rec}</li>`);
    });
    els.optAdviceList.innerHTML = rows.join("");

    els.optOpsLog.innerHTML = (prep.operations_log || [])
      .map(
        (op) => `
        <div class="opt-op-row">
          <span><strong>${I18N.translatePreprocessStep(op.step)}</strong></span>
          <span>${op.applied ? t("optical.opApplied") : t("optical.opSkipped")} &mdash; ${I18N.translatePreprocessDetail(op.detail)}</span>
        </div>`
      )
      .join("");

    els.btnAnalyze.disabled = !(state.statusData && state.statusData.model_loaded);
  }

  async function sendOpticalToAI() {
    if (!state.optSession) return;
    els.btnAnalyze.disabled = true;
    els.btnAnalyze.textContent = t("optical.btnSendingToAI");
    if (els.scanOverlay) els.scanOverlay.classList.remove("hidden");
    const steps = [
      t("analysis.scanStep1"),
      t("analysis.scanStep2"),
      t("analysis.scanStep3"),
      t("analysis.scanStep4"),
    ];
    let stepIdx = 0;
    if (els.scanStatusText) els.scanStatusText.textContent = steps[0];
    const timer = setInterval(() => {
      stepIdx = Math.min(stepIdx + 1, steps.length - 1);
      if (els.scanStatusText) els.scanStatusText.textContent = steps[stepIdx];
    }, 320);

    try {
      const fd = new FormData();
      fd.append("use_processed", els.chkSendProcessed.checked ? "true" : "false");
      const res = await fetch(`/api/optical/analyze/${state.optSession.session_id}`, { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "AI analysis failed.");

      state.selectedFile = state.optActiveFile;
      const previewSrc =
        (data.optical_context && data.optical_context.processed_preview_data_url) ||
        state.optSession.processed_preview_data_url;
      els.btnReset.classList.remove("hidden");

      renderResult(data);
      const srcKey =
        state.optSession.acquisition.source_type === "camera"
          ? "history.sourceOpticalCamera"
          : "history.sourceOpticalUpload";
      recordHistoryEntry(previewSrc, data, srcKey);
    } catch (err) {
      alert(t("optical.errAnalyzePrefix", { msg: err.message }));
    } finally {
      clearInterval(timer);
      if (els.scanOverlay) els.scanOverlay.classList.add("hidden");
      els.btnAnalyze.textContent = t("analysis.btnAnalyze");
      els.btnAnalyze.disabled = !state.optSession;
    }
  }

  function setupOpticalEvents() {
    els.btnModeUpload.addEventListener("click", () => setOpticalSourceMode("upload"));
    els.btnModeCamera.addEventListener("click", () => setOpticalSourceMode("camera"));
    els.btnCameraFallbackUpload.addEventListener("click", () => setOpticalSourceMode("upload"));

    els.btnOptChooseFile.addEventListener("click", (e) => {
      e.stopPropagation();
      els.optFileInput.click();
    });
    els.btnOptReplace.addEventListener("click", (e) => {
      e.stopPropagation();
      els.optFileInput.click();
    });
    els.btnOptClear.addEventListener("click", (e) => {
      e.stopPropagation();
      clearOpticalSession();
    });
    els.optDropzone.addEventListener("click", () => {
      if (!state.optSession) els.optFileInput.click();
    });
    els.optFileInput.addEventListener("change", () => {
      if (els.optFileInput.files && els.optFileInput.files[0]) {
        prepareOpticalImage(els.optFileInput.files[0], "upload");
      }
    });

    ["dragenter", "dragover"].forEach((evt) => {
      els.optDropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        els.optDropzone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      els.optDropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        els.optDropzone.classList.remove("dragover");
      });
    });
    els.optDropzone.addEventListener("drop", (e) => {
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files[0]) prepareOpticalImage(files[0], "upload");
    });

    els.btnCamStart.addEventListener("click", startCameraStream);
    els.btnCamCapture.addEventListener("click", captureCameraFrame);
    els.btnCamStop.addEventListener("click", stopCameraStream);
    els.btnCamClearCaptures.addEventListener("click", () => {
      state.cameraCaptures.forEach((c) => URL.revokeObjectURL(c.previewUrl));
      state.cameraCaptures = [];
      state.activeCaptureId = null;
      renderCaptureStrip();
    });

    els.btnOptReprocess.addEventListener("click", reprocessOpticalSession);
    els.btnAnalyze.addEventListener("click", sendOpticalToAI);
    els.btnReset.addEventListener("click", clearOpticalSession);

    [els.btnViewOriginal, els.btnViewProcessed, els.btnViewCompare].forEach((b) => {
      b.addEventListener("click", () => setOpticalViewMode(b.dataset.vmode));
    });
    els.compareSlider.addEventListener("input", (e) => updateCompareSlider(Number(e.target.value)));

    els.btnZoomIn.addEventListener("click", () => {
      state.optZoom = Math.min(3.0, +(state.optZoom + 0.25).toFixed(2));
      applyOpticalTransform();
    });
    els.btnZoomOut.addEventListener("click", () => {
      state.optZoom = Math.max(0.5, +(state.optZoom - 0.25).toFixed(2));
      if (state.optZoom <= 1.0) {
        state.optPanX = 0;
        state.optPanY = 0;
      }
      applyOpticalTransform();
    });
    els.btnZoomFit.addEventListener("click", resetOpticalZoomPan);

    els.optPanStage.addEventListener("mousedown", (e) => {
      if (state.optZoom <= 1.0) return;
      state.optDragging = true;
      state.optDragStartX = e.clientX - state.optPanX;
      state.optDragStartY = e.clientY - state.optPanY;
      els.optPanStage.classList.add("dragging");
    });
    window.addEventListener("mousemove", (e) => {
      if (!state.optDragging) return;
      state.optPanX = e.clientX - state.optDragStartX;
      state.optPanY = e.clientY - state.optDragStartY;
      applyOpticalTransform();
    });
    window.addEventListener("mouseup", () => {
      if (!state.optDragging) return;
      state.optDragging = false;
      els.optPanStage.classList.remove("dragging");
    });
  }

  // -------------------------------------------------------------------------
  // OPTICAL CALIBRATION CONTROLS & HISTORY
  // -------------------------------------------------------------------------
  async function loadCalibrationState() {
    try {
      const res = await fetch("/api/optical/calibration");
      if (!res.ok) return;
      const data = await res.json();
      state.calProfile = data.active_profile;
      state.calHistory = data.history || [];
      renderCalibrationState(state.calProfile, state.calHistory);
    } catch {
      // Non-fatal
    }
  }

  function renderCalibrationState(profile, history) {
    if (!profile || !els.calStatusPill) return;
    const st = profile.overall_status || "uncalibrated";
    els.calStatusPill.className =
      st === "calibrated"
        ? "cal-status-pill cal-calibrated"
        : st === "partially_calibrated"
          ? "cal-status-pill cal-partial"
          : "cal-status-pill cal-uncalibrated";
    const statusText =
      st === "calibrated"
        ? t("optical.calStatusCalibrated")
        : st === "partially_calibrated"
          ? t("optical.calStatusPartial")
          : t("optical.calStatusUncalibrated");
    els.calStatusPill.textContent = statusText;
    if (els.dashCalVal) els.dashCalVal.textContent = statusText;

    const wb = profile.white_balance_color || {};
    const ill = profile.illumination || {};
    const cam = profile.camera_intrinsics || {};
    els.calSummaryGrid.innerHTML = `
      <div class="opt-metric-tile"><span>WB</span><strong>${wb.calibrated ? (wb.method || "OK") : "—"}</strong></div>
      <div class="opt-metric-tile"><span>${t("optical.metricUniformity")}</span><strong>${ill.calibrated ? `${Math.round((ill.uniformity_score || 0) * 100)}%` : "—"}</strong></div>
      <div class="opt-metric-tile"><span>Lens k1</span><strong>${cam.calibrated ? (cam.radial_distortion && cam.radial_distortion.k1) : "—"}</strong></div>
    `;

    if (!history || history.length === 0) {
      els.calHistoryList.innerHTML = `<div class="cal-hist-item">${t("optical.calHistoryEmpty")}</div>`;
    } else {
      els.calHistoryList.innerHTML = history
        .slice(0, 6)
        .map(
          (h) =>
            `<div class="cal-hist-item"><strong>${h.stage}</strong> (${h.validated ? "OK" : "FAIL"}) &middot; ${h.timestamp}<br/>${h.summary}</div>`
        )
        .join("");
    }
  }

  function setupCalibrationEvents() {
    if (!els.calFileInput) return;
    const trigger = (action) => {
      state.pendingCalAction = action;
      els.calFileInput.value = "";
      els.calFileInput.click();
    };
    if (els.btnCalWbCard) els.btnCalWbCard.addEventListener("click", () => trigger("wb_card"));
    if (els.btnCalColorChart) els.btnCalColorChart.addEventListener("click", () => trigger("color_chart"));
    if (els.btnCalIllum) els.btnCalIllum.addEventListener("click", () => trigger("illumination"));
    if (els.btnCalCamera) els.btnCalCamera.addEventListener("click", () => trigger("camera"));

    if (els.btnCalReset) {
      els.btnCalReset.addEventListener("click", async () => {
        const res = await fetch("/api/optical/calibration/reset", { method: "POST" });
        if (res.ok) {
          const data = await res.json();
          state.calProfile = data.active_profile;
          state.calHistory = data.history || [];
          renderCalibrationState(state.calProfile, state.calHistory);
          els.calFeedback.textContent = `${t("optical.calDonePrefix")} ${t("optical.calStatusUncalibrated")}`;
          els.calFeedback.classList.remove("hidden");
        }
      });
    }

    els.calFileInput.addEventListener("change", async () => {
      const file = els.calFileInput.files && els.calFileInput.files[0];
      if (!file || !state.pendingCalAction) return;
      els.calFeedback.textContent = t("optical.calWorking");
      els.calFeedback.classList.remove("hidden");

      const fd = new FormData();
      fd.append("file", file);
      let url = "/api/optical/calibration/white-balance";
      if (state.pendingCalAction === "wb_card") fd.append("mode", "neutral_card");
      else if (state.pendingCalAction === "color_chart") fd.append("mode", "color_chart");
      else if (state.pendingCalAction === "illumination") url = "/api/optical/calibration/illumination";
      else if (state.pendingCalAction === "camera") url = "/api/optical/calibration/camera";

      try {
        const res = await fetch(url, { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Calibration failed.");
        state.calProfile = data.active_profile;
        state.calHistory = data.history || [];
        renderCalibrationState(state.calProfile, state.calHistory);
        const lastMsg = (state.calHistory[0] && state.calHistory[0].summary) || "OK";
        els.calFeedback.textContent = `${t("optical.calDonePrefix")} ${lastMsg}`;
      } catch (err) {
        els.calFeedback.textContent = `${t("optical.calDonePrefix")} ${err.message}`;
      }
    });
  }

  // -------------------------------------------------------------------------
  // UNIFIED FLORAL ANALYSIS — YOLO ANNOTATION & HISTORY CONTROLS
  // -------------------------------------------------------------------------
  function setupDirectUploadEvents() {
    if (els.btnSaveYolo) {
      els.btnSaveYolo.addEventListener("click", async () => {
        if (!state.selectedFile || !state.lastResult || !state.lastResult.flower_counting) return;
        const dets = state.lastResult.flower_counting.detections || [];
        if (dets.length === 0) return;
        els.btnSaveYolo.disabled = true;
        els.yoloSaveStatus.textContent = t("analysis.yoloSaving");
        try {
          const fd = new FormData();
          fd.append("file", state.selectedFile);
          fd.append("boxes_json", JSON.stringify(dets.map((d) => ({ class_id: d.class_id, bbox: d.bbox }))));
          fd.append("split", "train");
          const res = await fetch("/api/yolo/annotate", { method: "POST", body: fd });
          const out = await res.json();
          if (!res.ok) throw new Error(out.detail || "Failed to save annotation.");
          els.yoloSaveStatus.textContent = t("analysis.yoloSaved", { n: out.num_boxes, id: out.image_id });
        } catch (err) {
          els.yoloSaveStatus.textContent = t("analysis.yoloError", { msg: err.message });
        } finally {
          els.btnSaveYolo.disabled = false;
        }
      });
    }

    els.btnClearHistory.addEventListener("click", () => {
      state.history = [];
      renderHistory();
      els.dashHistoryVal.textContent = "0";
    });
  }

  function fileToDataUrl(file) {
    return new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.readAsDataURL(file);
    });
  }

  function recordHistoryEntry(thumbUrl, result, sourceKey) {
    state.history.unshift({
      id: Date.now(),
      timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
      sourceKey,
      thumbUrl,
      result,
    });
    if (state.history.length > 20) state.history.pop();
    els.dashHistoryVal.textContent = String(state.history.length);
    renderHistory();
  }

  function renderResult(data) {
    state.lastResult = data;
    els.resultPlaceholder.classList.add("hidden");
    els.resultContent.classList.remove("hidden");

    const color = data.ui_color || { primary: "#64748B", soft_bg: "#F8FAFC", border: "#CBD5E1", text: "#334155" };

    els.reliabilityBar.className = `reliability-bar ${data.is_reliable ? "is-reliable" : "is-uncertain"}`;
    els.reliabilityText.textContent = I18N.translateReliabilityLabel(data);
    els.latencyChip.textContent = data.model_meta ? `${data.model_meta.latency_ms} ms` : "";

    // Explicit Scientific Classification Bridge Card
    const cs = data.color_summary || null;
    const mainC = cs && cs.main_flower_color ? cs.main_flower_color : null;
    const addCs = (cs && cs.additional_flower_colors) || [];
    const heroKey =
      data.arrangement_type === "mixed_colors"
        ? "mixed_colors"
        : data.status === "unsupported"
          ? "unsupported"
          : (mainC && mainC.class_id) || data.predicted_class_id || "uncertain";

    const mainColorName = mainC
      ? I18N.translateColor(mainC.class_id, mainC.flower_color_label)
      : I18N.translateColor(heroKey, data.predicted_flower_color || "Uncertain");
    const mainAccent = (mainC && mainC.ui_color && mainC.ui_color.primary) || color.primary;

    els.diagnosisHero.style.borderColor = mainAccent;
    els.factMainColor.innerHTML = `<span class="color-cell"><span class="legend-swatch" style="background:${mainAccent}; width:13px; height:13px"></span><span>${mainColorName}</span></span>`;
    els.factAdditionalColors.textContent =
      addCs.length > 0
        ? addCs.map((c) => `${I18N.translateColor(c.class_id, c.flower_color_label)} (${c.flower_count})`).join(", ")
        : t("analysis.none");

    els.heroCondition.textContent = I18N.translateDisplayLabel(heroKey, data.display_label);
    els.heroCondition.style.color = mainAccent;
    els.heroSubdetail.textContent = I18N.translateBeanCondition(heroKey, data.simulated_bean_condition);

    els.confidenceBadge.style.borderColor = mainAccent;
    els.confValue.style.color = mainAccent;
    els.confValue.textContent = `${data.confidence_pct}%`;

    els.resultExplanation.textContent = I18N.translateExplanation(data);

    // Uncertainty notice
    if (data.uncertainty_reasons && data.uncertainty_reasons.length > 0) {
      els.uncertaintyBox.classList.remove("hidden");
      els.uncertaintyList.innerHTML = data.uncertainty_reasons
        .map((r) => `<li>${I18N.translateUncertaintyReason(r)}</li>`)
        .join("");
    } else {
      els.uncertaintyBox.classList.add("hidden");
    }

    // Individual Flower Detection & Counting
    const fc = data.flower_counting || null;
    if (fc && fc.total_flowers > 0 && fc.annotated_preview_data_url) {
      els.countingPanel.classList.remove("hidden");
      const total = fc.total_flowers;
      els.totalFlowersBadge.textContent =
        total === 1
          ? t("analysis.totalIdentifiedOne", { n: total })
          : t("analysis.totalIdentifiedMany", { n: total });
      els.annotatedFlowersImg.src = fc.annotated_preview_data_url;

      const mcLabel = mainC
        ? I18N.translateColor(mainC.class_id, mainC.flower_color_label)
        : t("colors.uncertain");
      const mcUi = mainC
        ? mainC.ui_color
        : { primary: "#64748B", soft_bg: "#F8FAFC", border: "#CBD5E1", text: "#334155" };
      const addLabel =
        addCs.length > 0
          ? addCs.map((c) => `${I18N.translateColor(c.class_id, c.flower_color_label)} (${c.flower_count})`).join(" · ")
          : t("analysis.none");
      const uncCnt = (cs && (cs.uncertain_or_obscured_count ?? cs.uncertain_flower_count)) || 0;
      const uncSuffix = uncCnt > 0 ? t("analysis.bannerUncertain", { n: uncCnt }) : "";
      const overallPct =
        cs && typeof cs.overall_analysis_confidence_pct === "number" && cs.overall_analysis_confidence_pct > 0
          ? t("analysis.bannerOverall", { pct: cs.overall_analysis_confidence_pct.toFixed(1) })
          : "";
      els.colorSummaryBanner.innerHTML = `
        <span class="summary-pill-main" style="background:${mcUi.soft_bg}; border-color:${mcUi.primary}; color:${mcUi.text}">
          <span class="legend-swatch" style="background:${mcUi.primary}"></span>
          ${t("analysis.bannerMainColor", { color: mcLabel })}
        </span>
        <span class="summary-pill-add">${t("analysis.bannerAdditional", {
          colors: addLabel,
          overall: overallPct,
          uncertain: uncSuffix,
        })}</span>
      `;

      const legendMap = {};
      ((state.statusData && state.statusData.legend) || []).forEach((it) => {
        legendMap[it.class_id] = it;
      });
      legendMap["uncertain"] = {
        flower_color_label: "Uncertain",
        ui_color: { primary: "#64748B", soft_bg: "#F8FAFC", border: "#CBD5E1", text: "#334155" },
      };

      const order = ["white", "pink_magenta", "yellow", "orange", "red"];
      if (fc.counts_by_category && fc.counts_by_category.uncertain > 0) order.push("uncertain");
      els.countsGrid.innerHTML = "";
      order.forEach((cid) => {
        const cnt = (fc.counts_by_category && fc.counts_by_category[cid]) || 0;
        const meta = legendMap[cid] || {
          flower_color_label: cid,
          ui_color: { primary: "#64748B", soft_bg: "#F8FAFC", border: "#CBD5E1", text: "#334155" },
        };
        const uc = meta.ui_color;
        const tile = document.createElement("div");
        tile.className = `count-card ${cnt === 0 ? "zero-count" : ""}`;
        tile.style.background = cnt > 0 ? uc.soft_bg : "var(--surface)";
        tile.style.borderColor = cnt > 0 ? uc.primary : "var(--border)";
        tile.style.color = cnt > 0 ? uc.text : "var(--text-muted)";
        tile.innerHTML = `
          <span class="count-num" style="color:${cnt > 0 ? uc.primary : "var(--text-subtle)"}">${cnt}</span>
          <span class="count-name">${I18N.translateColor(cid, meta.flower_color_label)}</span>
          <span class="count-unit">${cnt === 1 ? t("analysis.flowerUnitOne") : t("analysis.flowerUnitMany")}</span>
        `;
        els.countsGrid.appendChild(tile);
      });

      const dets = fc.detections || [];
      if (dets.length > 0) {
        els.detectionsListWrap.classList.remove("hidden");
        els.detectionsChips.innerHTML = "";
        dets.forEach((d) => {
          const uc = d.ui_color;
          const chip = document.createElement("span");
          chip.className = "det-chip";
          chip.style.background = uc.soft_bg;
          chip.style.borderColor = uc.border;
          chip.style.color = uc.text;
          const cName = I18N.translateColor(d.class_id, d.flower_color_label);
          const dLbl = I18N.translateDisplayLabel(d.class_id, d.display_label);
          const confPart = d.class_id === "uncertain" ? t("colors.uncertain") : `${d.confidence_pct}%`;
          chip.innerHTML =
            `<span class="legend-swatch" style="background:${uc.primary}"></span>` +
            `#${d.flower_id} ${cName} &rarr; ${dLbl} &middot; ${confPart}`;
          els.detectionsChips.appendChild(chip);
        });
      } else {
        els.detectionsListWrap.classList.add("hidden");
      }
    } else {
      els.countingPanel.classList.add("hidden");
    }

    // Show multi-category cards ONLY when multiple colors are genuinely detected
    const detectedCats = data.detected_categories || [];
    if (detectedCats.length > 1) {
      els.multiDetectSection.classList.remove("hidden");
      els.multiDetectTitle.textContent = t("analysis.multiTitleMany", { n: detectedCats.length });
      els.multiDetectGrid.innerHTML = "";
      detectedCats.forEach((cat) => {
        const cc = cat.ui_color;
        const card = document.createElement("div");
        card.className = "detect-card";
        card.style.background = cc.soft_bg;
        card.style.borderColor = cc.primary;
        card.style.color = cc.text;
        card.innerHTML = `
          <div class="detect-card-top">
            <span>${t("analysis.detectedFlowersCard", { color: I18N.translateColor(cat.class_id, cat.flower_color_label) })}</span>
            <span class="detect-card-conf" style="color:${cc.primary}; border-color:${cc.border}">${cat.confidence_pct}%</span>
          </div>
          <div class="detect-card-state">${t("analysis.simulatedBeanStateLine", { label: I18N.translateDisplayLabel(cat.class_id, cat.display_label) })}</div>
          <div class="detect-card-sub">${I18N.translateBeanCondition(cat.class_id, cat.simulated_bean_condition)}</div>
        `;
        els.multiDetectGrid.appendChild(card);
      });
    } else {
      els.multiDetectSection.classList.add("hidden");
    }

    // Secondary Technical Details (inside expandable <details>)
    const octx = data.optical_context || null;
    if (octx && octx.original_preview_data_url && octx.processed_preview_data_url) {
      els.opticalContextStrip.classList.remove("hidden");
      const qStatus = octx.quality ? I18N.translateQualityStatus(octx.quality.status, octx.quality.status_label) : "";
      const dAb =
        octx.preprocessing && octx.preprocessing.color_fidelity ? octx.preprocessing.color_fidelity.delta_ab : 0;
      const srcShort = octx.source_type === "camera" ? t("optical.sourceCamera") : t("optical.sourceUpload");
      els.optCtxBadge.textContent = `${srcShort} · ${qStatus} · Δab=${dAb}`;
      els.ctxOrigImg.src = octx.original_preview_data_url;
      els.ctxProcImg.src = octx.processed_preview_data_url;
    } else {
      els.opticalContextStrip.classList.add("hidden");
    }

    const seg = data.segmentation || null;
    if (seg && seg.overlay_preview_data_url) {
      els.roiPanel.classList.remove("hidden");
      els.roiOverlayImg.src = seg.overlay_preview_data_url;
      if (seg.flower_detected && seg.isolated_preview_data_url) {
        els.roiIsolatedWrap.classList.remove("hidden");
        els.roiIsolatedImg.src = seg.isolated_preview_data_url;
        els.roiStatsChip.textContent = t("analysis.roiStats", {
          flower: Math.round((seg.flower_area_ratio || 0) * 100),
          bg: Math.round((seg.background_suppressed_ratio || 0) * 100),
        });
      } else {
        els.roiIsolatedWrap.classList.add("hidden");
        els.roiStatsChip.textContent = t("analysis.roiNone");
      }
    } else {
      els.roiPanel.classList.add("hidden");
    }

    const isMulti = data.task_type === "multilabel";
    els.probSectionTitle.textContent = isMulti ? t("analysis.probTitleMulti") : t("analysis.probTitleSingle");
    els.probBars.innerHTML = "";
    (data.probabilities || []).forEach((item) => {
      const row = document.createElement("div");
      row.className = "prob-row";
      const detectedBadge = item.detected
        ? `<span class="prob-tag" style="background:${item.ui_color.primary}; color:#ffffff">${t("analysis.probDetectedTag")}</span>`
        : "";
      const threshMark =
        isMulti && item.threshold_pct
          ? `<span class="prob-thresh-mark" style="left:${Math.min(98, Math.max(2, item.threshold_pct))}%" title="${t("analysis.probThreshTitle", { pct: item.threshold_pct })}"></span>`
          : "";
      row.innerHTML = `
        <div class="prob-row-head">
          <div class="prob-cat-left">
            <span class="legend-swatch" style="background:${item.ui_color.primary}"></span>
            <span>${I18N.translateColor(item.class_id, item.flower_color_label)}</span>
            <span class="prob-tag" style="background:${item.ui_color.soft_bg}; color:${item.ui_color.text}; border:1px solid ${item.ui_color.border}">
              ${I18N.translateDisplayLabel(item.class_id, item.display_label)}
            </span>
            ${detectedBadge}
          </div>
          <strong>${item.percentage.toFixed(1)}%</strong>
        </div>
        <div class="prob-track">
          <div class="prob-fill" style="width:${Math.max(item.percentage, 0.5)}%; background:${item.ui_color.primary}"></div>
          ${threshMark}
        </div>
      `;
      els.probBars.appendChild(row);
    });

    const simStr =
      data.ood_cosine_similarity !== null
        ? `${data.ood_cosine_similarity} ${t("analysis.techOodMin", { val: data.ood_threshold })}`
        : "N/A";
    els.techGrid.innerHTML = `
      <div class="tech-item"><strong>${t("analysis.techOod")}</strong> ${simStr}</div>
      <div class="tech-item"><strong>${t("analysis.techEntropy")}</strong> ${data.normalized_entropy}</div>
      <div class="tech-item"><strong>${t("analysis.techResolution")}</strong> ${data.image_dimensions.width}&times;${data.image_dimensions.height}</div>
      <div class="tech-item"><strong>${t("analysis.techDevice")}</strong> ${data.model_meta.device}</div>
    `;
  }

  function renderHistory() {
    if (state.history.length === 0) {
      els.historyEmpty.classList.remove("hidden");
      els.historyStrip.classList.add("hidden");
      return;
    }
    els.historyEmpty.classList.add("hidden");
    els.historyStrip.classList.remove("hidden");
    els.historyStrip.innerHTML = "";

    state.history.forEach((entry) => {
      const r = entry.result;
      const c = r.ui_color;
      const card = document.createElement("div");
      card.className = "history-item";
      const totalF = (r.flower_counting && r.flower_counting.total_flowers) || 0;
      const heroKey =
        r.arrangement_type === "mixed_colors"
          ? "mixed_colors"
          : r.status === "unsupported"
            ? "unsupported"
            : r.predicted_class_id || "uncertain";
      const dispLbl = I18N.translateDisplayLabel(heroKey, r.display_label);
      const colorLbl = I18N.translateColor(heroKey, r.predicted_flower_color);
      const unit = totalF === 1 ? t("analysis.flowerUnitOne") : t("analysis.flowerUnitMany");
      card.innerHTML = `
        <img class="history-thumb" src="${entry.thumbUrl}" alt="${r.filename}" />
        <div class="history-info">
          <span class="history-badge" style="background:${c.soft_bg}; color:${c.text}; border:1px solid ${c.border}">
            ${colorLbl} &rarr; ${dispLbl} (${r.confidence_pct}%)
          </span>
          <div class="history-sub">${totalF} ${unit} &middot; ${t(entry.sourceKey)}</div>
          <div class="history-sub">${entry.timestamp} &middot; ${r.filename}</div>
        </div>
      `;
      card.addEventListener("click", () => {
        if (els.optInspectorWrap) els.optInspectorWrap.classList.remove("hidden");
        els.optPanStage.classList.remove("hidden");
        els.optCompareStage.classList.add("hidden");
        els.optDisplayImg.src = entry.thumbUrl;
        els.btnReset.classList.remove("hidden");
        renderResult(r);
        switchTab("analysis");
      });
      els.historyStrip.appendChild(card);
    });
  }

  // -------------------------------------------------------------------------
  // DATASET STAGING & REVIEW QUEUE
  // -------------------------------------------------------------------------
  function setupStagingForm() {
    els.stageForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const fileInput = document.getElementById("stageFile");
      if (!fileInput.files || !fileInput.files[0]) return;
      const checked = Array.from(document.querySelectorAll('input[name="stageLabels"]:checked')).map((el) => el.value);
      if (checked.length === 0) {
        els.stageFeedback.className = "form-feedback err";
        els.stageFeedback.textContent = t("dataset.errNoLabel");
        els.stageFeedback.classList.remove("hidden");
        return;
      }

      const fd = new FormData();
      fd.append("file", fileInput.files[0]);
      fd.append("proposed_label", checked.join("|"));
      fd.append("author", document.getElementById("stageAuthor").value);
      fd.append("source_note", document.getElementById("stageSource").value);
      fd.append("license_name", document.getElementById("stageLicense").value);

      els.stageFeedback.classList.add("hidden");
      try {
        const res = await fetch("/api/staging/submit", { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Staging failed.");
        els.stageFeedback.className = "form-feedback ok";
        els.stageFeedback.textContent = t("dataset.stagedSuccess", { id: data.item_id, label: data.proposed_label });
        els.stageFeedback.classList.remove("hidden");
        els.stageForm.reset();
        if (els.stageLicense) els.stageLicense.value = t("dataset.defaultLicense");
        loadStagingQueue();
      } catch (err) {
        els.stageFeedback.className = "form-feedback err";
        els.stageFeedback.textContent = err.message;
        els.stageFeedback.classList.remove("hidden");
      }
    });
    els.btnRefreshStaging.addEventListener("click", () => {
      loadStagingQueue();
      loadDatasetSummary();
    });
    if (els.btnRefreshDatasetSummary) {
      els.btnRefreshDatasetSummary.addEventListener("click", loadDatasetSummary);
    }
  }

  function renderStagingList(items) {
    if (!items || items.length === 0) {
      els.stagingList.innerHTML = `<div class="history-empty">${t("dataset.queueEmpty")}</div>`;
      return;
    }
    els.stagingList.innerHTML = "";
    items.forEach((item) => {
      const row = document.createElement("div");
      row.className = "staging-item";
      const isPending = item.status === "pending_review";
      row.innerHTML = `
        <div>
          <strong>${item.item_id}</strong> &middot; <code>${item.proposed_label}</code>
          <div class="history-sub">${item.original_filename} &middot; ${t("dataset.statusLabel")} <strong>${I18N.translateStagingStatus(item.status)}</strong></div>
        </div>
        ${
          isPending
            ? `<div class="staging-actions">
                <button type="button" class="btn-primary btn-sm" data-approve="${item.item_id}">${t("dataset.btnApprove")}</button>
                <button type="button" class="btn-secondary btn-sm" data-reject="${item.item_id}">${t("dataset.btnReject")}</button>
              </div>`
            : ""
        }
      `;
      if (isPending) {
        row.querySelector(`[data-approve="${item.item_id}"]`).addEventListener("click", async () => {
          await fetch(`/api/staging/${item.item_id}/approve`, { method: "POST" });
          loadStagingQueue();
          loadDatasetSummary();
        });
        row.querySelector(`[data-reject="${item.item_id}"]`).addEventListener("click", async () => {
          await fetch(`/api/staging/${item.item_id}/reject`, { method: "POST" });
          loadStagingQueue();
          loadDatasetSummary();
        });
      }
      els.stagingList.appendChild(row);
    });
  }

  async function loadStagingQueue() {
    try {
      const res = await fetch("/api/staging");
      const data = await res.json();
      state.stagingItems = data.items || [];
      renderStagingList(state.stagingItems);
    } catch {
      els.stagingList.innerHTML = `<div class="history-empty">${t("dataset.queueError")}</div>`;
    }
  }

  // Bootstrap FloriIA (`pt-BR` default + Light/Dark theme persistence)
  I18N.init();
  initTheme();
  I18N.onChange(() => refreshDynamicTranslations());
  if (els.stageLicense) els.stageLicense.value = t("dataset.defaultLicense");

  setupNavigation();
  setupOpticalEvents();
  setupCalibrationEvents();
  setupDirectUploadEvents();
  setupStagingForm();
  loadStatus();
  loadCalibrationState();
})();
