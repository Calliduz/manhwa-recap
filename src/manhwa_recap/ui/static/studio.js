(() => {
  "use strict";

  const STEPS = [
    { id: "chapters", label: "Chapters" },
    { id: "script", label: "Script" },
    { id: "voice", label: "Voice & Music" },
    { id: "export", label: "Export" },
  ];

  const el = (id) => {
    const node = document.getElementById(id);
    if (!node) {
      throw new Error(`Missing required UI element: #${id}`);
    }
    return node;
  };

  function showBootError(message) {
    const banner = document.getElementById("boot-error");
    if (!banner) return;
    banner.textContent = `Studio failed to initialize: ${message}`;
    banner.hidden = false;
  }

  function init() {
    const state = {
      activeStep: "chapters",
      stageMode: "design", // "design" | "video"
      jobs: [],
      activeJobId: null,
      subscribedJobId: null,
      eventSource: null,
      previewJobId: null,
      previewOutputPath: null,
      uploadedScriptPath: null,
      scriptChapterIds: [],
      uploadedAudioPath: null,
      byoAudioParts: [],
      uploadedBgmPath: null,
      inspectedChapterCount: 0,
      lastSource: null,
      lastSourceId: "",
      bulkArchives: [],
      profiles: [],
      selectedProfileName: "",
      prepOutDir: null,
      combinedPromptText: "",
      preppedChapters: [],
      preppedBatches: [],
      scriptEstimate: null,
      readableScript: "",
      voChunks: [],
      scriptHasHook: false,
      scriptHookPreview: "",
      storageEstimate: null,
      storageAbortController: null,
      storageTimer: null,
      isSubmitting: false,
    };

    const naturalCollator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

    // Core UI handles
    const settingsDialog = el("settings-dialog");
    const confirmDialog = el("confirm-dialog");
    const shortcutsDialog = el("shortcuts-dialog");
    const undoBtn = el("undo-btn");
    const archiveUploadProgress = el("archive-upload-progress");
    const byoUploadProgress = el("byo-upload-progress");
    const globalDropOverlay = el("global-drop-overlay");
    const progressBar = el("render-progress");
    const activeProgressBox = el("active-progress-box");
    const topbarDot = el("topbar-dot");
    const topbarStatus = el("topbar-status");
    const progJobTitle = el("prog-job-title");
    const progPct = el("prog-pct");
    const progStage = el("prog-stage");
    const progCount = el("prog-count");
    const progMessage = el("prog-message");
    const progTime = el("prog-time");
    const cancelBtn = el("cancel-btn");
    const renderBtn = el("render-btn");
    const renderBtnLabel = el("render-btn-label");
    const monitorFrame = el("monitor-frame");
    const monitorTitle = el("monitor-title");
    const monitorEmpty = el("monitor-empty");
    const monitorEmptyTitle = el("monitor-empty-title");
    const monitorEmptySub = el("monitor-empty-sub");
    const previewVideo = el("preview-video");
    const stageDesignView = el("stage-design-view");
    const stageSafeZones = el("stage-safe-zones");
    const stageCaptionZone = el("stage-caption-zone");
    const stageCaptionBox = el("stage-caption-box");
    const stageModeBadge = el("stage-mode-badge");
    const stageModeDesignBtn = el("stage-mode-design");
    const stageModeVideoBtn = el("stage-mode-video");
    const openPreviewFolderBtn = el("open-preview-folder-btn");
    const queueList = el("queue-list");
    const queueSummary = el("queue-summary");
    const clearFinishedBtn = el("clear-finished-btn");
    const clearCacheBtn = el("clear-cache-btn");
    const clearCacheLabel = el("clear-cache-label");
    const openOutputsBtn = el("open-outputs-btn");
    const quitStudioBtn = el("quit-studio-btn");
    const quitStudioLabel = el("quit-studio-label");
    const toastRegion = el("toast-region");
    const liveAnnouncer = el("live-announcer");
    const pronRows = el("pron-rows");

    let lastCacheBytes = 0;
    let quitConfirmTimer = null;
    let draftSaveTimer = null;
    let isRestoringState = false;
    const undoStack = [];
    const redoStack = [];
    const MAX_UNDO_STACK = 30;
    const DRAFT_STORAGE_KEY = "manhwa_recap_studio_draft_v1";
    const BASE_TITLE = "Manhwa Recap Studio";

    // Lightweight closedby="any" fallback for older browsers
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const outside = (e, dialog) => {
        const r = dialog.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      for (const dialog of document.querySelectorAll('dialog[closedby="any"]')) {
        let pressedOutside = false;
        dialog.addEventListener("pointerdown", (e) => { pressedOutside = outside(e, dialog); });
        dialog.addEventListener("pointerup", (e) => { if (pressedOutside && outside(e, dialog)) dialog.close(); });
      }
    }

    function anyDialogOpen() {
      return settingsDialog.open || confirmDialog.open || shortcutsDialog.open;
    }

    // Reusable native <dialog> confirmation modal
    let confirmPendingResolve = null;
    function confirmAction({ title, message, confirmLabel = "Confirm", cancelLabel = "Cancel", tone = "danger" }) {
      if (confirmPendingResolve) {
        confirmPendingResolve(false);
        confirmPendingResolve = null;
      }
      el("confirm-title").textContent = title;
      el("confirm-message").textContent = message;
      const okBtn = el("confirm-ok-btn");
      okBtn.textContent = confirmLabel;
      okBtn.className = tone === "danger" ? "danger" : "btn-step-primary";
      el("confirm-cancel-btn").textContent = cancelLabel;
      confirmDialog.returnValue = "";
      confirmDialog.showModal();
      return new Promise((resolve) => {
        confirmPendingResolve = resolve;
      });
    }
    confirmDialog.addEventListener("close", () => {
      const accepted = confirmDialog.returnValue === "confirm";
      confirmDialog.returnValue = "";
      const fn = confirmPendingResolve;
      confirmPendingResolve = null;
      if (fn) fn(accepted);
    });

    // Shortcuts dialog
    el("open-shortcuts-btn").addEventListener("click", () => {
      if (!shortcutsDialog.open) shortcutsDialog.showModal();
    });

    // Button loading spinner helper
    function setButtonLoading(btn, loading, busyLabel = null, labelNode = null) {
      if (!btn) return;
      const target = labelNode || btn;
      if (loading) {
        if (!("origLabel" in btn.dataset)) {
          btn.dataset.origLabel = target.textContent;
        }
        btn.disabled = true;
        btn.dataset.loading = "true";
        btn.setAttribute("aria-busy", "true");
        if (busyLabel != null) target.textContent = busyLabel;
      } else {
        btn.disabled = false;
        delete btn.dataset.loading;
        btn.removeAttribute("aria-busy");
        if ("origLabel" in btn.dataset) {
          target.textContent = btn.dataset.origLabel;
          delete btn.dataset.origLabel;
        }
      }
    }

    // Formatting helpers
    function formatDuration(sec) {
      if (sec == null || !Number.isFinite(sec) || sec < 0) return "—";
      const s = Math.floor(sec);
      const m = Math.floor(s / 60);
      const rem = s % 60;
      if (m >= 60) {
        const h = Math.floor(m / 60);
        return `${h}:${String(m % 60).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
      }
      return `${m}:${String(rem).padStart(2, "0")}`;
    }

    function formatBytes(bytes) {
      if (!Number.isFinite(bytes) || bytes < 0) return "";
      if (bytes < 1024) return `${bytes} B`;
      if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
      if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
      return `${(bytes / (1024 * 1024 * 1024)).toFixed(1)} GB`;
    }

    function shortName(pathStr) {
      if (!pathStr) return "";
      const parts = pathStr.replace(/\\/g, "/").split("/").filter(Boolean);
      return parts[parts.length - 1] || pathStr;
    }

    function cleanChapterLabel(raw) {
      if (!raw) return "";
      let s = String(raw).trim();
      s = s.replace(/\.(cbz|zip|mp4|mp3|wav|m4a|json)$/i, "");
      s = s.replace(/^\d{3}_/, "");
      s = s.replace(/^[0-9a-f]{12}_/i, "");
      s = s.replace(/_[0-9a-f]{6}$/i, "");
      s = s.replace(/_+/g, " ").trim();
      return s || String(raw).trim();
    }

    function cleanJobLabel(rawLabel) {
      if (!rawLabel) return "";
      const m = String(rawLabel).match(/^(.+?)\s*\+\s*(\d+\s+more)$/i);
      if (m) return `${cleanChapterLabel(m[1])} + ${m[2]}`;
      return cleanChapterLabel(rawLabel);
    }

    const STAGE_LABELS = {
      queued: "Queued",
      starting: "Starting",
      align: "Aligning",
      slice: "Slicing",
      direct: "Scripting",
      audio: "Voiceover",
      onnx: "2.5D Layers",
      render: "Rendering",
      resume: "Resumed",
      mux: "Mastering",
      done: "Done",
      cancelled: "Cancelled",
      error: "Failed",
    };

    let activeTickBase = null;
    let activeTickTimer = null;

    function stopActiveTicker() {
      if (activeTickTimer) {
        clearInterval(activeTickTimer);
        activeTickTimer = null;
      }
      activeTickBase = null;
    }

    function renderActiveTimeText(elapsedS, etaS, status) {
      if (status === "done") return `${formatDuration(elapsedS)} · Done`;
      if (status === "cancelled" || status === "error") return formatDuration(elapsedS);
      if (status === "queued") return "Waiting in queue…";
      const etaLabel = etaS == null ? "Estimating…" : `ETA ${formatDuration(etaS)}`;
      return `${formatDuration(elapsedS)} · ${etaLabel}`;
    }

    function ensureActiveTicker() {
      if (activeTickTimer) return;
      activeTickTimer = setInterval(() => {
        if (!activeTickBase) {
          stopActiveTicker();
          return;
        }
        const delta = Math.max(0, (Date.now() - activeTickBase.ts) / 1000);
        const liveElapsed = activeTickBase.elapsed_s + delta;
        const liveEta = activeTickBase.eta_s == null ? null : Math.max(0, activeTickBase.eta_s - delta);
        progTime.textContent = renderActiveTimeText(liveElapsed, liveEta, "running");
      }, 1000);
    }

    function announce(message) {
      if (!message) return;
      liveAnnouncer.textContent = "";
      requestAnimationFrame(() => {
        liveAnnouncer.textContent = message;
      });
    }

    function showToast(message, tone = "ok", options = {}) {
      const { actionLabel = null, onAction = null, duration = null } = options;
      if (tone !== "error" && anyDialogOpen()) return;

      const item = document.createElement("div");
      item.className = "toast-item";
      item.dataset.tone = tone;
      item.setAttribute("role", tone === "error" ? "alert" : "status");

      const copy = document.createElement("div");
      copy.className = "toast-copy";
      copy.textContent = message;

      const actions = document.createElement("div");
      actions.className = "toast-actions";

      let timer = null;
      let closed = false;
      const remove = () => {
        if (closed) return;
        closed = true;
        clearTimeout(timer);
        item.dataset.closing = "true";
        setTimeout(() => item.remove(), 210);
      };
      const ms = duration ?? (actionLabel ? 6500 : (tone === "error" ? 6500 : 4000));
      const schedule = () => {
        clearTimeout(timer);
        timer = setTimeout(remove, ms);
      };

      if (actionLabel && typeof onAction === "function") {
        const actBtn = document.createElement("button");
        actBtn.type = "button";
        actBtn.className = "compact toast-action";
        actBtn.textContent = actionLabel;
        actBtn.addEventListener("click", () => {
          onAction();
          remove();
        });
        actions.appendChild(actBtn);
      }

      const closeBtn = document.createElement("button");
      closeBtn.type = "button";
      closeBtn.className = "toast-close";
      closeBtn.setAttribute("aria-label", "Dismiss notification");
      closeBtn.textContent = "×";
      closeBtn.addEventListener("click", remove);
      actions.appendChild(closeBtn);

      item.addEventListener("pointerenter", () => clearTimeout(timer));
      item.addEventListener("pointerleave", schedule);
      item.addEventListener("focusin", () => clearTimeout(timer));
      item.addEventListener("focusout", (e) => {
        if (!item.contains(e.relatedTarget)) schedule();
      });

      item.append(copy, actions);
      toastRegion.appendChild(item);

      const spoken = actionLabel ? `${message} Actions available.` : message;
      if (typeof document.ariaNotify === "function") {
        try { document.ariaNotify(spoken); } catch { announce(spoken); }
      } else {
        announce(spoken);
      }
      schedule();
    }

    // Undo / Redo & Draft Persistence
    function composerHasContent() {
      return Boolean(
        el("source-uri").value.trim()
        || state.bulkArchives.length > 0
        || state.uploadedScriptPath
        || state.byoAudioParts.length > 0
        || state.uploadedAudioPath
        || state.uploadedBgmPath
        || el("paste-script-json").value.trim()
        || el("output-path").value.trim()
      );
    }

    function captureComposerSnapshot() {
      return {
        sourceUri: el("source-uri").value,
        sourceType: el("source-type").value,
        inspectedChapterCount: state.inspectedChapterCount,
        chapterRangeHidden: el("chapter-range-wrap").hidden,
        chapterStart: el("chapter-start").value,
        chapterEnd: el("chapter-end").value,
        queueMode: document.querySelector('input[name="queue_mode"]:checked')?.value || "single",
        chaptersPerJob: el("chapters-per-job").value,
        bulkMode: document.querySelector('input[name="bulk_mode"]:checked')?.value || "separate",
        bulkArchives: state.bulkArchives.map((a) => ({ ...a })),
        archiveDzTitle: el("archive-dz-title").textContent,
        archiveDzSub: el("archive-dz-sub").textContent,
        scriptMode: document.querySelector('input[name="script_mode"]:checked')?.value || "prompt",
        chaptersPerPrompt: el("chapters-per-prompt").value,
        pasteScriptJson: el("paste-script-json").value,
        uploadedScriptPath: state.uploadedScriptPath,
        scriptChapterIds: [...(state.scriptChapterIds || [])],
        scriptEstimate: state.scriptEstimate ? { ...state.scriptEstimate } : null,
        readableScript: state.readableScript,
        voChunks: (state.voChunks || []).map((c) => ({ ...c })),
        scriptHasHook: Boolean(state.scriptHasHook),
        scriptHookPreview: state.scriptHookPreview || "",
        scriptFileLabel: el("script-file-label").textContent,
        scriptFileTone: el("script-file-label").dataset.tone || "",
        voiceMode: document.querySelector('input[name="voice_mode"]:checked')?.value || "byo",
        byoAudioParts: state.byoAudioParts.map((p) => ({ ...p })),
        uploadedAudioPath: state.uploadedAudioPath,
        byoTitle: byoTitle.textContent,
        byoSub: byoSub.textContent,
        uploadedBgmPath: state.uploadedBgmPath,
        bgmLabel: el("bgm-label").textContent,
        bgmTone: el("bgm-label").dataset.tone || "",
        bgmVolumeDb: el("bgm-volume-db").value,
        bgmMuted: el("opt-bgm-mute").checked,
        voiceSpeed: el("voice-speed").value,
        ttsProvider: el("tts-provider").value,
        ttsVoice: el("tts-voice").value,
        ttsModel: el("tts-model").value,
        mode: document.querySelector('input[name="mode"]:checked')?.value || "recap",
        quality: document.querySelector('input[name="quality"]:checked')?.value || "hq",
        captionStyle: document.querySelector('input[name="caption_style"]:checked')?.value || "outline",
        encoder: el("encoder-select").value,
        outputPath: el("output-path").value,
        optCaptions: el("opt-captions").checked,
        optKaraoke: el("opt-karaoke").checked,
        optResume: el("opt-resume").checked,
        optCleanWork: el("opt-clean-work").checked,
        pronunciations: Array.from(pronRows.querySelectorAll(".dict-row")).map((row) => {
          const [k, v] = row.querySelectorAll("input");
          return [k?.value || "", v?.value || ""];
        }),
      };
    }

    function restoreComposerSnapshot(snap) {
      if (!snap) return;
      isRestoringState = true;
      try {
        el("source-uri").value = snap.sourceUri || "";
        el("source-type").value = snap.sourceType || "";
        state.inspectedChapterCount = snap.inspectedChapterCount || 0;
        el("chapter-range-wrap").hidden = Boolean(snap.chapterRangeHidden);
        el("chapter-start").value = snap.chapterStart || "1";
        el("chapter-end").value = snap.chapterEnd || "1";
        el("chapters-per-job").value = snap.chaptersPerJob || "1";
        const qR = document.querySelector(`input[name="queue_mode"][value="${snap.queueMode || "single"}"]`);
        if (qR) qR.checked = true;
        const bR = document.querySelector(`input[name="bulk_mode"][value="${snap.bulkMode || "separate"}"]`);
        if (bR) bR.checked = true;
        state.bulkArchives = Array.isArray(snap.bulkArchives) ? snap.bulkArchives.map((a) => ({ ...a })) : [];
        el("archive-dz-title").textContent = snap.archiveDzTitle || "Drop .cbz / .zip archives";
        el("archive-dz-sub").textContent = snap.archiveDzSub || "Multi-select to bulk queue or combine into one video";

        const sR = document.querySelector(`input[name="script_mode"][value="${snap.scriptMode || "prompt"}"]`);
        if (sR) sR.checked = true;
        el("chapters-per-prompt").value = snap.chaptersPerPrompt || "3";
        el("paste-script-json").value = snap.pasteScriptJson || "";
        state.uploadedScriptPath = snap.uploadedScriptPath || null;
        state.scriptChapterIds = Array.isArray(snap.scriptChapterIds) ? [...snap.scriptChapterIds] : [];
        state.scriptEstimate = snap.scriptEstimate || null;
        state.readableScript = snap.readableScript || "";
        state.voChunks = Array.isArray(snap.voChunks) ? snap.voChunks.map((c) => ({ ...c })) : [];
        state.scriptHasHook = Boolean(snap.scriptHasHook);
        state.scriptHookPreview = snap.scriptHookPreview || "";
        el("script-file-label").textContent = snap.scriptFileLabel || "No file selected";
        el("script-file-label").dataset.tone = snap.scriptFileTone || "";

        const vR = document.querySelector(`input[name="voice_mode"][value="${snap.voiceMode || "byo"}"]`);
        if (vR) vR.checked = true;
        state.byoAudioParts = Array.isArray(snap.byoAudioParts) ? snap.byoAudioParts.map((p) => ({ ...p })) : [];
        state.uploadedAudioPath = snap.uploadedAudioPath || null;
        byoTitle.textContent = snap.byoTitle || "Drop 1 or more audio files";
        byoSub.textContent = snap.byoSub || "Auto-sorted & joined";
        byoClear.hidden = !state.uploadedAudioPath && state.byoAudioParts.length === 0;

        state.uploadedBgmPath = snap.uploadedBgmPath || null;
        el("bgm-label").textContent = snap.bgmLabel || "Auto mood-reactive bed";
        el("bgm-label").dataset.tone = snap.bgmTone || "";
        el("bgm-clear-btn").hidden = !state.uploadedBgmPath;
        el("bgm-volume-db").value = snap.bgmVolumeDb ?? "-21";
        el("opt-bgm-mute").checked = Boolean(snap.bgmMuted);
        el("voice-speed").value = snap.voiceSpeed ?? "1.00";
        syncVoiceSpeedUI();
        syncBgmLevelUI();

        if (snap.ttsProvider) el("tts-provider").value = snap.ttsProvider;
        if (snap.ttsModel) el("tts-model").value = snap.ttsModel;
        if (snap.ttsVoice != null) el("tts-voice").value = snap.ttsVoice;

        const mR = document.querySelector(`input[name="mode"][value="${snap.mode || "recap"}"]`);
        if (mR) mR.checked = true;
        const qualR = document.querySelector(`input[name="quality"][value="${snap.quality || "hq"}"]`);
        if (qualR) qualR.checked = true;
        const csR = document.querySelector(`input[name="caption_style"][value="${snap.captionStyle || "outline"}"]`);
        if (csR) csR.checked = true;
        el("encoder-select").value = snap.encoder || "auto";
        el("output-path").value = snap.outputPath || "";
        el("opt-captions").checked = snap.optCaptions !== false;
        el("opt-karaoke").checked = snap.optKaraoke !== false;
        el("opt-resume").checked = Boolean(snap.optResume);
        el("opt-clean-work").checked = Boolean(snap.optCleanWork);

        pronRows.innerHTML = "";
        const rows = Array.isArray(snap.pronunciations) && snap.pronunciations.length ? snap.pronunciations : [["", ""]];
        rows.forEach(([k, v]) => addPronRow(k, v));

        renderBulkArchivesList();
        renderByoPartsUI();
        syncScriptModePanels();
        syncReadableScriptBox();
        syncScriptProgressUI();
        syncQueueModeUI();
        syncVoiceModeUI();
        updatePresetSummary();
        syncRecentSourceChip();
        scheduleDraftSave();
      } finally {
        isRestoringState = false;
      }
    }

    function syncUndoButton() {
      const top = undoStack[undoStack.length - 1];
      undoBtn.hidden = !top;
      undoBtn.title = top ? `Undo: ${top.label} (Ctrl+Z)` : "Undo last change (Ctrl+Z)";
    }

    function pushUndoSnapshot(label) {
      if (isRestoringState) return;
      undoStack.push({ label, snapshot: captureComposerSnapshot() });
      if (undoStack.length > MAX_UNDO_STACK) undoStack.shift();
      redoStack.length = 0;
      syncUndoButton();
    }

    function undoLastChange() {
      const entry = undoStack.pop();
      if (!entry) return;
      redoStack.push({ label: entry.label, snapshot: captureComposerSnapshot() });
      restoreComposerSnapshot(entry.snapshot);
      syncUndoButton();
      showToast(`Undid: ${entry.label}`, "ok");
    }

    function redoLastChange() {
      const entry = redoStack.pop();
      if (!entry) return;
      undoStack.push({ label: entry.label, snapshot: captureComposerSnapshot() });
      restoreComposerSnapshot(entry.snapshot);
      syncUndoButton();
      showToast(`Redid: ${entry.label}`, "ok");
    }

    undoBtn.addEventListener("click", undoLastChange);

    function scheduleDraftSave() {
      if (isRestoringState) return;
      clearTimeout(draftSaveTimer);
      draftSaveTimer = setTimeout(() => {
        try {
          if (!composerHasContent()) {
            localStorage.removeItem(DRAFT_STORAGE_KEY);
            return;
          }
          localStorage.setItem(DRAFT_STORAGE_KEY, JSON.stringify(captureComposerSnapshot()));
        } catch {}
      }, 300);
    }

    function clearDraftStorage() {
      clearTimeout(draftSaveTimer);
      try { localStorage.removeItem(DRAFT_STORAGE_KEY); } catch {}
    }

    function restoreDraftIfPresent() {
      try {
        const raw = localStorage.getItem(DRAFT_STORAGE_KEY);
        if (!raw) return false;
        const parsed = JSON.parse(raw);
        if (!parsed || typeof parsed !== "object") return false;
        restoreComposerSnapshot(parsed);
        return true;
      } catch {
        return false;
      }
    }

    function setTopbarState(kind, label) {
      topbarDot.dataset.state = kind;
      topbarStatus.textContent = label;
    }

    // Step Navigation
    function setActiveStep(stepId) {
      const idx = STEPS.findIndex((s) => s.id === stepId);
      if (idx < 0) return;
      state.activeStep = stepId;

      for (const btn of document.querySelectorAll("[data-step-tab]")) {
        if (btn.dataset.stepTab === stepId) {
          btn.setAttribute("aria-current", "step");
        } else {
          btn.removeAttribute("aria-current");
        }
      }
      for (const panel of document.querySelectorAll("[data-step-panel]")) {
        panel.hidden = panel.dataset.stepPanel !== stepId;
      }

      const prevBtn = el("step-prev-btn");
      const nextBtn = el("step-next-btn");
      prevBtn.disabled = idx === 0;
      prevBtn.textContent = idx > 0 ? `← ${STEPS[idx - 1].label}` : "← Back";
      if (idx < STEPS.length - 1) {
        nextBtn.disabled = false;
        nextBtn.textContent = `Next: ${STEPS[idx + 1].label} →`;
      } else {
        nextBtn.disabled = true;
        nextBtn.textContent = "Ready to export";
      }
      el("step-counter").textContent = `Step ${idx + 1} of ${STEPS.length}`;
      updateStepNextHighlight();
    }

    function updateStepNextHighlight() {
      const nextBtn = el("step-next-btn");
      if (nextBtn.disabled) {
        nextBtn.dataset.ready = "false";
        return;
      }
      const hasChapters = state.bulkArchives.length >= 2 || Boolean(el("source-uri").value.trim());
      const scriptMode = document.querySelector('input[name="script_mode"]:checked')?.value || "prompt";
      const hasScript = scriptMode === "gemini" || Boolean(state.uploadedScriptPath);
      const readyByStep = {
        chapters: hasChapters,
        script: hasScript,
        voice: true,
      };
      nextBtn.dataset.ready = readyByStep[state.activeStep] ? "true" : "false";
    }

    for (const btn of document.querySelectorAll("[data-step-tab]")) {
      btn.addEventListener("click", () => setActiveStep(btn.dataset.stepTab));
    }
    el("step-prev-btn").addEventListener("click", () => {
      const idx = STEPS.findIndex((s) => s.id === state.activeStep);
      if (idx > 0) setActiveStep(STEPS[idx - 1].id);
    });
    el("step-next-btn").addEventListener("click", () => {
      const idx = STEPS.findIndex((s) => s.id === state.activeStep);
      if (idx < STEPS.length - 1) setActiveStep(STEPS[idx + 1].id);
    });
    el("ready-chapters").addEventListener("click", () => setActiveStep("chapters"));
    el("ready-script").addEventListener("click", () => setActiveStep("script"));
    el("ready-voice").addEventListener("click", () => setActiveStep("voice"));

    // Keyboard shortcuts: 1-4 steps, Ctrl+Z / Ctrl+Shift+Z / Ctrl+Y undo/redo, Ctrl+Enter submit, ? shortcuts modal
    document.addEventListener("keydown", (e) => {
      if (anyDialogOpen()) return;
      const tag = document.activeElement?.tagName;
      const inField = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
      const mod = e.ctrlKey || e.metaKey;
      if (mod && e.key === "Enter") {
        e.preventDefault();
        el("render-form").requestSubmit();
        return;
      }
      if (mod && !e.altKey && !inField) {
        const lower = e.key.toLowerCase();
        if (lower === "z" && !e.shiftKey) {
          if (undoStack.length) {
            e.preventDefault();
            undoLastChange();
          }
          return;
        }
        if ((lower === "z" && e.shiftKey) || lower === "y") {
          if (redoStack.length) {
            e.preventDefault();
            redoLastChange();
          }
          return;
        }
      }
      if (inField || mod || e.altKey) return;
      if (e.key === "?") {
        e.preventDefault();
        shortcutsDialog.showModal();
      } else if (e.key === "1") setActiveStep("chapters");
      else if (e.key === "2") setActiveStep("script");
      else if (e.key === "3") setActiveStep("voice");
      else if (e.key === "4") setActiveStep("export");
    });

    // Live 9:16 Stage Preview
    function setStageMode(mode) {
      state.stageMode = mode === "video" ? "video" : "design";
      const showVideo = state.stageMode === "video";
      stageModeDesignBtn.setAttribute("aria-pressed", showVideo ? "false" : "true");
      stageModeVideoBtn.setAttribute("aria-pressed", showVideo ? "true" : "false");
      stageDesignView.hidden = showVideo;
      if (showVideo) {
        if (state.previewJobId) {
          previewVideo.hidden = false;
          monitorEmpty.hidden = true;
        } else {
          previewVideo.hidden = true;
          monitorEmpty.hidden = false;
        }
      } else {
        previewVideo.hidden = true;
        monitorEmpty.hidden = true;
      }
    }

    stageModeDesignBtn.addEventListener("click", () => setStageMode("design"));
    stageModeVideoBtn.addEventListener("click", () => setStageMode("video"));
    el("stage-safezone-toggle").addEventListener("change", (e) => {
      stageSafeZones.hidden = !e.target.checked;
    });

    function updateLiveStagePreview() {
      const modeVal = document.querySelector('input[name="mode"]:checked')?.value || "recap";
      const isFast = document.querySelector('input[name="quality"]:checked')?.value === "fast";
      const capStyle = document.querySelector('input[name="caption_style"]:checked')?.value || "outline";
      const captionsOn = el("opt-captions").checked;
      const karaokeOn = el("opt-karaoke").checked;

      stageModeBadge.textContent = `${modeVal === "cinematic" ? "Cinematic 2.5D" : "Recap"} · ${isFast ? "720×1280" : "1080×1920"}`;
      stageCaptionZone.hidden = !captionsOn;
      stageCaptionBox.dataset.style = capStyle;
      stageCaptionBox.dataset.karaoke = karaokeOn ? "true" : "false";

      let sample = "One strike shattered the hall.";
      if (state.readableScript && state.readableScript.trim()) {
        const words = state.readableScript.trim().replace(/\s+/g, " ").split(" ").slice(0, 6);
        if (words.length >= 2) sample = words.join(" ");
      }
      const tokens = sample.split(" ");
      stageCaptionBox.innerHTML = "";
      tokens.forEach((tok, idx) => {
        const span = document.createElement("span");
        span.className = idx === 1 ? "cap-word cap-word-active" : "cap-word";
        span.textContent = tok;
        stageCaptionBox.appendChild(span);
      });
    }

    // Copy buttons (never disabled, sibling role="status")
    const copyTimers = new WeakMap();
    function legacyCopyText(text) {
      const prev = document.activeElement;
      const field = Object.assign(document.createElement("textarea"), { value: text });
      field.setAttribute("readonly", "");
      field.style.cssText = "position:fixed;inset-block-start:0;opacity:0";
      document.body.append(field);
      field.select();
      try {
        return document.execCommand("copy");
      } finally {
        field.remove();
        prev?.focus?.({ preventScroll: true });
      }
    }

    function reportCopy(button, ok) {
      const tip = button.nextElementSibling;
      clearTimeout(copyTimers.get(button));
      button.removeAttribute("data-copied");
      button.removeAttribute("data-failed");
      void button.offsetWidth;
      button.setAttribute(ok ? "data-copied" : "data-failed", "");
      if (tip) tip.textContent = ok ? "Copied" : "Copy failed";
      copyTimers.set(button, setTimeout(() => {
        button.removeAttribute("data-copied");
        button.removeAttribute("data-failed");
        if (tip) tip.textContent = "";
      }, 2000));
    }

    for (const btn of document.querySelectorAll(".copy-button")) {
      btn.addEventListener("click", async () => {
        const target = document.getElementById(btn.dataset.copyTarget);
        if (!target) return;
        const text = target.matches("input, textarea") ? target.value : (target.innerText || "").trim();
        if (!text) return;
        try {
          if (navigator.clipboard?.writeText) {
            await navigator.clipboard.writeText(text);
          } else if (!legacyCopyText(text)) {
            throw new Error("Copy failed");
          }
          reportCopy(btn, true);
        } catch {
          try {
            reportCopy(btn, legacyCopyText(text));
          } catch {
            reportCopy(btn, false);
          }
        }
      });
    }

    // Topbar actions: Outputs, Clear Cache, Quit
    openOutputsBtn.addEventListener("click", async () => {
      try {
        const res = await fetch("/api/open-outputs", { method: "POST" });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Could not open outputs folder.");
        }
      } catch (err) {
        showToast(err.message || "Could not open outputs folder.", "error");
      }
    });

    async function refreshCacheStats() {
      try {
        const res = await fetch("/api/cache/stats");
        if (!res.ok) return;
        const data = await res.json();
        lastCacheBytes = Number(data.reclaimable_bytes) || 0;
        if (lastCacheBytes > 0) {
          clearCacheLabel.textContent = `Clear Cache (${formatBytes(lastCacheBytes)})`;
          clearCacheBtn.disabled = false;
        } else {
          clearCacheLabel.textContent = "Cache Clean";
          clearCacheBtn.disabled = true;
        }
      } catch {
        // Non-fatal
      }
    }

    clearCacheBtn.addEventListener("click", async () => {
      setButtonLoading(clearCacheBtn, true, "Clearing…", clearCacheLabel);
      try {
        const res = await fetch("/api/cache/clear", { method: "POST" });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || "Could not clear cache.");
        clearChapterComposer({ focusSource: false });
        clearDraftStorage();
        undoStack.length = 0;
        redoStack.length = 0;
        syncUndoButton();
        await refreshCacheStats();
        await refreshQueue();
        const kept = data.preserved_outputs || 0;
        const keptNote = kept > 0 ? ` (${kept} finished file${kept === 1 ? "" : "s"} kept)` : "";
        showToast(`Cleared ${formatBytes(data.freed_bytes || 0)} of temporary cache${keptNote}.`, "ok");
        scheduleStorageEstimate(true);
      } catch (err) {
        showToast(err.message || "Could not clear cache.", "error");
        await refreshCacheStats();
      } finally {
        setButtonLoading(clearCacheBtn, false, null, clearCacheLabel);
        refreshCacheStats();
      }
    });

    quitStudioBtn.addEventListener("click", async () => {
      if (quitStudioBtn.dataset.confirming !== "true") {
        quitStudioBtn.dataset.confirming = "true";
        quitStudioBtn.classList.remove("topbar-tool", "ghost");
        quitStudioBtn.classList.add("danger");
        quitStudioLabel.textContent = "Confirm Quit?";
        clearTimeout(quitConfirmTimer);
        quitConfirmTimer = setTimeout(() => {
          delete quitStudioBtn.dataset.confirming;
          quitStudioBtn.classList.remove("danger");
          quitStudioBtn.classList.add("topbar-tool");
          quitStudioLabel.textContent = "Quit";
        }, 4000);
        return;
      }
      clearTimeout(quitConfirmTimer);
      delete quitStudioBtn.dataset.confirming;
      quitStudioBtn.disabled = true;
      try {
        const res = await fetch("/api/shutdown", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ force: false }),
        });
        const data = await res.json().catch(() => ({}));
        if (res.status === 409) {
          quitStudioBtn.disabled = false;
          quitStudioBtn.classList.remove("danger");
          quitStudioBtn.classList.add("topbar-tool");
          quitStudioLabel.textContent = "Quit";
          showToast(data.detail || "Cancel active render jobs before quitting.", "error");
          return;
        }
        setTopbarState("idle", "Stopped");
        showToast("Studio stopped — you can close this window.", "ok");
      } catch {
        setTopbarState("idle", "Stopped");
      }
    });

    // Native Folder Picker
    async function pickFolderNative(title, initialDir) {
      const res = await fetch("/api/pick-folder", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title, initial_dir: initialDir || null }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || "Could not open folder picker.");
      return data.path || null;
    }

    el("pick-source-folder-btn").addEventListener("click", async () => {
      const btn = el("pick-source-folder-btn");
      setButtonLoading(btn, true, "Opening…");
      try {
        const chosen = await pickFolderNative("Select Manhwa Folder", el("source-uri").value.trim());
        if (!chosen) return;
        state.bulkArchives = [];
        renderBulkArchivesList();
        el("source-uri").value = chosen;
        el("source-type").value = "";
        syncRecentSourceChip();
        await inspectCurrentSource();
      } catch (err) {
        showToast(err.message || "Could not open folder picker.", "error");
      } finally {
        setButtonLoading(btn, false);
      }
    });

    el("pick-output-folder-btn").addEventListener("click", async () => {
      const btn = el("pick-output-folder-btn");
      setButtonLoading(btn, true, "Opening…");
      try {
        const chosen = await pickFolderNative("Select Export Folder", el("output-path").value.trim());
        if (chosen) {
          el("output-path").value = chosen;
          scheduleDraftSave();
          scheduleStorageEstimate(true);
        }
      } catch (err) {
        showToast(err.message || "Could not open folder picker.", "error");
      } finally {
        setButtonLoading(btn, false);
      }
    });

    // Readiness & Presets Summary
    function getSelectedChapterRange() {
      if (state.bulkArchives.length >= 2) {
        return { chapter_start: null, chapter_end: null, count: state.bulkArchives.length };
      }
      const wrap = el("chapter-range-wrap");
      if (wrap.hidden) {
        return { chapter_start: null, chapter_end: null, count: Math.max(1, state.inspectedChapterCount || 1) };
      }
      const start = Math.max(1, parseInt(el("chapter-start").value, 10) || 1);
      const end = Math.max(start, parseInt(el("chapter-end").value, 10) || start);
      return { chapter_start: start, chapter_end: end, count: end - start + 1 };
    }

    function getPlannedQueueCount() {
      if (state.bulkArchives.length >= 2) {
        const bMode = document.querySelector('input[name="bulk_mode"]:checked')?.value || "separate";
        return bMode === "combined" ? 1 : state.bulkArchives.length;
      }
      const qMode = document.querySelector('input[name="queue_mode"]:checked')?.value || "single";
      if (!el("chapter-range-wrap").hidden && qMode === "bulk") {
        const range = getSelectedChapterRange();
        const perJob = Math.max(1, parseInt(el("chapters-per-job").value, 10) || 1);
        return Math.ceil(range.count / perJob);
      }
      return 1;
    }

    function updateReadinessUI() {
      const hasChapters = state.bulkArchives.length >= 2 || Boolean(el("source-uri").value.trim());
      const chChip = el("ready-chapters");
      const chPill = el("step-chapters-pill");
      if (state.bulkArchives.length >= 2) {
        chChip.textContent = `${state.bulkArchives.length} ch staged`;
        chPill.textContent = `${state.bulkArchives.length} ch`;
      } else if (el("source-uri").value.trim()) {
        const cnt = state.inspectedChapterCount;
        chChip.textContent = cnt > 0 ? `${cnt} ch found` : `Chapters ready`;
        chPill.textContent = cnt > 0 ? `${cnt} ch` : "Ready";
      } else {
        chChip.textContent = "Chapters";
        chPill.textContent = "Needed";
      }
      chChip.dataset.tone = hasChapters ? "ok" : "warn";
      chPill.dataset.tone = hasChapters ? "ok" : "warn";
      el("chapters-onboarding-hint").hidden = hasChapters;

      const scriptMode = document.querySelector('input[name="script_mode"]:checked')?.value || "prompt";
      const hasScript = scriptMode === "gemini" || Boolean(state.uploadedScriptPath);
      const scChip = el("ready-script");
      const scPill = el("step-script-pill");
      if (scriptMode === "gemini") {
        scChip.textContent = "Script: API";
        scPill.textContent = "API";
      } else if (state.uploadedScriptPath) {
        const cnt = state.scriptChapterIds.length || 1;
        scChip.textContent = `Script: ${cnt} ch`;
        scPill.textContent = `${cnt} ch`;
      } else {
        scChip.textContent = "Script";
        scPill.textContent = "Needed";
      }
      scChip.dataset.tone = hasScript ? "ok" : "warn";
      scPill.dataset.tone = hasScript ? "ok" : "warn";

      const vMode = document.querySelector('input[name="voice_mode"]:checked')?.value || "byo";
      const voChip = el("ready-voice");
      const voPill = el("step-voice-pill");
      let voiceExplicit = false;
      if (vMode === "byo") {
        if (state.byoAudioParts.length >= 2 && state.uploadedAudioPath) {
          voChip.textContent = `Voice: ${state.byoAudioParts.length} parts`;
          voChip.dataset.tone = "ok";
          voPill.textContent = `${state.byoAudioParts.length} parts`;
          voPill.dataset.tone = "ok";
          voiceExplicit = true;
        } else if (state.uploadedAudioPath) {
          voChip.textContent = "Voice: Audio";
          voChip.dataset.tone = "ok";
          voPill.textContent = "Audio";
          voPill.dataset.tone = "ok";
          voiceExplicit = true;
        } else {
          voChip.textContent = "Voice: Auto";
          voChip.dataset.tone = "";
          voPill.textContent = "Auto";
          voPill.dataset.tone = "";
        }
      } else {
        const prov = el("tts-provider").value || "edge";
        voChip.textContent = `Voice: ${prov.toUpperCase()}`;
        voChip.dataset.tone = "ok";
        voPill.textContent = prov.toUpperCase();
        voPill.dataset.tone = "ok";
        voiceExplicit = true;
      }

      // Sync numbered stepper badges & checkmarks
      const stepStates = {
        chapters: hasChapters ? "ready" : "pending",
        script: hasScript ? "ready" : "pending",
        voice: voiceExplicit ? "ready" : "optional",
        export: hasChapters && hasScript ? "ready" : "optional",
      };
      for (const tab of document.querySelectorAll("[data-step-tab]")) {
        const id = tab.dataset.stepTab;
        const st = stepStates[id] || "optional";
        tab.dataset.stepState = st;
        const numEl = tab.querySelector("[data-step-num]");
        if (numEl) {
          numEl.textContent = st === "ready" ? "✓" : numEl.dataset.stepNum;
        }
      }

      const bMode = document.querySelector('input[name="bulk_mode"]:checked')?.value || "separate";
      el("voice-separate-warning").hidden = !(state.bulkArchives.length >= 2 && bMode === "separate");

      renderBtn.dataset.incomplete = (hasChapters && hasScript) ? "false" : "true";
      if (!hasChapters && !hasScript) {
        renderBtn.title = "Add chapters and a script first";
      } else if (!hasChapters) {
        renderBtn.title = "Add chapters first (Step 1)";
      } else if (!hasScript) {
        renderBtn.title = "Add or validate a script first (Step 2)";
      } else {
        renderBtn.title = "Add to render queue (Ctrl+Enter)";
      }
      updateStepNextHighlight();
      scheduleDraftSave();
    }

    function updatePresetSummary() {
      const mode = document.querySelector('input[name="mode"]:checked')?.value === "cinematic" ? "2.5D" : "Recap";
      const res = document.querySelector('input[name="quality"]:checked')?.value === "fast" ? "720p" : "1080p";
      const capStyle = document.querySelector('input[name="caption_style"]:checked')?.value === "pill" ? "Pill" : "Outline";
      el("preset-summary").textContent = `${mode} · ${res} · ${capStyle}`;
      const exportPill = el("step-export-pill");
      if (state.storageEstimate?.status === "insufficient") {
        exportPill.textContent = "Low space";
        exportPill.dataset.tone = "error";
      } else {
        exportPill.textContent = res;
        exportPill.dataset.tone = "";
      }

      const planned = getPlannedQueueCount();
      el("bulk-job-count-hint").textContent = planned > 1 ? `→ ${planned} queued jobs` : "→ 1 job";
      if (!state.isSubmitting) {
        if (state.bulkArchives.length >= 2) {
          const bMode = document.querySelector('input[name="bulk_mode"]:checked')?.value || "separate";
          renderBtnLabel.textContent = bMode === "combined"
            ? `Queue Combined (${state.bulkArchives.length} ch)`
            : `Queue ${state.bulkArchives.length} Chapters`;
        } else if (planned > 1) {
          renderBtnLabel.textContent = `Queue ${planned} Jobs`;
        } else {
          renderBtnLabel.textContent = "Add to Queue";
        }
      }
      updateLiveStagePreview();
      updateReadinessUI();
      scheduleStorageEstimate();
    }

    function syncExportPillStorage() {
      const res = document.querySelector('input[name="quality"]:checked')?.value === "fast" ? "720p" : "1080p";
      const exportPill = el("step-export-pill");
      if (state.storageEstimate?.status === "insufficient") {
        exportPill.textContent = "Low space";
        exportPill.dataset.tone = "error";
      } else {
        exportPill.textContent = res;
        exportPill.dataset.tone = "";
      }
    }

    function renderStorageCard(data, { idle = false, errorText = "" } = {}) {
      const card = el("storage-estimate-card");
      const main = el("storage-estimate-main");
      const pill = el("storage-status-pill");
      const bar = el("storage-usage-bar");
      const sub = el("storage-estimate-sub");
      const actions = el("storage-actions");
      const clearBtn = el("storage-clear-cache-btn");

      if (idle) {
        card.dataset.tone = "neutral";
        main.textContent = "Select chapters to estimate disk space";
        pill.textContent = "Pending";
        pill.dataset.tone = "";
        bar.hidden = true;
        sub.textContent = "Checks target drive before rendering or mastering.";
        actions.hidden = true;
        clearBtn.hidden = true;
        syncExportPillStorage();
        return;
      }

      if (errorText || !data || !Array.isArray(data.drives) || data.drives.length === 0) {
        card.dataset.tone = "warn";
        main.textContent = "Could not estimate disk space";
        pill.textContent = "Check";
        pill.dataset.tone = "warn";
        bar.hidden = true;
        sub.textContent = errorText || "Target drive capacity could not be read.";
        actions.hidden = false;
        clearBtn.hidden = lastCacheBytes <= 0;
        if (lastCacheBytes > 0) {
          clearBtn.textContent = `Clear Cache (${formatBytes(lastCacheBytes)})`;
        }
        syncExportPillStorage();
        return;
      }

      const failing = data.drives.filter((d) => !d.sufficient);
      const primary = failing.length > 0
        ? failing.reduce((a, b) => (b.shortfall_bytes > a.shortfall_bytes ? b : a))
        : data.drives.reduce((a, b) => (b.required_bytes > a.required_bytes ? b : a));

      const tone = data.status === "insufficient" ? "error" : (data.status === "tight" ? "warn" : "ok");
      card.dataset.tone = tone;
      pill.dataset.tone = tone;
      pill.textContent = tone === "error" ? "Low space" : (tone === "warn" ? "Tight" : "Ready");

      if (tone === "error") {
        main.textContent = `Needs ${formatBytes(primary.required_bytes)} · ${formatBytes(primary.available_bytes)} free on ${primary.mount} (short ${formatBytes(primary.shortfall_bytes)})`;
      } else {
        main.textContent = `Est. ${formatBytes(primary.required_bytes)} needed · ${formatBytes(primary.available_bytes)} free on ${primary.mount}`;
      }

      const pct = primary.available_bytes > 0
        ? Math.min(100, Math.max(1, Math.round((primary.required_bytes / primary.available_bytes) * 100)))
        : 100;
      bar.hidden = false;
      bar.value = pct;
      bar.dataset.tone = tone;

      const parts = [];
      if (data.completed_chapters > 0 && data.remaining_chapters === 0) {
        parts.push(`${data.completed_chapters}/${data.total_chapters} cached · mastering only`);
      } else if (data.completed_chapters > 0) {
        parts.push(`${data.completed_chapters}/${data.total_chapters} cached · ${data.remaining_chapters} left`);
      }
      if (primary.work_bytes > 0) parts.push(`Work ${formatBytes(primary.work_bytes)}`);
      if (primary.output_bytes > 0) parts.push(`MP4 ${formatBytes(primary.output_bytes)}`);
      if (primary.safety_bytes > 0) parts.push(`Buffer ${formatBytes(primary.safety_bytes)}`);
      const precLabel = data.precision === "exact"
        ? "exact"
        : (data.precision === "extrapolated" ? "from script/cache" : "rough est.");
      parts.push(precLabel);
      sub.textContent = parts.join(" · ");

      const showRecovery = tone === "error" || tone === "warn";
      actions.hidden = !showRecovery;
      const reclaimable = Number(data.reclaimable_cache_bytes ?? lastCacheBytes) || 0;
      if (showRecovery && reclaimable > 0) {
        clearBtn.hidden = false;
        clearBtn.textContent = `Clear Cache (${formatBytes(reclaimable)})`;
      } else {
        clearBtn.hidden = true;
      }
      syncExportPillStorage();
    }

    function buildStorageEstimatePayload() {
      const hasBulk = state.bulkArchives.length >= 2;
      const source = el("source-uri").value.trim();
      if (!hasBulk && !source) return null;

      const scriptMode = document.querySelector('input[name="script_mode"]:checked')?.value || "prompt";
      const voiceMode = document.querySelector('input[name="voice_mode"]:checked')?.value || "byo";
      const activeAudioPath = voiceMode === "byo" ? state.uploadedAudioPath : null;
      const scriptPath = (scriptMode === "upload" || scriptMode === "prompt") ? state.uploadedScriptPath : null;
      const shared = buildSharedOptions();
      const outVal = el("output-path").value.trim() || null;

      if (hasBulk) {
        const bMode = document.querySelector('input[name="bulk_mode"]:checked')?.value || "separate";
        if (bMode === "combined") {
          const firstStem = state.bulkArchives[0].filename.replace(/\.(cbz|zip)$/i, "");
          return {
            render: {
              ...shared,
              sources: state.bulkArchives.map((a) => a.path),
              source_id: "archive",
              output: outVal,
              label: `${cleanChapterLabel(firstStem)} + ${state.bulkArchives.length - 1} more`,
              script_path: scriptPath,
              audio_path: activeAudioPath,
            },
          };
        }
        return {
          bulk: {
            items: state.bulkArchives.map((arch) => ({
              ...shared,
              source: arch.path,
              source_id: "archive",
              label: cleanChapterLabel(arch.filename),
              script_path: scriptPath,
              audio_path: arch.audio_path || null,
            })),
            output_dir: outVal,
          },
        };
      }

      const range = getSelectedChapterRange();
      const qMode = document.querySelector('input[name="queue_mode"]:checked')?.value || "single";
      const isBulkRange = !el("chapter-range-wrap").hidden && qMode === "bulk" && range.count > 1;
      const basePayload = {
        ...shared,
        source,
        source_id: el("source-type").value || null,
        output: outVal,
        chapter_start: range.chapter_start,
        chapter_end: range.chapter_end,
        script_path: scriptPath,
        audio_path: activeAudioPath,
      };
      if (isBulkRange) {
        const perJob = Math.max(1, parseInt(el("chapters-per-job").value, 10) || 1);
        return { bulk: { base: basePayload, chapters_per_job: perJob } };
      }
      return { render: basePayload };
    }

    function scheduleStorageEstimate(immediate = false) {
      clearTimeout(state.storageTimer);
      const run = async () => {
        const payload = buildStorageEstimatePayload();
        if (!payload) {
          if (state.storageAbortController) {
            state.storageAbortController.abort();
            state.storageAbortController = null;
          }
          state.storageEstimate = null;
          renderStorageCard(null, { idle: true });
          return;
        }
        if (state.storageAbortController) {
          state.storageAbortController.abort();
        }
        const ctrl = new AbortController();
        state.storageAbortController = ctrl;
        try {
          const res = await fetch("/api/estimate-storage", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
            signal: ctrl.signal,
          });
          if (!res.ok) return;
          const data = await res.json();
          if (ctrl.signal.aborted) return;
          state.storageEstimate = data;
          renderStorageCard(data);
        } catch (err) {
          if (err?.name === "AbortError") return;
          renderStorageCard(null, { errorText: "Could not reach Studio server." });
        }
      };
      if (immediate) {
        run();
      } else {
        state.storageTimer = setTimeout(run, 250);
      }
    }

    el("storage-pick-folder-btn").addEventListener("click", () => {
      el("pick-output-folder-btn").click();
    });
    el("storage-clear-cache-btn").addEventListener("click", () => {
      clearCacheBtn.click();
    });
    el("output-path").addEventListener("input", () => scheduleStorageEstimate());
    el("opt-resume").addEventListener("change", () => scheduleStorageEstimate(true));
    el("opt-clean-work").addEventListener("change", () => scheduleStorageEstimate(true));

    function syncQueueModeUI() {
      const qMode = document.querySelector('input[name="queue_mode"]:checked')?.value || "single";
      el("chapters-per-job-wrap").hidden = qMode !== "bulk";
      updatePresetSummary();
    }

    function syncVoiceModeUI() {
      const vMode = document.querySelector('input[name="voice_mode"]:checked')?.value || "byo";
      el("voice-byo-wrap").hidden = vMode !== "byo";
      el("voice-tts-wrap").hidden = vMode !== "tts";
      syncByoState();
    }

    function syncByoState() {
      const vMode = document.querySelector('input[name="voice_mode"]:checked')?.value || "byo";
      const hasByo = vMode === "byo" && Boolean(state.uploadedAudioPath);
      el("tts-bypass-pill").hidden = !hasByo;
      updateElevenLabsEstimate();
      updateReadinessUI();
    }

    function syncRecentSourceChip() {
      const hasInput = Boolean(el("source-uri").value.trim()) || state.bulkArchives.length > 0;
      if (state.lastSource && !hasInput) {
        el("reuse-source-label").textContent = `Reuse last: ${shortName(state.lastSource)}`;
        el("recent-source-wrap").hidden = false;
      } else {
        el("recent-source-wrap").hidden = true;
      }
      updateReadinessUI();
    }

    function setSourceFeedback(text, tone = "") {
      const wrap = el("source-feedback-wrap");
      const note = el("archive-status");
      if (!text) {
        wrap.hidden = true;
        note.textContent = "";
        note.dataset.tone = "";
        return;
      }
      wrap.hidden = false;
      note.dataset.tone = tone;
      note.textContent = text;
    }

    // Upload helper
    async function uploadFile(file, kind) {
      const formData = new FormData();
      formData.append("kind", kind);
      formData.append("file", file, file.name);
      const res = await fetch(`/api/upload?kind=${encodeURIComponent(kind)}`, {
        method: "POST",
        body: formData,
      });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(body.detail || `Upload failed (${res.status})`);
      refreshCacheStats();
      return body;
    }

    // Multi-archive list
    function renderBulkArchivesList() {
      const wrap = el("bulk-files-wrap");
      const list = el("bulk-files-list");
      const count = el("bulk-files-count");

      if (state.bulkArchives.length < 2) {
        wrap.hidden = true;
        list.innerHTML = "";
        updatePresetSummary();
        syncRecentSourceChip();
        return;
      }

      wrap.hidden = false;
      const bMode = document.querySelector('input[name="bulk_mode"]:checked')?.value || "separate";
      count.textContent = bMode === "combined"
        ? `${state.bulkArchives.length} archives (1 combined video)`
        : `${state.bulkArchives.length} archives (separate videos)`;
      list.innerHTML = "";
      state.bulkArchives.forEach((item, idx) => {
        const row = document.createElement("div");
        row.className = "bulk-item";

        const name = document.createElement("span");
        name.className = "bulk-item-name";
        name.textContent = `${idx + 1}. ${item.filename}`;
        name.title = item.path;

        const right = document.createElement("div");
        right.style.cssText = "display:flex;align-items:center;gap:6px;flex-shrink:0;";

        if (bMode === "separate") {
          if (item.audio_path) {
            const aPill = document.createElement("span");
            aPill.className = "bulk-item-audio";
            aPill.textContent = item.audio_name || shortName(item.audio_path);
            const clearA = document.createElement("button");
            clearA.type = "button";
            clearA.className = "compact ghost icon-btn";
            clearA.setAttribute("aria-label", `Remove audio for ${item.filename}`);
            clearA.textContent = "×";
            clearA.addEventListener("click", () => {
              pushUndoSnapshot(`Remove audio from ${item.filename}`);
              delete item.audio_path;
              delete item.audio_name;
              renderBulkArchivesList();
              showToast(`Removed audio from ${item.filename}.`, "ok", {
                actionLabel: "Undo",
                onAction: undoLastChange,
              });
            });
            right.append(aPill, clearA);
          } else {
            const fileInp = document.createElement("input");
            fileInp.type = "file";
            fileInp.className = "sr-only-input";
            fileInp.accept = ".mp3,.wav,.ogg,.flac,.m4a";
            fileInp.addEventListener("change", async (ev) => {
              const f = ev.target.files?.[0];
              if (!f) return;
              try {
                const out = await uploadFile(f, "audio");
                item.audio_path = out.path;
                item.audio_name = out.filename;
                renderBulkArchivesList();
              } catch (err) {
                showToast(err.message || "Audio upload failed.", "error");
              }
              ev.target.value = "";
            });
            const addABtn = document.createElement("button");
            addABtn.type = "button";
            addABtn.className = "compact ghost";
            addABtn.textContent = "+ Audio";
            addABtn.addEventListener("click", () => fileInp.click());
            right.append(addABtn, fileInp);
          }
        }

        const rm = document.createElement("button");
        rm.type = "button";
        rm.className = "compact ghost icon-btn";
        rm.setAttribute("aria-label", `Remove ${item.filename}`);
        rm.textContent = "×";
        rm.addEventListener("click", () => {
          const removedName = item.filename;
          pushUndoSnapshot(`Remove ${removedName}`);
          state.bulkArchives.splice(idx, 1);
          if (state.bulkArchives.length === 1) {
            const single = state.bulkArchives[0];
            state.bulkArchives = [];
            el("source-uri").value = single.path;
            el("source-type").value = "archive";
            el("archive-dz-title").textContent = single.filename;
            el("archive-dz-sub").textContent = "Ready: inspect or advance to Script";
            inspectCurrentSource();
          } else if (state.bulkArchives.length === 0) {
            el("archive-dz-title").textContent = "Drop .cbz / .zip archives";
            el("archive-dz-sub").textContent = "Multi-select to bulk queue or combine into one video";
          }
          renderBulkArchivesList();
          showToast(`Removed ${removedName}.`, "ok", {
            actionLabel: "Undo",
            onAction: undoLastChange,
          });
        });

        right.append(rm);
        row.append(name, right);
        list.appendChild(row);
      });
      updatePresetSummary();
      syncRecentSourceChip();
    }

    async function handleArchiveFiles(fileList) {
      const files = Array.from(fileList || []).filter((f) => /\.(cbz|zip)$/i.test(f.name));
      if (files.length === 0) {
        setSourceFeedback("Choose one or more .cbz or .zip files.", "error");
        return;
      }
      files.sort((a, b) => naturalCollator.compare(a.name, b.name));
      el("archive-dz-title").textContent = `Uploading 1 / ${files.length}…`;
      el("archive-dz-sub").textContent = files[0].name;
      archiveUploadProgress.max = files.length;
      archiveUploadProgress.value = 0;
      archiveUploadProgress.hidden = false;

      const uploaded = [];
      try {
        for (let i = 0; i < files.length; i += 1) {
          const file = files[i];
          el("archive-dz-title").textContent = `Uploading ${i + 1} / ${files.length}…`;
          el("archive-dz-sub").textContent = file.name;
          const out = await uploadFile(file, "archive");
          uploaded.push({ filename: out.filename, path: out.path, size: out.size });
          archiveUploadProgress.value = i + 1;
        }
      } catch (err) {
        el("archive-dz-title").textContent = "Upload failed";
        el("archive-dz-sub").textContent = err.message;
        setSourceFeedback(err.message, "error");
        return;
      } finally {
        archiveUploadProgress.hidden = true;
      }

      if (uploaded.length === 1) {
        state.bulkArchives = [];
        renderBulkArchivesList();
        el("source-uri").value = uploaded[0].path;
        el("source-type").value = "archive";
        el("archive-dz-title").textContent = uploaded[0].filename;
        el("archive-dz-sub").textContent = `${formatBytes(uploaded[0].size)} · ready`;
        setSourceFeedback(`Loaded: ${uploaded[0].filename}`, "ok");
        await inspectCurrentSource();
      } else {
        state.bulkArchives = uploaded;
        el("source-uri").value = "";
        el("source-type").value = "archive";
        el("chapter-range-wrap").hidden = true;
        el("archive-dz-title").textContent = `${uploaded.length} archives staged`;
        el("archive-dz-sub").textContent = "Sorted naturally in order";
        setSourceFeedback(`Staged ${uploaded.length} archives.`, "ok");
        el("prep-prompt-status").dataset.tone = "ok";
        el("prep-prompt-status").textContent = `Ready to slice ${uploaded.length} staged archives.`;
        renderBulkArchivesList();
        updateElevenLabsEstimate();
      }
      syncRecentSourceChip();
    }

    const archiveDropzone = el("archive-dropzone");
    const archiveInput = el("source-archive-input");
    el("source-archive-btn").addEventListener("click", () => archiveInput.click());
    archiveDropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      archiveDropzone.dataset.dragover = "true";
    });
    archiveDropzone.addEventListener("dragleave", () => delete archiveDropzone.dataset.dragover);
    archiveDropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      delete archiveDropzone.dataset.dragover;
      if (e.dataTransfer?.files?.length) handleArchiveFiles(e.dataTransfer.files);
    });
    archiveInput.addEventListener("change", (e) => {
      if (e.target.files?.length) handleArchiveFiles(e.target.files);
      e.target.value = "";
    });
    el("bulk-clear-btn").addEventListener("click", () => {
      if (state.bulkArchives.length === 0) return;
      pushUndoSnapshot("Clear staged archives");
      state.bulkArchives = [];
      renderBulkArchivesList();
      el("archive-dz-title").textContent = "Drop .cbz / .zip archives";
      el("archive-dz-sub").textContent = "Multi-select to bulk queue or combine into one video";
      setSourceFeedback("");
      showToast("Cleared staged archives.", "ok", {
        actionLabel: "Undo",
        onAction: undoLastChange,
      });
    });

    async function inspectCurrentSource() {
      const src = el("source-uri").value.trim();
      if (!src) return;
      const btn = el("inspect-source-btn");
      setButtonLoading(btn, true, "Checking…");
      setSourceFeedback("Inspecting source…");
      try {
        const res = await fetch("/api/inspect", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ source: src, source_id: el("source-type").value || null }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || `Inspect failed (${res.status})`);
        state.inspectedChapterCount = data.chapter_count || 0;
        if (data.source_id && !el("source-type").value) el("source-type").value = data.source_id;
        setSourceFeedback(`Found ${data.chapter_count} ${data.chapter_count === 1 ? "chapter" : "chapters"} via ${data.label}`, "ok");
        const rangeWrap = el("chapter-range-wrap");
        if (data.chapter_count > 1) {
          rangeWrap.hidden = false;
          el("chapter-start").max = String(data.chapter_count);
          el("chapter-end").max = String(data.chapter_count);
          el("chapter-start").value = "1";
          el("chapter-end").value = String(data.chapter_count);
          el("range-all-btn").textContent = `All ${data.chapter_count}`;
        } else {
          rangeWrap.hidden = true;
        }
        syncQueueModeUI();
        updateElevenLabsEstimate();
      } catch (err) {
        state.inspectedChapterCount = 0;
        el("chapter-range-wrap").hidden = true;
        setSourceFeedback(err.message, "error");
        updatePresetSummary();
      } finally {
        setButtonLoading(btn, false);
      }
    }

    el("inspect-source-btn").addEventListener("click", inspectCurrentSource);
    el("source-uri").addEventListener("input", () => {
      if (el("source-uri").value.trim() && state.bulkArchives.length > 0) {
        state.bulkArchives = [];
        renderBulkArchivesList();
      }
      syncRecentSourceChip();
    });
    el("reuse-source-btn").addEventListener("click", () => {
      if (!state.lastSource) return;
      el("source-uri").value = state.lastSource;
      el("source-type").value = state.lastSourceId || "";
      syncRecentSourceChip();
      inspectCurrentSource();
    });
    el("range-ch1-btn").addEventListener("click", () => {
      el("chapter-start").value = "1";
      el("chapter-end").value = "1";
      updatePresetSummary();
      updateElevenLabsEstimate();
      showToast(`Applied preset "${profile.name}".`, "ok", {
        actionLabel: "Undo",
        onAction: undoLastChange,
      });
    });
    el("range-all-btn").addEventListener("click", () => {
      el("chapter-start").value = "1";
      el("chapter-end").value = String(Math.max(1, state.inspectedChapterCount || 1));
      updatePresetSummary();
      updateElevenLabsEstimate();
      showToast(`Applied preset "${profile.name}".`, "ok", {
        actionLabel: "Undo",
        onAction: undoLastChange,
      });
    });
    el("chapter-start").addEventListener("input", () => {
      updatePresetSummary();
      updateElevenLabsEstimate();
      showToast(`Applied preset "${profile.name}".`, "ok", {
        actionLabel: "Undo",
        onAction: undoLastChange,
      });
    });
    el("chapter-end").addEventListener("input", () => {
      updatePresetSummary();
      updateElevenLabsEstimate();
      showToast(`Applied preset "${profile.name}".`, "ok", {
        actionLabel: "Undo",
        onAction: undoLastChange,
      });
    });
    el("chapters-per-job").addEventListener("input", updatePresetSummary);
    for (const radio of document.querySelectorAll('input[name="queue_mode"]')) {
      radio.addEventListener("change", syncQueueModeUI);
    }

    // Script Panel
    function syncScriptModePanels() {
      const mode = document.querySelector('input[name="script_mode"]:checked')?.value || "prompt";
      el("script-prompt-wrap").hidden = mode !== "prompt";
      el("script-upload-wrap").hidden = mode !== "upload";
      el("script-gemini-note").hidden = mode !== "gemini";
      updateReadinessUI();
    }
    for (const radio of document.querySelectorAll('input[name="script_mode"]')) {
      radio.addEventListener("change", syncScriptModePanels);
    }

    function showPreppedChapter(val) {
      const openBtn = el("open-sheets-btn");
      if (typeof val === "string" && val.startsWith("batch:")) {
        const batch = state.preppedBatches[parseInt(val.slice(6), 10) || 0];
        if (!batch) return;
        el("prep-prompt-text").value = batch.prompt_text || "";
        el("prep-chapter-meta").textContent = `${batch.chapter_ids.length} ch · ${batch.panel_count} panels · ${batch.sheet_count} sheets`;
        openBtn.textContent = "Open Batch Sheets";
        return;
      }
      openBtn.textContent = "Open Contact Sheets";
      if (val === "all") {
        const totalPanels = state.preppedChapters.reduce((s, c) => s + (c.panel_count || 0), 0);
        const totalSheets = state.preppedChapters.reduce((s, c) => s + (c.sheet_count || 0), 0);
        el("prep-prompt-text").value = state.combinedPromptText || "";
        el("prep-chapter-meta").textContent = `${state.preppedChapters.length} ch · ${totalPanels} panels · ${totalSheets} sheets`;
        return;
      }
      const item = state.preppedChapters[parseInt(val, 10) || 0];
      if (!item) return;
      el("prep-prompt-text").value = item.prompt_text || "";
      el("prep-chapter-meta").textContent = `${item.panel_count} panels · ${item.sheet_count} sheets`;
    }

    function syncScriptProgressUI() {
      const ids = state.scriptChapterIds || [];
      const hasScript = ids.length > 0 && Boolean(state.uploadedScriptPath);
      el("save-pasted-script-btn").textContent = hasScript ? "Add Batch to Script" : "Validate & Use Script";
      el("replace-pasted-script-btn").hidden = !hasScript;
      el("clear-pasted-script-btn").hidden = !hasScript;

      const wrap = el("script-progress-wrap");
      const prepDetails = el("prep-section-details");
      const prepBadge = el("prep-section-badge");
      if (!hasScript) {
        wrap.hidden = true;
        prepBadge.textContent = state.preppedChapters.length > 0
          ? `${state.preppedChapters.length} ch prepped`
          : "";
        updateReadinessUI();
        return;
      }
      wrap.hidden = false;
      const targetTotal = Math.max(state.preppedChapters.length || 0, getSelectedChapterRange().count || 0);
      const summary = el("script-progress-summary");
      summary.innerHTML = "";
      const strong = document.createElement("strong");
      if (targetTotal > ids.length) {
        strong.textContent = `${ids.length} / ${targetTotal}`;
        summary.append(strong, " chapters ready");
      } else {
        strong.textContent = String(ids.length);
        summary.append(strong, ` ${ids.length === 1 ? "chapter" : "chapters"} ready`);
        prepDetails.open = false;
      }
      prepBadge.textContent = state.preppedChapters.length > 0
        ? `${state.preppedChapters.length} ch prepped`
        : `${ids.length} ch loaded`;

      const cleaned = ids.map((id) => cleanChapterLabel(id));
      el("script-progress-range").textContent = cleaned.length > 1
        ? `${cleaned[0]} – ${cleaned[cleaned.length - 1]}`
        : (cleaned[0] || "View chapters");
      const pillList = el("script-progress-chapters");
      pillList.innerHTML = "";
      cleaned.forEach((lbl, idx) => {
        const pill = document.createElement("span");
        pill.className = "chapter-pill";
        pill.textContent = lbl;
        pill.title = ids[idx];
        pillList.appendChild(pill);
      });
      updateReadinessUI();
    }

    function resetScriptState() {
      el("paste-script-json").value = "";
      el("pasted-script-status").dataset.tone = "";
      el("pasted-script-status").textContent = "No script validated yet";
      el("prep-section-details").open = true;
      state.uploadedScriptPath = null;
      state.scriptChapterIds = [];
      state.scriptEstimate = null;
      state.readableScript = "";
      state.voChunks = [];
      state.scriptHasHook = false;
      state.scriptHookPreview = "";
      el("script-file-label").textContent = "No file selected";
      el("script-file-label").dataset.tone = "";
      el("vo-script-wrap").hidden = true;
      el("vo-hook-badge").hidden = true;
      el("vo-script-preview").value = "";
      el("vo-chunk-select").innerHTML = "";
      el("vo-chunk-select").hidden = true;
      syncScriptProgressUI();
      updateElevenLabsEstimate();
      updateLiveStagePreview();
    }

    function syncVoChunkPreview() {
      const val = el("vo-chunk-select").value;
      if (val && val !== "all" && state.voChunks.length > 1) {
        const chunk = state.voChunks[parseInt(val, 10) || 0];
        el("vo-script-preview").value = chunk?.text || "";
        return;
      }
      el("vo-script-preview").value = state.readableScript || "";
    }

    function syncReadableScriptBox() {
      const hasText = Boolean(state.readableScript && state.readableScript.trim());
      el("vo-script-wrap").hidden = !hasText;
      const hookBadge = el("vo-hook-badge");
      if (!hasText) {
        hookBadge.hidden = true;
      } else if (state.scriptHasHook) {
        hookBadge.hidden = false;
        hookBadge.textContent = "Hook included";
        hookBadge.dataset.tone = "ok";
        hookBadge.title = state.scriptHookPreview || "Beat 1 is marked as an opening hook.";
      } else if (state.scriptHookPreview) {
        hookBadge.hidden = false;
        hookBadge.textContent = "Opening line ready";
        hookBadge.dataset.tone = "";
        hookBadge.title = state.scriptHookPreview;
      } else {
        hookBadge.hidden = true;
      }
      const sel = el("vo-chunk-select");
      if (!hasText) {
        sel.innerHTML = "";
        sel.hidden = true;
        updateLiveStagePreview();
        return;
      }
      sel.innerHTML = "";
      if (state.voChunks.length > 1) {
        state.voChunks.forEach((chunk, idx) => {
          const opt = document.createElement("option");
          opt.value = String(idx);
          opt.textContent = `${chunk.label} (~${chunk.est_duration_min} min · ${chunk.characters.toLocaleString()} chars)`;
          sel.appendChild(opt);
        });
        const allOpt = document.createElement("option");
        allOpt.value = "all";
        allOpt.textContent = `All chapters combined (${state.readableScript.trim().length.toLocaleString()} chars)`;
        sel.appendChild(allOpt);
        sel.value = "0";
        sel.hidden = false;
      } else {
        sel.hidden = true;
      }
      syncVoChunkPreview();
      updateLiveStagePreview();
    }

    el("vo-chunk-select").addEventListener("change", syncVoChunkPreview);

    el("prep-prompt-btn").addEventListener("click", async () => {
      const source = el("source-uri").value.trim();
      const hasBulk = state.bulkArchives.length >= 2;
      const status = el("prep-prompt-status");
      if (!source && !hasBulk) {
        setActiveStep("chapters");
        el("source-uri").focus();
        showToast("Load chapters first before generating contact sheets.", "error");
        return;
      }
      const btn = el("prep-prompt-btn");
      setButtonLoading(btn, true, "Generating sheets…");
      status.dataset.tone = "";
      status.textContent = "Slicing panels and generating adaptive contact sheets…";
      try {
        const range = getSelectedChapterRange();
        const chPerPrompt = Math.max(1, parseInt(el("chapters-per-prompt").value, 10) || 3);
        const payload = hasBulk
          ? { sources: state.bulkArchives.map((a) => a.path), source_id: "archive", chapters_per_prompt: chPerPrompt }
          : { source, source_id: el("source-type").value || null, chapter_start: range.chapter_start, chapter_end: range.chapter_end, chapters_per_prompt: chPerPrompt };
        const res = await fetch("/api/prep-prompt", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await res.json().catch(() => ({}));
        if (res.status === 507 && data.storage) {
          state.storageEstimate = data.storage;
          renderStorageCard(data.storage);
          showToast(data.detail || "Insufficient disk space for prompt prep.", "error");
        }
        if (!res.ok) throw new Error(data.detail || `Prep prompt failed (${res.status})`);
        state.prepOutDir = data.out_dir || null;
        state.combinedPromptText = data.combined_prompt_text || "";
        state.preppedChapters = data.chapters || [];
        state.preppedBatches = data.batches || [];
        const sel = el("prep-chapter-select");
        sel.innerHTML = "";
        if (state.preppedBatches.length > 1) {
          state.preppedBatches.forEach((b, idx) => {
            const opt = document.createElement("option");
            opt.value = `batch:${idx}`;
            opt.textContent = `${b.label} (${b.sheet_count} sheets)`;
            sel.appendChild(opt);
          });
        }
        if (state.preppedChapters.length > 1) {
          const allOpt = document.createElement("option");
          allOpt.value = "all";
          allOpt.textContent = `All ${state.preppedChapters.length} chapters combined`;
          sel.appendChild(allOpt);
        }
        state.preppedChapters.forEach((ch, i) => {
          const opt = document.createElement("option");
          opt.value = String(i);
          opt.textContent = ch.chapter_id;
          sel.appendChild(opt);
        });
        sel.hidden = sel.options.length <= 1;
        el("prep-result-wrap").hidden = state.preppedChapters.length === 0;
        if (state.preppedBatches.length > 1) {
          sel.value = "batch:0";
          showPreppedChapter("batch:0");
        } else if (state.preppedChapters.length > 1) {
          sel.value = "all";
          showPreppedChapter("all");
        } else if (state.preppedChapters.length === 1) {
          showPreppedChapter("0");
        }
        status.dataset.tone = "ok";
        status.textContent = state.preppedBatches.length > 1
          ? `Prepared ${state.preppedChapters.length} chapters in ${state.preppedBatches.length} batches.`
          : `Prepared ${state.preppedChapters.length} ${state.preppedChapters.length === 1 ? "chapter" : "chapters"}.`;
        syncScriptProgressUI();
        refreshCacheStats();
      } catch (err) {
        status.dataset.tone = "error";
        status.textContent = err.message;
      } finally {
        setButtonLoading(btn, false);
      }
    });

    el("prep-chapter-select").addEventListener("change", (e) => showPreppedChapter(e.target.value));
    el("open-sheets-btn").addEventListener("click", async () => {
      const val = el("prep-chapter-select").value;
      const targetPath = val.startsWith("batch:")
        ? state.preppedBatches[parseInt(val.slice(6), 10) || 0]?.sheets_dir
        : (val === "all" ? state.prepOutDir : state.preppedChapters[parseInt(val, 10) || 0]?.sheets_dir);
      if (!targetPath) return;
      await fetch("/api/open-folder", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: targetPath }),
      }).catch(() => {});
    });

    el("download-vo-script-btn").addEventListener("click", () => {
      const val = el("vo-chunk-select").value;
      let text = state.readableScript;
      let fname = "script.txt";
      if (val && val !== "all" && state.voChunks.length > 1) {
        const chunk = state.voChunks[parseInt(val, 10) || 0];
        if (chunk) {
          text = chunk.text || "";
          fname = `script_part${chunk.index}.txt`;
        }
      }
      if (!text) return;
      const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = fname;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    });

    async function submitPastedScript(modeOverride = null) {
      const raw = el("paste-script-json").value.trim();
      const status = el("pasted-script-status");
      if (!raw) {
        status.dataset.tone = "error";
        status.textContent = "Paste JSON first.";
        return;
      }
      const effectiveMode = modeOverride || (state.uploadedScriptPath ? "append" : "replace");
      const activeBtn = effectiveMode === "replace" && !el("replace-pasted-script-btn").hidden
        ? el("replace-pasted-script-btn")
        : el("save-pasted-script-btn");
      setButtonLoading(activeBtn, true, effectiveMode === "append" ? "Merging…" : "Validating…");
      status.dataset.tone = "";
      status.textContent = effectiveMode === "append" ? "Merging batch…" : "Validating…";
      try {
        const chPerChunk = Math.max(1, parseInt(el("chapters-per-prompt").value, 10) || 3);
        const res = await fetch("/api/save-script", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            raw_json: raw,
            pronunciations: collectPronunciations(),
            mode: effectiveMode,
            existing_script_path: effectiveMode === "append" ? state.uploadedScriptPath : null,
            vo_chapters_per_chunk: chPerChunk,
          }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || `Validation failed (${res.status})`);
        state.uploadedScriptPath = data.path;
        state.scriptChapterIds = data.chapter_ids || [];
        state.scriptEstimate = data.estimate || null;
        state.readableScript = data.readable_script || "";
        state.voChunks = data.vo_chunks || [];
        state.scriptHasHook = Boolean(data.has_hook);
        state.scriptHookPreview = data.hook_preview || "";
        if (data.ai_studio_style_prompt) {
          el("ai-studio-style-prompt").value = data.ai_studio_style_prompt;
        }
        syncReadableScriptBox();
        syncScriptProgressUI();
        updateElevenLabsEstimate();
        if (state.readableScript && state.readableScript.trim()) {
          requestAnimationFrame(() => {
            el("vo-script-wrap").scrollIntoView({ behavior: "smooth", block: "nearest" });
          });
        }

        const added = data.added_count || 0;
        const replaced = data.replaced_count || 0;
        const delta = effectiveMode === "append" ? ` (+${added}${replaced ? `, ${replaced} updated` : ""})` : "";
        status.dataset.tone = "ok";
        status.textContent = `Ready · ${state.scriptChapterIds.length} ch${delta} · ${data.estimate?.beats || 0} beats`;
        el("paste-script-json").value = "";

        const sel = el("prep-chapter-select");
        if (sel.value && sel.value.startsWith("batch:")) {
          const curIdx = parseInt(sel.value.slice(6), 10) || 0;
          if (curIdx + 1 < state.preppedBatches.length) {
            const nextVal = `batch:${curIdx + 1}`;
            sel.value = nextVal;
            showPreppedChapter(nextVal);
            showToast(`Merged — next prompt ready: ${state.preppedBatches[curIdx + 1].label}.`, "ok");
          }
        }
        refreshCacheStats();
      } catch (err) {
        status.dataset.tone = "error";
        status.textContent = err.message;
      } finally {
        setButtonLoading(activeBtn, false);
      }
    }

    el("save-pasted-script-btn").addEventListener("click", () => submitPastedScript(null));
    el("replace-pasted-script-btn").addEventListener("click", async () => {
      if (state.scriptChapterIds.length > 0) {
        const ok = await confirmAction({
          title: "Replace all script chapters?",
          message: `This will overwrite ${state.scriptChapterIds.length} validated chapter(s) with the pasted JSON.`,
          confirmLabel: "Replace All",
        });
        if (!ok) return;
        pushUndoSnapshot("Replace script chapters");
      }
      await submitPastedScript("replace");
    });
    el("clear-pasted-script-btn").addEventListener("click", () => {
      if (state.uploadedScriptPath || el("paste-script-json").value.trim()) {
        pushUndoSnapshot("Clear script");
      }
      resetScriptState();
      showToast("Cleared script.", "ok", {
        actionLabel: "Undo",
        onAction: undoLastChange,
      });
    });

    async function handleScriptFile(file) {
      if (!file) return;
      const lbl = el("script-file-label");
      lbl.textContent = `Uploading ${file.name}…`;
      try {
        const out = await uploadFile(file, "script");
        state.uploadedScriptPath = out.path;
        lbl.textContent = out.filename;
        lbl.dataset.tone = "ok";
        const estRes = await fetch("/api/estimate-script", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ script_path: out.path, pronunciations: collectPronunciations() }),
        });
        if (estRes.ok) {
          const estData = await estRes.json();
          state.scriptChapterIds = estData.chapter_ids || [];
          state.scriptEstimate = estData.estimate || null;
          state.readableScript = estData.readable_script || "";
          state.voChunks = estData.vo_chunks || [];
          state.scriptHasHook = Boolean(estData.has_hook);
          state.scriptHookPreview = estData.hook_preview || "";
          if (estData.ai_studio_style_prompt) {
            el("ai-studio-style-prompt").value = estData.ai_studio_style_prompt;
          }
          syncReadableScriptBox();
          syncScriptProgressUI();
          updateElevenLabsEstimate();
        }
        showToast(`Loaded script: ${out.filename}.`, "ok");
      } catch (err) {
        resetScriptState();
        lbl.textContent = err.message;
        lbl.dataset.tone = "error";
      }
    }

    el("script-upload-btn").addEventListener("click", () => el("script-file-input").click());
    el("script-file-input").addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      if (file) await handleScriptFile(file);
      e.target.value = "";
    });

    // Voice & Music
    const byoDropzone = el("byo-dropzone");
    const byoInput = el("byo-file-input");
    const byoTitle = el("byo-title");
    const byoSub = el("byo-sub");
    const byoClear = el("byo-clear-btn");

    function renderByoPartsUI() {
      const wrap = el("byo-parts-wrap");
      const list = el("byo-parts-list");
      const count = el("byo-parts-count");
      if (state.byoAudioParts.length < 2) {
        wrap.hidden = true;
        list.innerHTML = "";
        return;
      }
      wrap.hidden = false;
      count.textContent = `${state.byoAudioParts.length} audio parts (joined in order)`;
      list.innerHTML = "";
      state.byoAudioParts.forEach((part, idx) => {
        const row = document.createElement("div");
        row.className = "bulk-item";
        const name = document.createElement("span");
        name.className = "bulk-item-name";
        name.textContent = `${idx + 1}. ${part.filename}`;
        const rm = document.createElement("button");
        rm.type = "button";
        rm.className = "compact ghost icon-btn";
        rm.setAttribute("aria-label", `Remove ${part.filename}`);
        rm.textContent = "×";
        rm.addEventListener("click", async () => {
          const removedName = part.filename;
          pushUndoSnapshot(`Remove ${removedName}`);
          state.byoAudioParts.splice(idx, 1);
          await syncJoinedByoAudio();
          showToast(`Removed ${removedName}.`, "ok", {
            actionLabel: "Undo",
            onAction: undoLastChange,
          });
        });
        row.append(name, rm);
        list.appendChild(row);
      });
    }

    async function syncJoinedByoAudio() {
      renderByoPartsUI();
      if (state.byoAudioParts.length === 0) {
        state.uploadedAudioPath = null;
        byoTitle.textContent = "Drop 1 or more audio files";
        byoSub.textContent = "Auto-sorted & joined";
        byoClear.hidden = true;
        syncByoState();
        return;
      }
      if (state.byoAudioParts.length === 1) {
        state.uploadedAudioPath = state.byoAudioParts[0].path;
        byoTitle.textContent = state.byoAudioParts[0].filename;
        byoSub.textContent = "Ready for alignment";
        byoClear.hidden = false;
        syncByoState();
        return;
      }
      byoTitle.textContent = `Joining ${state.byoAudioParts.length} parts…`;
      byoSub.textContent = "Trimming dead air & stitching WAV";
      byoClear.hidden = false;
      byoUploadProgress.removeAttribute("value");
      byoUploadProgress.hidden = false;
      try {
        const res = await fetch("/api/join-audio", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ audio_paths: state.byoAudioParts.map((p) => p.path), gap_s: 0.10 }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || "Audio join failed");
        state.uploadedAudioPath = data.path;
        byoTitle.textContent = `${data.part_count} parts joined (${formatDuration(data.duration_s)})`;
        byoSub.textContent = data.filename;
        syncByoState();
        refreshCacheStats();
      } catch (err) {
        state.uploadedAudioPath = null;
        byoTitle.textContent = "Join failed";
        byoSub.textContent = err.message;
        syncByoState();
      } finally {
        byoUploadProgress.hidden = true;
      }
    }

    async function handleByoFiles(fileList, { append = false } = {}) {
      const files = Array.from(fileList || []).filter((f) => /\.(mp3|wav|ogg|flac|m4a)$/i.test(f.name));
      if (files.length === 0) {
        showToast("Choose .mp3, .wav, .ogg, .flac, or .m4a files.", "error");
        return;
      }
      files.sort((a, b) => naturalCollator.compare(a.name, b.name));
      byoTitle.textContent = `Uploading 1 / ${files.length}…`;
      byoSub.textContent = files[0].name;
      byoUploadProgress.max = files.length;
      byoUploadProgress.value = 0;
      byoUploadProgress.hidden = false;
      const uploaded = [];
      try {
        for (let i = 0; i < files.length; i += 1) {
          const file = files[i];
          byoTitle.textContent = `Uploading ${i + 1} / ${files.length}…`;
          byoSub.textContent = file.name;
          const out = await uploadFile(file, "audio");
          uploaded.push({ filename: out.filename, path: out.path, size: out.size });
          byoUploadProgress.value = i + 1;
        }
      } catch (err) {
        byoTitle.textContent = "Upload failed";
        byoSub.textContent = err.message;
        return;
      } finally {
        byoUploadProgress.hidden = true;
      }
      state.byoAudioParts = (append && state.byoAudioParts.length > 0)
        ? [...state.byoAudioParts, ...uploaded]
        : uploaded;
      state.byoAudioParts.sort((a, b) => naturalCollator.compare(a.filename, b.filename));
      const byoRadio = document.querySelector('input[name="voice_mode"][value="byo"]');
      if (byoRadio && !byoRadio.checked) {
        byoRadio.checked = true;
        syncVoiceModeUI();
      }
      await syncJoinedByoAudio();
    }

    let byoAppendMode = false;
    el("byo-browse-btn").addEventListener("click", () => {
      byoAppendMode = state.byoAudioParts.length > 0;
      byoInput.click();
    });
    el("byo-add-part-btn").addEventListener("click", () => {
      byoAppendMode = true;
      byoInput.click();
    });
    byoDropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      byoDropzone.dataset.dragover = "true";
    });
    byoDropzone.addEventListener("dragleave", () => delete byoDropzone.dataset.dragover);
    byoDropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      delete byoDropzone.dataset.dragover;
      if (e.dataTransfer?.files?.length) handleByoFiles(e.dataTransfer.files, { append: state.byoAudioParts.length > 0 });
    });
    byoInput.addEventListener("change", (e) => {
      if (e.target.files?.length) handleByoFiles(e.target.files, { append: byoAppendMode });
      byoAppendMode = false;
      e.target.value = "";
    });
    byoClear.addEventListener("click", () => {
      if (!state.uploadedAudioPath && state.byoAudioParts.length === 0) return;
      pushUndoSnapshot("Remove audio");
      state.byoAudioParts = [];
      syncJoinedByoAudio();
      showToast("Removed audio.", "ok", {
        actionLabel: "Undo",
        onAction: undoLastChange,
      });
    });

    // Voice speed
    function syncVoiceSpeedUI() {
      const slider = el("voice-speed");
      const readout = el("voice-speed-readout");
      const val = Number(slider.value || 1.0);
      slider.style.setProperty("--attr-min", slider.min || "1.00");
      slider.style.setProperty("--attr-max", slider.max || "1.35");
      slider.style.setProperty("--control-value", String(val));
      const fmt = `${val.toFixed(2)}×`;
      readout.textContent = fmt;
      slider.setAttribute("aria-valuetext", `${val.toFixed(2)}x`);
      for (const chip of document.querySelectorAll("[data-voice-speed]")) {
        const target = Number(chip.dataset.voiceSpeed || 1.0);
        chip.setAttribute("aria-pressed", Math.abs(target - val) < 0.005 ? "true" : "false");
      }
    }
    el("voice-speed").addEventListener("input", () => {
      syncVoiceSpeedUI();
      scheduleStorageEstimate();
    });
    for (const chip of document.querySelectorAll("[data-voice-speed]")) {
      chip.addEventListener("click", () => {
        el("voice-speed").value = chip.dataset.voiceSpeed;
        syncVoiceSpeedUI();
        scheduleDraftSave();
        scheduleStorageEstimate();
      });
    }
    syncVoiceSpeedUI();

    // BGM
    function syncBgmLevelUI() {
      const slider = el("bgm-volume-db");
      const mute = el("opt-bgm-mute");
      const readout = el("bgm-volume-readout");
      const isMuted = Boolean(mute.checked);
      const val = Number(slider.value || -21);
      slider.disabled = isMuted;
      slider.style.setProperty("--attr-min", slider.min || "-36");
      slider.style.setProperty("--attr-max", slider.max || "-14");
      slider.style.setProperty("--control-value", slider.value);
      const label = isMuted ? "Muted" : `${slider.value} dB`;
      readout.textContent = label;
      slider.setAttribute("aria-valuetext", label);
      for (const chip of document.querySelectorAll("[data-bgm-db]")) {
        const target = Number(chip.dataset.bgmDb || -21);
        chip.setAttribute("aria-pressed", !isMuted && Math.abs(target - val) < 0.5 ? "true" : "false");
      }
    }
    el("bgm-volume-db").addEventListener("input", syncBgmLevelUI);
    el("opt-bgm-mute").addEventListener("change", syncBgmLevelUI);
    for (const chip of document.querySelectorAll("[data-bgm-db]")) {
      chip.addEventListener("click", () => {
        el("opt-bgm-mute").checked = false;
        el("bgm-volume-db").value = chip.dataset.bgmDb;
        syncBgmLevelUI();
        scheduleDraftSave();
      });
    }
    syncBgmLevelUI();

    el("bgm-btn").addEventListener("click", () => el("bgm-file-input").click());
    el("bgm-file-input").addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      el("bgm-label").textContent = `Uploading ${file.name}…`;
      try {
        const out = await uploadFile(file, "bgm");
        state.uploadedBgmPath = out.path;
        el("bgm-label").textContent = out.filename;
        el("bgm-label").dataset.tone = "ok";
        el("bgm-clear-btn").hidden = false;
      } catch (err) {
        state.uploadedBgmPath = null;
        el("bgm-label").textContent = err.message;
        el("bgm-label").dataset.tone = "error";
      }
      e.target.value = "";
    });
    el("bgm-clear-btn").addEventListener("click", () => {
      state.uploadedBgmPath = null;
      el("bgm-label").textContent = "Auto mood-reactive bed";
      el("bgm-label").dataset.tone = "";
      el("bgm-clear-btn").hidden = true;
    });

    // Pronunciations
    function addPronRow(term = "", phonetic = "") {
      const row = document.createElement("div");
      row.className = "dict-row";
      const termInput = document.createElement("input");
      termInput.type = "text";
      termInput.placeholder = "Display name";
      termInput.value = term;
      const phonInput = document.createElement("input");
      phonInput.type = "text";
      phonInput.placeholder = "Spoken form";
      phonInput.value = phonetic;
      const rmBtn = document.createElement("button");
      rmBtn.type = "button";
      rmBtn.className = "compact ghost icon-btn";
      rmBtn.setAttribute("aria-label", "Remove pronunciation");
      rmBtn.textContent = "×";
      rmBtn.addEventListener("click", () => row.remove());
      row.append(termInput, phonInput, rmBtn);
      pronRows.appendChild(row);
    }
    el("add-pron-btn").addEventListener("click", () => addPronRow());
    el("export-script-hint-btn").addEventListener("click", () => {
      el("script-tip-note").hidden = !el("script-tip-note").hidden;
    });
    addPronRow();

    function collectPronunciations() {
      const map = {};
      for (const row of pronRows.querySelectorAll(".dict-row")) {
        const [kInp, vInp] = row.querySelectorAll("input");
        const k = kInp?.value.trim() || "";
        const v = vInp?.value.trim() || "";
        if (k && v) map[k] = v;
      }
      return Object.keys(map).length > 0 ? map : null;
    }

    // ElevenLabs estimates
    function updateElevenLabsEstimate() {
      const vMode = document.querySelector('input[name="voice_mode"]:checked')?.value || "byo";
      const isEL = vMode === "tts" && el("tts-provider").value === "elevenlabs";
      el("tts-model-wrap").hidden = !isEL;
      el("elevenlabs-estimate-wrap").hidden = !isEL;
      if (!isEL) return;

      const isFlash = el("tts-model").value === "eleven_flash_v2_5";
      const main = el("elevenlabs-estimate-main");
      const sub = el("elevenlabs-estimate-sub");
      if (state.scriptEstimate) {
        const e = state.scriptEstimate;
        const active = isFlash ? e.elevenlabs_credits_flash_v2_5 : e.elevenlabs_credits_multilingual_v2;
        const other = isFlash ? e.elevenlabs_credits_multilingual_v2 : e.elevenlabs_credits_flash_v2_5;
        main.innerHTML = "";
        const strong = document.createElement("strong");
        strong.textContent = `${active.toLocaleString()} credits`;
        main.append(strong, ` (${e.characters.toLocaleString()} chars · ~${e.est_duration_min} min)`);
        sub.textContent = `${isFlash ? "Multilingual v2" : "Flash v2.5"}: ${other.toLocaleString()} credits`;
        return;
      }
      const ch = getSelectedChapterRange().count;
      const mult = isFlash ? 0.5 : 1.0;
      main.innerHTML = "";
      const strong = document.createElement("strong");
      strong.textContent = `~${Math.ceil(ch * 1500 * mult).toLocaleString()}–${Math.ceil(ch * 2000 * mult).toLocaleString()} credits`;
      main.append(strong, ` for ${ch} ch`);
      sub.textContent = isFlash ? "Flash v2.5 (0.5x)" : "Multilingual v2 (1.0x)";
    }

    // Reset composer
    function clearChapterComposer({ focusSource = false } = {}) {
      el("source-uri").value = "";
      el("source-type").value = "";
      state.inspectedChapterCount = 0;
      el("chapter-range-wrap").hidden = true;
      el("chapter-start").value = "1";
      el("chapter-end").value = "1";
      const singleR = document.querySelector('input[name="queue_mode"][value="single"]');
      if (singleR) singleR.checked = true;
      el("chapters-per-job").value = "1";
      el("chapters-per-job-wrap").hidden = true;
      state.bulkArchives = [];
      renderBulkArchivesList();
      el("archive-dz-title").textContent = "Drop .cbz / .zip archives";
      el("archive-dz-sub").textContent = "Multi-select to bulk queue or combine";
      setSourceFeedback("");
      el("output-path").value = "";
      state.prepOutDir = null;
      state.combinedPromptText = "";
      state.preppedChapters = [];
      state.preppedBatches = [];
      el("prep-result-wrap").hidden = true;
      el("prep-prompt-text").value = "";
      el("prep-chapter-select").innerHTML = "";
      el("prep-chapter-select").hidden = true;
      el("prep-chapter-meta").textContent = "";
      el("open-sheets-btn").textContent = "Open Contact Sheets";
      el("prep-prompt-status").dataset.tone = "";
      el("prep-prompt-status").textContent = "Slices chapters into readable sheets for any AI chat.";
      resetScriptState();
      state.byoAudioParts = [];
      state.uploadedAudioPath = null;
      renderByoPartsUI();
      byoTitle.textContent = "Drop 1 or more audio files";
      byoSub.textContent = "Auto-sorted & joined";
      byoClear.hidden = true;
      syncByoState();
      el("voice-speed").value = "1.00";
      syncVoiceSpeedUI();
      el("bgm-volume-db").value = "-21";
      el("opt-bgm-mute").checked = false;
      syncBgmLevelUI();
      updatePresetSummary();
      syncRecentSourceChip();
      if (focusSource) {
        setActiveStep("chapters");
        el("source-uri").focus();
      }
    }

    el("clear-composer-btn").addEventListener("click", () => {
      if (composerHasContent()) {
        pushUndoSnapshot("Reset workspace");
        clearChapterComposer({ focusSource: true });
        showToast("Reset workspace.", "ok", {
          actionLabel: "Undo",
          onAction: undoLastChange,
        });
      } else {
        clearChapterComposer({ focusSource: true });
      }
    });

    // Bind live controls
    for (const node of document.querySelectorAll('input[name="mode"], input[name="quality"], input[name="caption_style"], #encoder-select, #opt-captions, #opt-karaoke')) {
      node.addEventListener("change", updatePresetSummary);
    }
    for (const radio of document.querySelectorAll('input[name="bulk_mode"]')) {
      radio.addEventListener("change", () => {
        renderBulkArchivesList();
        updatePresetSummary();
      });
    }
    for (const radio of document.querySelectorAll('input[name="voice_mode"]')) {
      radio.addEventListener("change", syncVoiceModeUI);
    }
    el("tts-provider").addEventListener("change", (e) => {
      loadVoices(e.target.value);
      updateElevenLabsEstimate();
      updateReadinessUI();
    });
    el("tts-model").addEventListener("change", updateElevenLabsEstimate);

    // Sources, Voices, Settings Dialog
    async function loadSources() {
      try {
        const res = await fetch("/api/sources");
        if (!res.ok) return;
        const data = await res.json();
        const select = el("source-type");
        for (const src of data.sources || []) {
          const opt = document.createElement("option");
          opt.value = src.id;
          opt.textContent = src.label;
          select.appendChild(opt);
        }
      } catch {}
    }

    async function loadVoices(provider) {
      const select = el("tts-voice");
      select.innerHTML = "";
      try {
        const res = await fetch(`/api/voices/${encodeURIComponent(provider)}`);
        const data = res.ok ? await res.json() : { voices: [] };
        const def = document.createElement("option");
        def.value = "";
        def.textContent = "Provider default";
        select.appendChild(def);
        for (const v of data.voices || []) {
          const opt = document.createElement("option");
          opt.value = v;
          opt.textContent = v;
          select.appendChild(opt);
        }
      } catch {
        const def = document.createElement("option");
        def.value = "";
        def.textContent = "Provider default";
        select.appendChild(def);
      }
    }

    function renderSettingsBadges(settings) {
      for (const key of ["GEMINI_API_KEY", "ELEVENLABS_API_KEY", "FISH_API_KEY"]) {
        const badge = document.getElementById(`badge-${key}`);
        if (!badge) continue;
        const info = settings[key] || { configured: false, masked: "" };
        badge.dataset.configured = info.configured ? "true" : "false";
        badge.textContent = info.configured ? `Saved · ${info.masked}` : "Not set";
      }
    }

    async function loadSettings() {
      try {
        const res = await fetch("/api/settings");
        if (res.ok) renderSettingsBadges(await res.json());
      } catch {}
    }

    el("open-settings-btn").addEventListener("click", async () => {
      el("settings-feedback").hidden = true;
      settingsDialog.showModal();
      await loadSettings();
    });
    el("close-settings-btn").addEventListener("click", () => settingsDialog.close());
    el("cancel-settings-btn").addEventListener("click", () => settingsDialog.close());
    el("settings-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const updates = {};
      for (const inp of document.querySelectorAll("[data-env-key]")) {
        if (inp.value.trim()) updates[inp.dataset.envKey] = inp.value.trim();
      }
      const fb = el("settings-feedback");
      if (!Object.keys(updates).length) {
        fb.textContent = "Enter a key value to save, or press Clear to remove one.";
        fb.dataset.tone = "";
        fb.hidden = false;
        return;
      }
      try {
        const res = await fetch("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(updates),
        });
        if (!res.ok) throw new Error("Failed to save keys.");
        renderSettingsBadges(await res.json());
        for (const inp of document.querySelectorAll("[data-env-key]")) inp.value = "";
        fb.textContent = "Saved securely to local .env.";
        fb.dataset.tone = "ok";
        fb.hidden = false;
      } catch (err) {
        fb.textContent = err.message;
        fb.dataset.tone = "error";
        fb.hidden = false;
      }
    });
    for (const btn of document.querySelectorAll("[data-clear-key]")) {
      btn.addEventListener("click", async () => {
        const key = btn.dataset.clearKey;
        const fb = el("settings-feedback");
        try {
          const res = await fetch("/api/settings", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ [key]: "" }),
          });
          if (!res.ok) throw new Error("Failed to clear key.");
          renderSettingsBadges(await res.json());
          fb.textContent = `${key} cleared.`;
          fb.dataset.tone = "ok";
          fb.hidden = false;
        } catch (err) {
          fb.textContent = err.message;
          fb.dataset.tone = "error";
          fb.hidden = false;
        }
      });
    }

    // Series Profiles
    function renderProfilesSelect(profiles) {
      state.profiles = Array.isArray(profiles) ? profiles : [];
      const sel = el("profile-select");
      const prev = state.selectedProfileName;
      sel.innerHTML = "";
      const emptyOpt = document.createElement("option");
      emptyOpt.value = "";
      emptyOpt.textContent = "Preset: None";
      sel.appendChild(emptyOpt);
      for (const p of state.profiles) {
        const opt = document.createElement("option");
        opt.value = p.name;
        opt.textContent = p.name;
        sel.appendChild(opt);
      }
      if (prev && state.profiles.some((p) => p.name === prev)) {
        sel.value = prev;
      } else {
        state.selectedProfileName = "";
        sel.value = "";
      }
      el("delete-profile-btn").hidden = !state.selectedProfileName;
    }

    async function loadProfiles() {
      try {
        const res = await fetch("/api/profiles");
        if (res.ok) renderProfilesSelect((await res.json()).profiles || []);
      } catch {}
    }

    function applyProfile(profile) {
      if (!profile) return;
      pushUndoSnapshot(`Apply preset "${profile.name}"`);
      el("profile-name-input").value = profile.name || "";
      const modeR = document.querySelector(`input[name="mode"][value="${profile.mode || "recap"}"]`);
      if (modeR) modeR.checked = true;
      const qR = document.querySelector(`input[name="quality"][value="${profile.fast ? "fast" : "hq"}"]`);
      if (qR) qR.checked = true;
      const csR = document.querySelector(`input[name="caption_style"][value="${profile.caption_style || "outline"}"]`);
      if (csR) csR.checked = true;
      if (profile.encoder) el("encoder-select").value = profile.encoder;
      el("opt-captions").checked = profile.captions !== false;
      el("opt-karaoke").checked = profile.karaoke !== false;
      el("opt-clean-work").checked = Boolean(profile.clean_work);
      if (profile.tts_provider) {
        el("tts-provider").value = profile.tts_provider;
        loadVoices(profile.tts_provider).then(() => {
          if (profile.tts_voice) el("tts-voice").value = profile.tts_voice;
        });
      }
      if (profile.tts_model) el("tts-model").value = profile.tts_model;
      if (profile.bgm_path) {
        state.uploadedBgmPath = profile.bgm_path;
        el("bgm-label").textContent = profile.bgm_label || shortName(profile.bgm_path);
        el("bgm-label").dataset.tone = "ok";
        el("bgm-clear-btn").hidden = false;
      } else {
        state.uploadedBgmPath = null;
        el("bgm-label").textContent = "Auto mood-reactive bed";
        el("bgm-label").dataset.tone = "";
        el("bgm-clear-btn").hidden = true;
      }
      if (typeof profile.voice_speed === "number" && Number.isFinite(profile.voice_speed)) {
        const clampedSpeed = Math.max(1.0, Math.min(1.35, Math.round(profile.voice_speed * 20) / 20));
        el("voice-speed").value = clampedSpeed.toFixed(2);
      } else {
        el("voice-speed").value = "1.00";
      }
      syncVoiceSpeedUI();
      if (typeof profile.bgm_volume_db === "number" && Number.isFinite(profile.bgm_volume_db)) {
        if (profile.bgm_volume_db <= -60) {
          el("opt-bgm-mute").checked = true;
        } else {
          el("opt-bgm-mute").checked = false;
          const clamped = Math.max(-36, Math.min(-14, Math.round(profile.bgm_volume_db)));
          el("bgm-volume-db").value = String(clamped);
        }
      } else {
        el("opt-bgm-mute").checked = false;
        el("bgm-volume-db").value = "-21";
      }
      syncBgmLevelUI();
      if (profile.output_dir) el("output-path").value = profile.output_dir;
      if (profile.last_source) {
        state.lastSource = profile.last_source;
        syncRecentSourceChip();
      }
      pronRows.innerHTML = "";
      const entries = Object.entries(profile.pronunciations || {});
      if (entries.length) entries.forEach(([k, v]) => addPronRow(k, v));
      else addPronRow();
      updatePresetSummary();
      updateElevenLabsEstimate();
      showToast(`Applied preset "${profile.name}".`, "ok", {
        actionLabel: "Undo",
        onAction: undoLastChange,
      });
    }

    el("profile-select").addEventListener("change", (e) => {
      state.selectedProfileName = e.target.value;
      el("delete-profile-btn").hidden = !state.selectedProfileName;
      const found = state.profiles.find((p) => p.name === state.selectedProfileName);
      if (found) applyProfile(found);
    });

    function buildSharedOptions() {
      return {
        mode: document.querySelector('input[name="mode"]:checked')?.value || "recap",
        fast: document.querySelector('input[name="quality"]:checked')?.value === "fast",
        encoder: el("encoder-select").value || "auto",
        captions: el("opt-captions").checked,
        caption_style: document.querySelector('input[name="caption_style"]:checked')?.value || "outline",
        karaoke: el("opt-karaoke").checked,
        resume: el("opt-resume").checked,
        clean_work: el("opt-clean-work").checked,
        tts_provider: el("tts-provider").value || "edge",
        tts_voice: el("tts-voice").value || null,
        tts_model: el("tts-provider").value === "elevenlabs" ? el("tts-model").value : null,
        bgm_path: state.uploadedBgmPath,
        bgm_volume_db: el("opt-bgm-mute").checked ? -60 : Number(el("bgm-volume-db").value || -21),
        voice_speed: Number(el("voice-speed").value || 1.0),
        pronunciations: collectPronunciations(),
      };
    }

    el("save-profile-btn").addEventListener("click", async () => {
      const name = (el("profile-name-input").value || state.selectedProfileName || "").trim();
      if (!name) {
        el("profile-name-input").focus();
        showToast("Enter a preset name first.", "error");
        return;
      }
      const payload = {
        name,
        ...buildSharedOptions(),
        bgm_label: state.uploadedBgmPath ? el("bgm-label").textContent : null,
        output_dir: el("output-path").value.trim() || null,
        last_source: state.lastSource || el("source-uri").value.trim() || null,
      };
      try {
        const res = await fetch("/api/profiles", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || "Could not save preset.");
        state.selectedProfileName = name;
        renderProfilesSelect(data.profiles || []);
        showToast(`Saved preset "${name}".`, "ok");
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    el("delete-profile-btn").addEventListener("click", async () => {
      const name = state.selectedProfileName;
      if (!name) return;
      const ok = await confirmAction({
        title: "Delete preset?",
        message: `Delete saved preset "${name}"? This cannot be undone.`,
        confirmLabel: "Delete Preset",
      });
      if (!ok) return;
      try {
        const res = await fetch(`/api/profiles/${encodeURIComponent(name)}`, { method: "DELETE" });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || "Could not delete preset.");
        state.selectedProfileName = "";
        el("profile-name-input").value = "";
        renderProfilesSelect(data.profiles || []);
        showToast(`Deleted preset "${name}".`, "ok");
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    // Preview & Queue
    function loadPreviewForJob(job) {
      if (!job || !job.job_id) return;
      state.previewJobId = job.job_id;
      state.previewOutputPath = job.output_path || null;
      monitorFrame.dataset.hasVideo = "true";
      previewVideo.src = `/api/jobs/${encodeURIComponent(job.job_id)}/video`;
      previewVideo.load();
      monitorTitle.textContent = job.label || "Rendered video";
      openPreviewFolderBtn.hidden = false;
      setStageMode("video");
    }

    openPreviewFolderBtn.addEventListener("click", async () => {
      const body = state.previewJobId ? { job_id: state.previewJobId } : (state.previewOutputPath ? { path: state.previewOutputPath } : null);
      if (!body) return;
      try {
        const res = await fetch("/api/open-folder", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Could not open folder.");
        }
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    function closeStream() {
      if (state.eventSource) {
        state.eventSource.close();
        state.eventSource = null;
      }
      state.subscribedJobId = null;
    }

    function applyActiveProgress(evt, label = "") {
      const displayJob = cleanJobLabel(label) || cleanChapterLabel(evt.chapter_id) || "Render job";
      progJobTitle.textContent = displayJob;
      progJobTitle.title = label || displayJob;

      const stageName = STAGE_LABELS[evt.stage] || (evt.stage || "Working");
      progStage.textContent = evt.chapter_id
        ? `${stageName} · ${cleanChapterLabel(evt.chapter_id)}`
        : stageName;

      const cleanMsg = evt.chapter_id
        ? String(evt.message || "").replace(evt.chapter_id, cleanChapterLabel(evt.chapter_id))
        : (evt.message || "");
      progMessage.textContent = cleanMsg;
      progMessage.dataset.tone = evt.status === "error" ? "error" : (evt.status === "done" ? "done" : "");

      const activeState = evt.status === "error"
        ? "error"
        : (evt.status === "done" ? "done" : ((evt.status === "running" || evt.status === "queued") ? "true" : "false"));
      activeProgressBox.dataset.active = activeState;
      progressBar.dataset.status = evt.status || "running";

      const hasOverall = typeof evt.progress === "number" && Number.isFinite(evt.progress);
      if (evt.status === "done") {
        progressBar.max = 1000;
        progressBar.value = 1000;
        progPct.textContent = "100%";
      } else if (hasOverall) {
        const clamped = Math.max(0, Math.min(1, evt.progress));
        progressBar.max = 1000;
        progressBar.value = Math.round(clamped * 1000);
        progPct.textContent = `${Math.round(clamped * 100)}%`;
      } else if (evt.total > 0) {
        progressBar.max = evt.total;
        progressBar.value = Math.min(evt.current, evt.total);
        progPct.textContent = `${Math.min(100, Math.round((evt.current / evt.total) * 100))}%`;
      } else if (evt.status === "cancelled" || evt.status === "idle") {
        progressBar.max = 1000;
        progressBar.value = 0;
        progPct.textContent = "—";
      } else {
        progressBar.removeAttribute("value");
        progPct.textContent = "…";
      }

      if (evt.chapter_total > 1 && evt.chapter_index > 0 && evt.total > 0 && evt.stage === "render") {
        progCount.textContent = `Ch ${evt.chapter_index}/${evt.chapter_total} · ${evt.current}/${evt.total}`;
      } else if (evt.chapter_total > 1 && evt.chapter_index > 0) {
        progCount.textContent = `Ch ${evt.chapter_index}/${evt.chapter_total}`;
      } else if (evt.total > 0) {
        progCount.textContent = `${evt.current}/${evt.total}`;
      } else if (evt.status === "done") {
        progCount.textContent = "Done";
      } else {
        progCount.textContent = "—";
      }

      const elapsedS = Number(evt.elapsed_s) || 0;
      const etaS = (evt.eta_s == null || !Number.isFinite(Number(evt.eta_s))) ? null : Number(evt.eta_s);
      progTime.textContent = renderActiveTimeText(elapsedS, etaS, evt.status);
      cancelBtn.hidden = !(evt.status === "running" || evt.status === "queued");

      if (evt.status === "running") {
        activeTickBase = { ts: Date.now(), elapsed_s: elapsedS, eta_s: etaS, job_id: evt.job_id || "" };
        ensureActiveTicker();
      } else {
        stopActiveTicker();
      }
    }

    function appendQueueItemCard(job) {
      const card = document.createElement("div");
      card.className = "queue-item";
      card.dataset.status = job.status;

      const top = document.createElement("div");
      top.className = "queue-item-top";
      const title = document.createElement("span");
      title.className = "queue-item-title";
      title.textContent = cleanJobLabel(job.label || job.job_id);
      title.title = job.source || job.label;

      const badge = document.createElement("span");
      badge.className = "status-pill";
      if (job.status === "queued") { badge.textContent = `#${job.queue_position || "?"}`; }
      else if (job.status === "done") { badge.textContent = "Done"; badge.dataset.tone = "ok"; }
      else if (job.status === "error") { badge.textContent = "Failed"; badge.dataset.tone = "error"; }
      else if (job.status === "cancelled") { badge.textContent = "Cancelled"; badge.dataset.tone = "warn"; }
      top.append(title, badge);

      const sub = document.createElement("div");
      sub.className = "queue-item-sub";
      const tag = `${job.mode === "cinematic" ? "2.5D" : "Recap"} · ${job.fast ? "720p" : "1080p"}`;
      if (job.status === "error" && job.error) {
        sub.textContent = job.error;
      } else if (job.output_path) {
        sub.textContent = `${tag} · ${shortName(job.output_path)}`;
      } else {
        const cleanMsg = job.chapter_id
          ? String(job.message || "").replace(job.chapter_id, cleanChapterLabel(job.chapter_id))
          : (job.message || job.status);
        sub.textContent = `${tag} · ${cleanMsg}`;
      }

      const actions = document.createElement("div");
      actions.className = "queue-item-actions";
      if (job.status === "queued" && !job.done) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "compact ghost";
        btn.textContent = "Remove";
        btn.addEventListener("click", () => removeJob(job.job_id));
        actions.appendChild(btn);
      } else if (job.done) {
        if (job.status === "done") {
          const prevBtn = document.createElement("button");
          prevBtn.type = "button";
          prevBtn.className = "compact";
          prevBtn.textContent = state.previewJobId === job.job_id ? "Playing" : "Preview";
          prevBtn.addEventListener("click", () => {
            loadPreviewForJob(job);
            renderQueueUI();
          });
          const openBtn = document.createElement("button");
          openBtn.type = "button";
          openBtn.className = "compact ghost";
          openBtn.textContent = "Folder";
          openBtn.addEventListener("click", () => openFolderForJob(job.job_id));
          actions.append(prevBtn, openBtn);
        }
        if ((job.status === "error" || job.status === "cancelled") && job.can_retry !== false) {
          const retryBtn = document.createElement("button");
          retryBtn.type = "button";
          retryBtn.className = "compact";
          retryBtn.textContent = "Retry";
          retryBtn.addEventListener("click", () => retryJob(job.job_id));
          actions.appendChild(retryBtn);
        }
        const rmBtn = document.createElement("button");
        rmBtn.type = "button";
        rmBtn.className = "compact ghost";
        rmBtn.textContent = "Dismiss";
        rmBtn.addEventListener("click", () => removeJob(job.job_id));
        actions.appendChild(rmBtn);
      }

      card.append(top, sub, actions);
      queueList.appendChild(card);
    }

    function renderQueueUI() {
      const jobs = state.jobs;
      const running = jobs.find((j) => j.status === "running" && !j.done) || null;
      const queued = jobs.filter((j) => j.status === "queued" && !j.done);
      const finished = jobs.filter((j) => j.done);
      state.activeJobId = running ? running.job_id : (queued[0]?.job_id || null);

      if (running) {
        setTopbarState("running", queued.length ? `Rendering · ${queued.length} queued` : "Rendering");
        queueSummary.textContent = queued.length ? `1 active · ${queued.length} queued` : "1 active";
        const pct = (typeof running.progress === "number" && Number.isFinite(running.progress))
          ? Math.min(100, Math.round(running.progress * 100))
          : (running.total > 0 ? Math.min(100, Math.round((running.current / running.total) * 100)) : null);
        document.title = pct != null ? `[${pct}%] Rendering · ${BASE_TITLE}` : `Rendering · ${BASE_TITLE}`;
        if (!state.previewJobId) {
          monitorEmptyTitle.textContent = "Rendering in progress…";
          monitorEmptySub.textContent = "Preview unlocks automatically when export finishes";
        }
      } else if (queued.length) {
        setTopbarState("running", `${queued.length} queued`);
        queueSummary.textContent = `${queued.length} queued`;
        document.title = `${queued.length} queued · ${BASE_TITLE}`;
      } else if (finished.some((j) => j.status === "error") && !finished.some((j) => j.status === "done")) {
        setTopbarState("error", "Failed");
        queueSummary.textContent = `${finished.length} finished`;
        document.title = `! Failed · ${BASE_TITLE}`;
      } else if (finished.some((j) => j.status === "done")) {
        setTopbarState("done", "Complete");
        queueSummary.textContent = `${finished.length} finished`;
        document.title = `✓ Complete · ${BASE_TITLE}`;
      } else {
        setTopbarState("idle", "Ready");
        queueSummary.textContent = "Idle";
        document.title = BASE_TITLE;
        if (!state.previewJobId) {
          monitorEmptyTitle.textContent = "No rendered video yet";
          monitorEmptySub.textContent = "Click Preview on a completed queue job";
        }
      }

      clearFinishedBtn.hidden = finished.length === 0;
      if (running) {
        activeProgressBox.hidden = false;
        applyActiveProgress(running, running.label);
      } else if (queued.length) {
        activeProgressBox.hidden = false;
        applyActiveProgress(queued[0], queued[0].label);
      } else if (finished.length && (finished[finished.length - 1].status === "error")) {
        activeProgressBox.hidden = false;
        applyActiveProgress(finished[finished.length - 1], finished[finished.length - 1].label);
      } else {
        stopActiveTicker();
        activeProgressBox.hidden = true;
        activeProgressBox.dataset.active = "false";
        cancelBtn.hidden = true;
      }

      queueList.innerHTML = "";
      const nonRunningQueued = running ? queued : queued.slice(1);
      const hasOther = nonRunningQueued.length > 0 || finished.length > 0;
      if (!jobs.length) {
        const empty = document.createElement("div");
        empty.className = "queue-empty";
        empty.textContent = "No jobs queued yet. Chapters render one at a time in order.";
        queueList.appendChild(empty);
        return;
      }
      if (!hasOther && running) {
        return;
      }

      if (nonRunningQueued.length > 0) {
        const lbl = document.createElement("div");
        lbl.className = "queue-section-label";
        lbl.textContent = `Up Next (${nonRunningQueued.length})`;
        queueList.appendChild(lbl);
        nonRunningQueued.forEach((job) => appendQueueItemCard(job));
      }
      if (finished.length > 0) {
        const lbl = document.createElement("div");
        lbl.className = "queue-section-label";
        lbl.textContent = `History (${finished.length})`;
        queueList.appendChild(lbl);
        finished.forEach((job) => appendQueueItemCard(job));
      }
    }

    async function openFolderForJob(jobId) {
      await fetch("/api/open-folder", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_id: jobId }),
      }).catch(() => {});
    }

    async function cancelJob(jobId) {
      const target = state.jobs.find((j) => j.job_id === jobId);
      if (target && target.status === "running") {
        const ok = await confirmAction({
          title: "Cancel active render?",
          message: "Stop rendering this video? Completed stages stay saved if checkpoints are enabled.",
          confirmLabel: "Cancel Render",
        });
        if (!ok) return;
      }
      try {
        await fetch(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
        await refreshQueue();
      } catch (err) {
        showToast(err.message || "Could not cancel job.", "error");
      }
    }

    async function retryJob(jobId) {
      try {
        const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/retry`, { method: "POST" });
        const data = await res.json().catch(() => ({}));
        if (res.status === 507 && data.storage) {
          state.storageEstimate = data.storage;
          renderStorageCard(data.storage);
          setActiveStep("export");
        }
        if (!res.ok) throw new Error(data.detail || "Could not retry job.");
        showToast(`Re-queued "${data.label || jobId}" with checkpoints enabled.`, "ok");
        await refreshQueue();
      } catch (err) {
        showToast(err.message || "Could not retry job.", "error");
      }
    }

    async function removeJob(jobId) {
      try {
        const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Could not remove job.");
        }
        if (state.subscribedJobId === jobId) closeStream();
        await refreshQueue();
      } catch (err) {
        showToast(err.message || "Could not remove job.", "error");
      }
    }

    function ensureStreamAttached() {
      const target =
        state.jobs.find((j) => j.status === "running" && !j.done) ||
        state.jobs.find((j) => j.status === "queued" && !j.done) ||
        null;
      if (!target) {
        closeStream();
        return;
      }
      if (state.subscribedJobId === target.job_id && state.eventSource) return;
      closeStream();
      state.subscribedJobId = target.job_id;
      const es = new EventSource(`/api/jobs/${encodeURIComponent(target.job_id)}/events`);
      state.eventSource = es;
      es.onmessage = (msg) => {
        try {
          const evt = JSON.parse(msg.data);
          const idx = state.jobs.findIndex((j) => j.job_id === target.job_id);
          if (idx >= 0) {
            Object.assign(state.jobs[idx], {
              stage: evt.stage,
              message: evt.message,
              current: evt.current,
              total: evt.total,
              chapter_id: evt.chapter_id,
              chapter_index: evt.chapter_index ?? state.jobs[idx].chapter_index,
              chapter_total: evt.chapter_total ?? state.jobs[idx].chapter_total,
              progress: evt.progress !== undefined ? evt.progress : state.jobs[idx].progress,
              elapsed_s: evt.elapsed_s,
              eta_s: evt.eta_s,
              status: evt.status,
              output_path: evt.output_path || state.jobs[idx].output_path,
              error: evt.error,
              done: evt.status === "done" || evt.status === "error" || evt.status === "cancelled",
            });
          }
          renderQueueUI();
          if (evt.status === "done") {
            const doneJob = state.jobs.find((j) => j.job_id === target.job_id);
            if (doneJob && !state.previewJobId) loadPreviewForJob(doneJob);
            if (doneJob) showToast(`Finished: ${doneJob.label}`, "ok");
            closeStream();
            refreshQueue();
            refreshCacheStats();
            scheduleStorageEstimate();
          } else if (evt.status === "error" || evt.status === "cancelled") {
            if (evt.status === "error") showToast(`Failed: ${evt.message || "Error"}`, "error");
            closeStream();
            refreshQueue();
            refreshCacheStats();
            scheduleStorageEstimate();
          }
        } catch {}
      };
      es.onerror = () => {
        if (state.eventSource === es) {
          closeStream();
          setTimeout(refreshQueue, 1200);
        }
      };
    }

    async function refreshQueue() {
      try {
        const res = await fetch("/api/jobs");
        if (!res.ok) return;
        const data = await res.json();
        state.jobs = Array.isArray(data.jobs) ? data.jobs : [];
        renderQueueUI();
        ensureStreamAttached();
      } catch {}
    }

    cancelBtn.addEventListener("click", () => {
      if (state.activeJobId) cancelJob(state.activeJobId);
    });
    clearFinishedBtn.addEventListener("click", async () => {
      await fetch("/api/jobs/clear-finished", { method: "POST" }).catch(() => {});
      await refreshQueue();
    });

    // Submit render job
    el("render-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      if (state.isSubmitting) return;

      const scriptMode = document.querySelector('input[name="script_mode"]:checked')?.value || "prompt";
      const voiceMode = document.querySelector('input[name="voice_mode"]:checked')?.value || "byo";
      const activeAudioPath = voiceMode === "byo" ? state.uploadedAudioPath : null;
      const shared = buildSharedOptions();
      const outVal = el("output-path").value.trim() || null;

      if (state.bulkArchives.length < 2 && !el("source-uri").value.trim()) {
        setActiveStep("chapters");
        el("source-uri").focus();
        showToast("Load chapters first (drop archives or browse a folder).", "error");
        return;
      }

      if ((scriptMode === "upload" || scriptMode === "prompt") && !state.uploadedScriptPath) {
        setActiveStep("script");
        showToast(
          scriptMode === "prompt"
            ? "Paste and validate your AI script JSON before queuing."
            : "Upload a beats.json file before queuing.",
          "error"
        );
        return;
      }

      state.isSubmitting = true;
      setButtonLoading(renderBtn, true, "Queuing…", renderBtnLabel);
      try {
        let toastMsg = "";
        if (state.bulkArchives.length >= 2) {
          const scriptPath = (scriptMode === "upload" || scriptMode === "prompt") ? state.uploadedScriptPath : null;
          const bMode = document.querySelector('input[name="bulk_mode"]:checked')?.value || "separate";
          if (bMode === "combined") {
            const firstStem = state.bulkArchives[0].filename.replace(/\.(cbz|zip)$/i, "");
            const res = await fetch("/api/render", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                ...shared,
                sources: state.bulkArchives.map((a) => a.path),
                source_id: "archive",
                output: outVal,
                label: `${cleanChapterLabel(firstStem)} + ${state.bulkArchives.length - 1} more`,
                script_path: scriptPath,
                audio_path: activeAudioPath,
              }),
            });
            const data = await res.json().catch(() => ({}));
            if (res.status === 507 && data.storage) {
              state.storageEstimate = data.storage;
              renderStorageCard(data.storage);
              setActiveStep("export");
            }
            if (!res.ok) throw new Error(data.detail || `Queue failed (${res.status})`);
            toastMsg = `Queued combined video (${state.bulkArchives.length} chapters).`;
          } else {
            const items = state.bulkArchives.map((arch) => ({
              ...shared,
              source: arch.path,
              source_id: "archive",
              label: cleanChapterLabel(arch.filename),
              script_path: scriptPath,
              audio_path: arch.audio_path || null,
            }));
            const res = await fetch("/api/render/bulk", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ items, output_dir: outVal }),
            });
            const data = await res.json().catch(() => ({}));
            if (res.status === 507 && data.storage) {
              state.storageEstimate = data.storage;
              renderStorageCard(data.storage);
              setActiveStep("export");
            }
            if (!res.ok) throw new Error(data.detail || `Bulk queue failed (${res.status})`);
            toastMsg = `Queued ${(data.jobs || []).length} chapters.`;
          }
        } else {
          const source = el("source-uri").value.trim();
          const range = getSelectedChapterRange();
          const qMode = document.querySelector('input[name="queue_mode"]:checked')?.value || "single";
          const isBulkRange = !el("chapter-range-wrap").hidden && qMode === "bulk" && range.count > 1;
          const basePayload = {
            ...shared,
            source,
            source_id: el("source-type").value || null,
            output: outVal,
            chapter_start: range.chapter_start,
            chapter_end: range.chapter_end,
            script_path: (scriptMode === "upload" || scriptMode === "prompt") ? state.uploadedScriptPath : null,
            audio_path: activeAudioPath,
          };
          if (isBulkRange) {
            const perJob = Math.max(1, parseInt(el("chapters-per-job").value, 10) || 1);
            const res = await fetch("/api/render/bulk", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ base: basePayload, chapters_per_job: perJob }),
            });
            const data = await res.json().catch(() => ({}));
            if (res.status === 507 && data.storage) {
              state.storageEstimate = data.storage;
              renderStorageCard(data.storage);
              setActiveStep("export");
            }
            if (!res.ok) throw new Error(data.detail || `Bulk queue failed (${res.status})`);
            toastMsg = `Queued ${(data.jobs || []).length} jobs.`;
          } else {
            const res = await fetch("/api/render", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(basePayload),
            });
            const data = await res.json().catch(() => ({}));
            if (res.status === 507 && data.storage) {
              state.storageEstimate = data.storage;
              renderStorageCard(data.storage);
              setActiveStep("export");
            }
            if (!res.ok) throw new Error(data.detail || `Queue failed (${res.status})`);
            toastMsg = `Queued "${data.label || shortName(source)}".`;
          }
          state.lastSource = source;
          state.lastSourceId = el("source-type").value || "";
        }

        clearChapterComposer({ focusSource: false });
        clearDraftStorage();
        showToast(toastMsg, "ok");
        await refreshQueue();
        refreshCacheStats();
      } catch (err) {
        showToast(err.message || "Could not queue render.", "error");
      } finally {
        state.isSubmitting = false;
        setButtonLoading(renderBtn, false, null, renderBtnLabel);
        updatePresetSummary();
      }
    });

    // Window-wide smart drag-and-drop overlay
    let globalDragDepth = 0;
    const isFileDrag = (e) => Array.from(e.dataTransfer?.types || []).includes("Files");
    window.addEventListener("dragenter", (e) => {
      if (!isFileDrag(e) || anyDialogOpen()) return;
      globalDragDepth += 1;
      globalDropOverlay.hidden = false;
    });
    window.addEventListener("dragover", (e) => {
      if (!isFileDrag(e)) return;
      e.preventDefault();
    });
    window.addEventListener("dragleave", (e) => {
      if (!isFileDrag(e)) return;
      globalDragDepth = Math.max(0, globalDragDepth - 1);
      if (globalDragDepth === 0) globalDropOverlay.hidden = true;
    });
    window.addEventListener("drop", async (e) => {
      if (!isFileDrag(e)) return;
      globalDragDepth = 0;
      globalDropOverlay.hidden = true;
      // Let specific dropzone handlers own drops directly inside them
      if (e.target?.closest?.("#archive-dropzone, #byo-dropzone")) return;
      e.preventDefault();
      if (anyDialogOpen()) return;

      const files = Array.from(e.dataTransfer?.files || []);
      if (!files.length) return;
      const archives = files.filter((f) => /\.(cbz|zip)$/i.test(f.name));
      const audios = files.filter((f) => /\.(mp3|wav|ogg|flac|m4a)$/i.test(f.name));
      const scripts = files.filter((f) => /\.json$/i.test(f.name));

      if (archives.length) {
        setActiveStep("chapters");
        await handleArchiveFiles(archives);
      } else if (audios.length) {
        setActiveStep("voice");
        await handleByoFiles(audios, { append: state.byoAudioParts.length > 0 });
      } else if (scripts.length) {
        const upRadio = document.querySelector('input[name="script_mode"][value="upload"]');
        if (upRadio) { upRadio.checked = true; syncScriptModePanels(); }
        setActiveStep("script");
        await handleScriptFile(scripts[0]);
      } else {
        showToast("Drop .cbz/.zip archives, audio files, or a .json script.", "error");
      }
    });

    // Save draft on field edits
    el("render-form").addEventListener("input", scheduleDraftSave);
    el("render-form").addEventListener("change", scheduleDraftSave);

    // Boot
    setActiveStep("chapters");
    setStageMode("design");
    syncScriptModePanels();
    syncQueueModeUI();
    syncVoiceModeUI();
    updatePresetSummary();
    syncRecentSourceChip();
    const restoredDraft = restoreDraftIfPresent();
    if (restoredDraft) {
      showToast("Restored your unsaved draft.", "ok", {
        actionLabel: "Reset",
        onAction: () => {
          pushUndoSnapshot("Reset workspace");
          clearChapterComposer({ focusSource: true });
          clearDraftStorage();
        },
      });
    }
    loadSources();
    loadProfiles();
    loadVoices(el("tts-provider").value);
    refreshQueue();
    refreshCacheStats();
  }

  try {
    init();
  } catch (err) {
    console.error(err);
    showBootError(err?.message || String(err));
  }
})();
