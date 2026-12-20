(() => {
  "use strict";

  const REPO_OWNER = "x500x";
  const REPO_NAME = "Snap2Excel-PP";
  const GITHUB_DIRECT_LATEST = `https://github.com/${REPO_OWNER}/${REPO_NAME}/releases/latest/download/`;
  const GITHUB_RELEASE_LATEST_PAGE = `https://github.com/${REPO_OWNER}/${REPO_NAME}/releases/latest`;
  const RAW_BASE = `https://raw.githubusercontent.com/${REPO_OWNER}/${REPO_NAME}/main/assets/`;
  const CF_PROXY_LATEST = "/releases/latest/download/";

  const ASSET_DESCRIPTIONS = {
    "Snap2Excel-PP-win64.zip": "Windows x64 主包（GUI + ONNX Runtime / OpenVINO / DirectML / Vulkan / PDFium）",
    "Snap2Excel-PP-cuda-vlm.zip": "CUDA 12 VLM 扩展包（MinerU Standard / Advanced）",
    "Snap2Excel-PP-cuda-ocr.zip": "CUDA 12 OCR 扩展包（ONNX Runtime CUDA EP）",
    "Snap2Excel-PP-win64-cuda-full.zip": "完整 CUDA 包（主包 + VLM GPU + OCR GPU）",
    "Snap2Excel-PP-win64-cuda-full.7z": "完整 CUDA 包（7z，主包 + VLM GPU + OCR GPU）",
    "update.json": "自动更新清单（版本号、变体清单与 SHA-256）",
  };

  const CUDA_VARIANTS = [
    ["cuda-vlm-btn", "Snap2Excel-PP-cuda-vlm.zip", "CUDA VLM 包"],
    ["cuda-ocr-btn", "Snap2Excel-PP-cuda-ocr.zip", "CUDA OCR 包"],
    ["cuda-full-btn", "Snap2Excel-PP-win64-cuda-full.zip", "完整 CUDA 包"],
  ];

  const DEFAULT_ASSETS = [
    { name: "Snap2Excel-PP-win64.zip", size: 108652352 },
    { name: "Snap2Excel-PP-cuda-vlm.zip", size: 755792349 },
    { name: "Snap2Excel-PP-cuda-ocr.zip", size: 0 },
    { name: "Snap2Excel-PP-win64-cuda-full.zip", size: 0 },
    { name: "update.json", size: 146 },
  ];

  const STAGE_VIEWS = {
    light: {
      src: "assets/screenshot-light.png",
      fallback: `${RAW_BASE}screenshot-light.png`,
      file: "电子流水 PDF · 自动选择",
      caption: "亮色界面（v1.3.4）：默认「自动选择」模式，电子 PDF 秒级直提并在状态栏显示实际命中引擎。",
      alt: "Snap2Excel-PP v1.3.4 亮色界面：默认自动选择模式、中间电子 PDF 预览、右侧类 Excel 表格结果",
    },
    dark: {
      src: "assets/screenshot-dark.png",
      fallback: `${RAW_BASE}screenshot-dark.png`,
      file: "电子流水 PDF · 暗色主题",
      caption: "暗色界面（v1.3.4）：暗色主题默认跟随 Windows 系统，也可在标题栏一键切换。",
      alt: "Snap2Excel-PP v1.3.4 暗色界面：暗色主题下的自动选择模式与表格识别结果",
    },
    cleanup: {
      src: "assets/cleanup-editor.png",
      fallback: `${RAW_BASE}cleanup-editor.png`,
      file: "11_强干扰_遮挡表_01.png · 图像清理",
      caption: "图像清理编辑器：支持去红章（保留章下黑字）、FFT 周期去水印、智能画笔与裁剪旋转。",
      alt: "Snap2Excel-PP 图像清理编辑器：去红章、去水印与画笔工具栏",
    },
    pdf: {
      src: "assets/pdf-workflow.png",
      fallback: `${RAW_BASE}pdf-workflow.png`,
      file: "3 页加密网银回单.pdf · 52×7",
      caption: "多页与加密 PDF：电子版直接读文本层（约 0.1 秒），支持跨页合并与去重表头。",
      alt: "Snap2Excel-PP 多页加密 PDF 识别与跨页合并",
    },
  };
  const STAGE_ORDER = ["light", "dark", "cleanup", "pdf"];

  const state = {
    proxyAvailable: false,
    routeMode: "direct",
    tag: "v1.3.4",
    zipName: "Snap2Excel-PP-win64.zip",
    sha256: "",
    publishedAt: "",
    assets: DEFAULT_ASSETS.map((a) => ({ ...a })),
    activeView: document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light",
  };

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "";
    if (bytes < 1000) return `${bytes} B`;
    if (bytes < 1000 * 1000) return `${(bytes / 1000).toFixed(1)} KB`;
    return `${(bytes / 1000000).toFixed(1)} MB`;
  }

  function formatDate(raw) {
    if (!raw) return "";
    const d = new Date(raw);
    if (Number.isNaN(d.getTime())) return "";
    return d.toLocaleDateString("zh-CN", { year: "numeric", month: "2-digit", day: "2-digit" });
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function normalizeTag(version) {
    if (!version || typeof version !== "string") return "";
    const trimmed = version.trim();
    if (!trimmed) return "";
    return trimmed.startsWith("v") ? trimmed : `v${trimmed}`;
  }

  function getLatestAssetUrl(assetName) {
    const encoded = encodeURIComponent(assetName);
    if (state.proxyAvailable && state.routeMode === "proxy") {
      return `${CF_PROXY_LATEST}${encoded}`;
    }
    return `${GITHUB_DIRECT_LATEST}${encoded}`;
  }

  function getReleasePageUrl() {
    if (state.tag && state.tag !== "latest") {
      return `https://github.com/${REPO_OWNER}/${REPO_NAME}/releases/tag/${encodeURIComponent(state.tag)}`;
    }
    return GITHUB_RELEASE_LATEST_PAGE;
  }

  function attachImageFallback(img, fallbackUrl) {
    if (!img || !fallbackUrl) return;
    img.onerror = () => {
      if (img.dataset.fallbackApplied === fallbackUrl) return;
      img.dataset.fallbackApplied = fallbackUrl;
      img.src = fallbackUrl;
    };
  }

  // Interactive Multi-View Stage
  const previewImg = document.getElementById("hero-preview-img");
  const stageFileLabel = document.getElementById("stage-file-label");
  const stageCaption = document.getElementById("stage-caption");
  const stageButtons = document.querySelectorAll("[data-view]");

  function setStageView(viewKey) {
    const view = STAGE_VIEWS[viewKey] || STAGE_VIEWS.light;
    state.activeView = STAGE_VIEWS[viewKey] ? viewKey : "light";
    stageButtons.forEach((btn) => {
      const active = btn.dataset.view === state.activeView;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    if (previewImg) {
      previewImg.dataset.fallbackApplied = "";
      attachImageFallback(previewImg, view.fallback);
      previewImg.src = view.src;
      previewImg.alt = view.alt;
    }
    if (stageFileLabel) stageFileLabel.textContent = view.file;
    if (stageCaption) stageCaption.textContent = view.caption;
  }

  setStageView(state.activeView);

  stageButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      setStageView(btn.dataset.view);
      btn.scrollIntoView({ behavior: "smooth", inline: "center", block: "nearest" });
    });
  });

  // Touch swipe left / right on product stage for mobile
  const stageFrame = document.querySelector(".stage-frame");
  if (stageFrame) {
    let touchStartX = 0;
    let touchStartY = 0;
    stageFrame.addEventListener(
      "touchstart",
      (e) => {
        if (e.touches.length !== 1) return;
        touchStartX = e.touches[0].clientX;
        touchStartY = e.touches[0].clientY;
      },
      { passive: true }
    );
    stageFrame.addEventListener(
      "touchend",
      (e) => {
        if (!touchStartX || e.changedTouches.length !== 1) return;
        const dx = e.changedTouches[0].clientX - touchStartX;
        const dy = e.changedTouches[0].clientY - touchStartY;
        touchStartX = 0;
        if (Math.abs(dx) < 42 || Math.abs(dx) < Math.abs(dy) * 1.3) return;
        const keys = Object.keys(STAGE_VIEWS);
        const idx = keys.indexOf(state.activeView);
        const nextIdx = dx < 0 ? (idx + 1) % keys.length : (idx - 1 + keys.length) % keys.length;
        setStageView(keys[nextIdx]);
        const activeBtn = document.querySelector(`[data-view="${keys[nextIdx]}"]`);
        if (activeBtn) {
          activeBtn.scrollIntoView({ behavior: "smooth", inline: "center", block: "nearest" });
        }
      },
      { passive: true }
    );
  }

  // Theme Toggle (syncs light/dark stage view if currently on light/dark)
  const themeToggle = document.getElementById("theme-toggle");
  if (themeToggle) {
    themeToggle.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme") || "light";
      const next = current === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try {
        localStorage.setItem("snap2excel-theme", next);
      } catch {
        // Ignore storage errors
      }
      if (state.activeView === "light" || state.activeView === "dark") {
        setStageView(next);
      }
    });
  }

  // Interactive 4-Engine Workbench
  const engineButtons = document.querySelectorAll("[data-engine]");
  engineButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.engine;
      engineButtons.forEach((b) => {
        const active = b.dataset.engine === key;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      document.querySelectorAll(".engine-panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === `engine-${key}`);
      });
    });
  });

  // Workflow Tabs
  const tabButtons = document.querySelectorAll("[data-tab]");
  tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      tabButtons.forEach((b) => {
        const active = b.dataset.tab === target;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      document.querySelectorAll(".tab-panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === `tab-${target}`);
      });
    });
  });

  // Fallback for other media images
  const mergedDemoImg = document.getElementById("merged-demo-img");
  const archImg = document.getElementById("arch-img");
  [mergedDemoImg, archImg].forEach((img) => {
    if (img) attachImageFallback(img, img.dataset.fallback);
  });

  // Lightbox
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxCaption = document.getElementById("lightbox-caption");
  const lightboxClose = document.getElementById("lightbox-close");
  const heroZoomBtn = document.getElementById("hero-zoom-btn");

  function openLightbox(img) {
    if (!lightbox || !lightboxImg || !img) return;
    lightboxImg.src = img.currentSrc || img.src;
    lightboxImg.alt = img.alt || "";
    if (lightboxCaption) lightboxCaption.textContent = img.alt || "";
    lightbox.classList.add("open");
    lightbox.setAttribute("aria-hidden", "false");
  }

  function closeLightbox() {
    if (!lightbox) return;
    lightbox.classList.remove("open");
    lightbox.setAttribute("aria-hidden", "true");
  }

  [previewImg, mergedDemoImg, archImg].forEach((img) => {
    if (img) img.addEventListener("click", () => openLightbox(img));
  });

  if (heroZoomBtn && previewImg) {
    heroZoomBtn.addEventListener("click", () => openLightbox(previewImg));
  }

  if (lightboxClose) lightboxClose.addEventListener("click", closeLightbox);
  if (lightbox) {
    lightbox.addEventListener("click", (e) => {
      if (e.target === lightbox) closeLightbox();
    });
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeLightbox();
      return;
    }
    if (lightbox && lightbox.classList.contains("open")) return;
    if (e.target && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      const idx = STAGE_ORDER.indexOf(state.activeView);
      const nextIdx = (idx + (e.key === "ArrowRight" ? 1 : -1) + STAGE_ORDER.length) % STAGE_ORDER.length;
      setStageView(STAGE_ORDER[nextIdx]);
    }
  });

  // Clipboard helper
  async function copyTextWithFeedback(btn, text, successLabel) {
    if (!btn) return;
    const prev = btn.textContent;
    try {
      await navigator.clipboard.writeText(text);
      btn.textContent = successLabel;
      setTimeout(() => { btn.textContent = prev; }, 1500);
    } catch {
      btn.textContent = "复制失败";
      setTimeout(() => { btn.textContent = prev; }, 1500);
    }
  }

  document.querySelectorAll("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetEl = document.getElementById(btn.dataset.copyTarget);
      if (!targetEl) return;
      copyTextWithFeedback(btn, (targetEl.textContent || "").trim(), "已复制");
    });
  });

  // Render downloads & manifest
  function renderDownloads() {
    const tag = state.tag || "v1.3.4";
    const zipAsset =
      state.assets.find((a) => a.name === state.zipName) ||
      state.assets.find((a) => a.name.toLowerCase().endsWith(".zip")) ||
      DEFAULT_ASSETS[0];
    const zipUrl = getLatestAssetUrl(zipAsset.name);
    const zipSize = formatBytes(zipAsset.size);
    const usingProxy = state.proxyAvailable && state.routeMode === "proxy";

    document.querySelectorAll("[data-latest-tag]").forEach((el) => {
      el.textContent = tag;
    });

    const heroDownloadBtn = document.getElementById("hero-download-btn");
    const heroDownloadLabel = document.getElementById("hero-download-label");
    const heroAssetSize = document.getElementById("hero-asset-size");
    if (heroDownloadBtn) heroDownloadBtn.href = zipUrl;
    if (heroDownloadLabel) heroDownloadLabel.textContent = `下载 Windows x64 便携版 (${tag})`;
    if (heroAssetSize) {
      heroAssetSize.textContent = zipSize ? `${zipAsset.name} (${zipSize})` : zipAsset.name;
    }

    const heroRouteTag = document.getElementById("hero-route-tag");
    const heroRouteText = document.getElementById("hero-route-text");
    if (heroRouteTag) heroRouteTag.classList.toggle("is-proxy", usingProxy);
    if (heroRouteText) {
      heroRouteText.textContent = usingProxy ? "CF 中转" : "GitHub 直连";
    }

    const latestBadge = document.getElementById("latest-version-badge");
    const latestDate = document.getElementById("latest-publish-date");
    const mainDownloadBtn = document.getElementById("main-download-btn");
    const mainDownloadLabel = document.getElementById("main-download-label");
    const latestPageBtn = document.getElementById("latest-release-page-btn");
    const routeStatusText = document.getElementById("route-status-text");
    const routeSwitcher = document.getElementById("route-switcher");
    const manifestRouteHint = document.getElementById("manifest-route-hint");
    const manifestList = document.getElementById("manifest-list");
    const checksumBox = document.getElementById("checksum-box");
    const checksumValue = document.getElementById("checksum-value");

    if (latestBadge) latestBadge.textContent = tag;
    if (latestDate) {
      const formatted = formatDate(state.publishedAt);
      latestDate.textContent = formatted ? `更新于 ${formatted}` : "";
    }
    if (mainDownloadBtn) mainDownloadBtn.href = zipUrl;
    if (mainDownloadLabel) {
      mainDownloadLabel.textContent = zipSize
        ? `下载 ${zipAsset.name} (${zipSize})`
        : `下载 ${zipAsset.name}`;
    }

    for (const [id, assetName, label] of CUDA_VARIANTS) {
      const btn = document.getElementById(id);
      if (!btn) continue;
      const asset =
        state.assets.find((a) => a.name === assetName) ||
        (assetName.endsWith(".zip")
          ? state.assets.find((a) => a.name === assetName.replace(/\.zip$/, ".7z"))
          : null);
      if (asset) {
        btn.href = getLatestAssetUrl(asset.name);
        const size = formatBytes(asset.size);
        btn.textContent = size ? `${label} (${size})` : label;
        btn.style.display = "";
      } else {
        btn.style.display = "none";
      }
    }

    if (latestPageBtn) latestPageBtn.href = getReleasePageUrl();

    if (routeStatusText) {
      routeStatusText.classList.toggle("is-proxy", usingProxy);
      if (usingProxy) {
        routeStatusText.textContent = "Cloudflare Pages 中转 · 支持 Range";
      } else if (state.proxyAvailable) {
        routeStatusText.textContent = "GitHub 直连（已手动切换）";
      } else {
        routeStatusText.textContent = "GitHub Releases 直连";
      }
    }

    if (routeSwitcher) {
      routeSwitcher.classList.toggle("is-hidden", !state.proxyAvailable);
      routeSwitcher.querySelectorAll("button[data-route]").forEach((btn) => {
        const active = btn.dataset.route === state.routeMode;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", String(active));
      });
    }

    if (manifestRouteHint) {
      manifestRouteHint.textContent = usingProxy ? "经本站 /releases/* 中转" : "直连 github.com";
    }

    if (manifestList) {
      manifestList.innerHTML = state.assets
        .map((asset) => {
          const href = getLatestAssetUrl(asset.name);
          const sz = formatBytes(asset.size);
          const desc = ASSET_DESCRIPTIONS[asset.name] || "Release 发布资产";
          return `
            <a class="manifest-row" href="${escapeHtml(href)}">
              <div>
                <span class="manifest-name">${escapeHtml(asset.name)}</span>
                <span class="manifest-desc">${escapeHtml(desc)}</span>
              </div>
              <span class="manifest-size">${escapeHtml(sz || "—")}</span>
              <span class="manifest-dl">下载</span>
            </a>
          `;
        })
        .join("");
    }

    if (checksumBox && checksumValue) {
      const hasSha = typeof state.sha256 === "string" && state.sha256.trim().length > 0;
      checksumBox.classList.toggle("is-hidden", !hasSha);
      if (hasSha) checksumValue.textContent = state.sha256.trim();
    }
  }

  const routeSwitcherEl = document.getElementById("route-switcher");
  if (routeSwitcherEl) {
    routeSwitcherEl.querySelectorAll("button[data-route]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.routeMode = btn.dataset.route === "proxy" ? "proxy" : "direct";
        renderDownloads();
      });
    });
  }

  const copyLatestUrlBtn = document.getElementById("copy-latest-url-btn");
  if (copyLatestUrlBtn) {
    copyLatestUrlBtn.addEventListener("click", () => {
      const url = new URL(getLatestAssetUrl(state.zipName), window.location.href).toString();
      copyTextWithFeedback(copyLatestUrlBtn, url, "已复制链接");
    });
  }

  const copyShaBtn = document.getElementById("copy-sha256-btn");
  if (copyShaBtn) {
    copyShaBtn.addEventListener("click", () => {
      if (!state.sha256) return;
      copyTextWithFeedback(copyShaBtn, state.sha256, "已复制");
    });
  }

  async function initReleases() {
    try {
      const metaResp = await fetch("release-meta.json", { headers: { Accept: "application/json" } });
      if (metaResp.ok) {
        const meta = await metaResp.json();
        const tag = normalizeTag(meta.version);
        if (tag) state.tag = tag;
        if (typeof meta.zip === "string" && meta.zip.trim()) state.zipName = meta.zip.trim();
        if (typeof meta.sha256 === "string") state.sha256 = meta.sha256.trim();
        if (typeof meta.published_at === "string") state.publishedAt = meta.published_at;
        if (Array.isArray(meta.assets) && meta.assets.length > 0) {
          state.assets = meta.assets
            .filter((a) => a && typeof a.name === "string" && a.name)
            .map((a) => ({ name: a.name, size: Number(a.size) || 0 }));
        }
        state.proxyAvailable = meta.proxy === true;
        state.routeMode = state.proxyAvailable ? "proxy" : "direct";
      }
    } catch {
      // Keep embedded defaults; direct GitHub links still work
    }

    renderDownloads();
  }

  renderDownloads();
  initReleases();
})();
