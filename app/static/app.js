const $ = (id) => document.getElementById(id);

const fileInput = $("fileInput");
const dropzone = $("dropzone");
const dropzoneEmpty = $("dropzoneEmpty");
const previewBox = $("previewBox");
const previewImg = $("previewImg");
const previewName = $("previewName");
const previewInfo = $("previewInfo");
const openCropBtn = $("openCropBtn");
const seedInput = $("seedInput");
const analyzeBtn = $("analyzeBtn");
const demoBtn = $("demoBtn");
const statusPanel = $("statusPanel");
const statusText = $("statusText");
const spinner = $("spinner");
const progressSteps = $("progressSteps");
const secHistory = $("secHistory");
const historyList = $("historyList");
const resultsSection = $("resultsSection");
const metricsGrid = $("metricsGrid");
const timingBarWrap = $("timingBarWrap");
const stepsGrid = $("stepsGrid");
const traceContent = $("traceContent");
const compareLeft = $("compareLeft");
const compareRight = $("compareRight");
const compareImgLeft = $("compareImgLeft");
const compareImgRight = $("compareImgRight");
const compareClip = $("compareClip");
const compareHandle = $("compareHandle");
const compareTagLeft = $("compareTagLeft");
const compareTagRight = $("compareTagRight");
const compareSlider = $("compareSlider");
const modal = $("modal");
const modalTitle = $("modalTitle");
const modalImg = $("modalImg");
const modalCaption = $("modalCaption");
const modalDownload = $("modalDownload");
const modalImgPane = $("modalImgPane");
const modalCodePane = $("modalCodePane");
const modalFormula = $("modalFormula");
const modalCode = $("modalCode");
const themeToggle = $("themeToggle");

let selectedFile = null;
let selectedPreset = "hybrid";
let selectedAngle = "0";
let selectedRealGrid = "";
let currentData = null;
let currentSteps = [];
let modalIndex = 0;
let progressTimer = null;
let deferredPwaPrompt = null;
let cameraStream = null;
const sessionCache = new Map();
const HISTORY_KEY = "scratch_fourier_history_v1";

const STEP_META = [
  ["gray", "Ham Görüntü", "Gri tona çevrilmiş giriş görüntüsü.", "Y = 0.299R + 0.587G + 0.114B",
`# src/npimg.py - rgb_to_gray
rgb = img[..., :3].astype(np.float64)
y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]`],
  ["ground_truth", "Ground Truth", "Gerçek insan etiketi (MSD) veya sentetik referans çizik maskesi.", "GT Maskesi",
`# Gercek veri seti: data/real_phone_screen/masks/*.png (Phone_Screen / MSD)
# Sentetik veri seti: src/synthetic.py - kubik Bezier cizik uretimi
pts = (1-t)**3*p0 + 3*(1-t)**2*t*p1 + 3*(1-t)*t**2*p2 + t**3*p3`],
  ["magnitude_peaks", "FFT Spektrumu + Tepeler", "2B Cooley–Tukey FFT genliği; silinen periyodik tepeler halkalarla işaretli.", "X[k] = Σ x[n]·exp(−2πink/N)",
`# src/npfft.py - yinelemeli Cooley-Tukey radix-2 kelebek
u = a[..., 0, :]
t = a[..., 1, :] * np.exp(-2j * np.pi * np.arange(m) / (2 * m))
a = np.concatenate([u + t, u - t], axis=-1)`],
  ["notch_mask", "Gaussian Notch Maskesi", "Tespit edilen periyodik tepeleri ve eşleniklerini bastıran filtre.", "H(u,v) = ∏ (1 − exp(−d² / 2d₀²))",
`# src/fourier_filter.py - create_gaussian_notch_mask
d2 = (vv - pr) ** 2 + (uu - pc) ** 2
mask[r0:r1, c0:c1] *= 1.0 - np.exp(-0.5 * d2 / d0 ** 2)`],
  ["notched", "IFFT (Izgara Temizlendi)", "Ters FFT + yumuşatılmış Moisan düzgün bileşeni.", "Re(IFFT(F·H)) + G_σ * s",
`# src/pipeline.py - _fourier_clean
p, s = periodic_smooth_decomposition(x_float)
s = npimg.gaussian_blur(s, sigma=8.0)
cleaned = np.real(npfft.ifft2(npfft.ifftshift(fshift * notch))) + s`],
  ["homomorphic", "Homomorfik Düzeltme", "Parlama ve vinyet log alanında dengelenir.", "exp(IFFT(FFT(ln I)·H_hp))",
`# src/preprocessor.py - homomorphic_filter
h = (gamma_h - gamma_l) * (1 - np.exp(-c * norm_d_sq)) + gamma_l
img_back = np.real(npfft.ifft2(npfft.fft2(np.log(img + 1)) * h))`],
  ["enhanced", "Çizgi Güçlendirme", "Çok ölçekli Gabor + Sato Hessian füzyonu ve yerel CFAR normalizasyon.", "√(R_gabor · R_sato) / floor",
`# src/npimg.py - sato + src/feature_enhancement.py
l1, _ = hessian_eigenvalues(img, sigma)
R = np.maximum(R, sigma**2 * np.maximum(l1, 0))
out = fused / (gaussian_blur(fused, 32) + 0.5 * fused.mean())`],
  ["mask", "İkili Çizik Maskesi", "Histerezis eşikleme, şekil filtresi ve yerel medyan inceltme.", "low < I ∧ connected(high)",
`# src/npimg.py - hysteresis_threshold + segmenter.py
otsu = npimg.otsu_threshold(enhanced)
mask = npimg.hysteresis_threshold(enhanced, 0.5*otsu, high_k*otsu)
mask = filter_elongated(mask, min_length, min_elongation)`],
  ["overlay", "Sonuç (Bindirme)", "Ham görüntü üzerinde tespitler (demo: yeşil=TP, kırmızı=FP, mavi=FN).", "Overlay RGB",
`# src/visualize.py - error_overlay
rgb[pred & gt] = (0, 220, 0)     # Dogru pozitif (TP)
rgb[pred & ~gt] = (255, 0, 0)    # Yanlis pozitif (FP)
rgb[~pred & gt] = (0, 120, 255)  # Kacirilan (FN)`],
];

const TIMING_COLORS = { fourier: "#38bdf8", homomorphic: "#818cf8", enhance: "#f59e0b", segment: "#34d399" };

// Tema
function initTheme() {
  const saved = localStorage.getItem("theme") || "dark";
  document.documentElement.dataset.theme = saved;
  themeToggle.textContent = saved === "dark" ? "☀️" : "🌙";
}
initTheme();
themeToggle.addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  localStorage.setItem("theme", next);
  themeToggle.textContent = next === "dark" ? "☀️" : "🌙";
});

// Hero vitrin kaydiricisi
$("heroSlider").addEventListener("input", (e) => {
  const v = e.target.value;
  $("heroClip").style.clipPath = `inset(0 ${100 - v}% 0 0)`;
  $("heroHandle").style.left = `${v}%`;
});

// PWA Yukle butonu
window.addEventListener("beforeinstallprompt", (e) => {
  e.preventDefault();
  deferredPwaPrompt = e;
  $("installPwaBtn").classList.remove("hidden");
});
$("installPwaBtn").addEventListener("click", async () => {
  if (!deferredPwaPrompt) return;
  deferredPwaPrompt.prompt();
  await deferredPwaPrompt.userChoice;
  deferredPwaPrompt = null;
  $("installPwaBtn").classList.add("hidden");
});

// Segmented butonlar
$("presetGroup").addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  $("presetGroup").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  selectedPreset = btn.dataset.preset;
});
$("angleGroup").addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  $("angleGroup").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  selectedAngle = btn.dataset.angle;
});
$("realGridGroup")?.addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  $("realGridGroup").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  selectedRealGrid = btn.dataset.rgrid || "";
});

// Gercek veri seti listesini yukle
const realSelect = $("realSelect");
const realDemoBtn = $("realDemoBtn");
async function loadRealSamples() {
  if (!realSelect) return;
  try {
    const res = await fetch("/api/real_samples");
    if (!res.ok) return;
    const data = await res.json();
    if (data.available === false || !(data.items || []).length) {
      realSelect.innerHTML = `<option value="">Veri seti indirilmedi (python scripts/download_real_dataset.py)</option>`;
      if (realDemoBtn) realDemoBtn.disabled = true;
      return;
    }
    realSelect.innerHTML = (data.items || []).map((it) => {
      const desc = it.defect_class === "scratch"
        ? `Gerçek ekran çiziği (${it.gt_pixels} px GT)`
        : "Kusursuz gerçek ekran bloğu (PASS testi)";
      return `<option value="${it.id}">${it.id} — ${desc}</option>`;
    }).join("");
  } catch {
    // cevrimdisi yedek secenek korunur
  }
}
loadRealSamples();

$("seedDec").addEventListener("click", () => { seedInput.value = Math.max(0, (parseInt(seedInput.value, 10) || 0) - 1); });
$("seedInc").addEventListener("click", () => { seedInput.value = (parseInt(seedInput.value, 10) || 0) + 1; });
$("seedRand").addEventListener("click", () => { seedInput.value = Math.floor(Math.random() * 9000) + 100; });

// Gelismis parametre kaydiricilari
const paramD0 = $("paramD0"), paramHighK = $("paramHighK"), paramMinLen = $("paramMinLen"), paramKSigma = $("paramKSigma");
function syncParamLabels() {
  $("valD0").textContent = Number(paramD0.value).toFixed(1);
  $("valHighK").textContent = Number(paramHighK.value).toFixed(1);
  $("valMinLen").textContent = paramMinLen.value;
  $("valKSigma").textContent = Number(paramKSigma.value).toFixed(1);
}
[paramD0, paramHighK, paramMinLen, paramKSigma].forEach((el) => el.addEventListener("input", syncParamLabels));
$("resetParamsBtn").addEventListener("click", () => {
  paramD0.value = "4.0"; paramHighK.value = "1.4"; paramMinLen.value = "15"; paramKSigma.value = "4.0";
  syncParamLabels();
});

function appendParams(fd) {
  if (selectedPreset !== "legacy") {
    fd.append("notch_d0", paramD0.value);
    fd.append("high_k", paramHighK.value);
    fd.append("min_length", paramMinLen.value);
    fd.append("peak_k_sigma", paramKSigma.value);
  }
}

// Hazir senaryo butonlari (gercek + sentetik)
document.querySelectorAll(".scenario-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const realId = btn.dataset.realId;
    if (realId) {
      const rgrid = btn.dataset.realGrid || "";
      if (realSelect) realSelect.value = realId;
      selectedRealGrid = rgrid;
      $("realGridGroup")?.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", (b.dataset.rgrid || "") === rgrid));
      const fd = new FormData();
      fd.append("sample_id", realId);
      fd.append("preset", selectedPreset);
      if (rgrid !== "") fd.append("grid_angle", rgrid);
      appendParams(fd);
      runRequest("/api/real_demo", fd, btn.querySelector("strong").textContent.trim());
      return;
    }
    const seed = btn.dataset.seed;
    const angle = btn.dataset.angle;
    const noise = btn.dataset.noise;
    seedInput.value = seed;
    selectedAngle = angle;
    $("angleGroup").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.angle === angle));
    const fd = new FormData();
    fd.append("seed", seed);
    fd.append("grid_angle", angle);
    fd.append("preset", selectedPreset);
    if (noise) fd.append("noise_sigma", noise);
    appendParams(fd);
    runRequest("/api/demo", fd, btn.querySelector("strong").textContent.trim());
  });
});

// Dosya secimi & surukle-birak
function setFile(f) {
  selectedFile = f || null;
  if (!f) {
    dropzoneEmpty.classList.remove("hidden");
    previewBox.classList.add("hidden");
    openCropBtn.classList.add("hidden");
    analyzeBtn.disabled = true;
    return;
  }
  const url = URL.createObjectURL(f);
  previewImg.src = url;
  previewName.textContent = f.name;
  previewInfo.textContent = `${(f.size / 1024).toFixed(0)} KB`;
  previewImg.onload = () => {
    previewInfo.textContent = `${previewImg.naturalWidth} × ${previewImg.naturalHeight} px · ${(f.size / 1024).toFixed(0)} KB`;
  };
  dropzoneEmpty.classList.add("hidden");
  previewBox.classList.remove("hidden");
  openCropBtn.classList.remove("hidden");
  analyzeBtn.disabled = false;
}

fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
["dragenter", "dragover"].forEach((ev) => dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("dragover"); }));
["dragleave", "drop"].forEach((ev) => dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove("dragover"); }));
dropzone.addEventListener("drop", (e) => { const f = e.dataTransfer?.files?.[0]; if (f) setFile(f); });

// Canli Kamera Vizoru
const cameraModal = $("cameraModal"), cameraVideo = $("cameraVideo");
function closeCamera() {
  cameraModal.classList.add("hidden");
  if (cameraStream) { cameraStream.getTracks().forEach((t) => t.stop()); cameraStream = null; }
}
$("openCameraBtn").addEventListener("click", async () => {
  if (!navigator.mediaDevices?.getUserMedia) { fileInput.click(); return; }
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: "environment" } }, audio: false });
    cameraVideo.srcObject = cameraStream;
    cameraModal.classList.remove("hidden");
  } catch {
    fileInput.click();
  }
});
$("cameraClose").addEventListener("click", closeCamera);
$("cameraCapture").addEventListener("click", () => {
  const c = document.createElement("canvas");
  c.width = cameraVideo.videoWidth; c.height = cameraVideo.videoHeight;
  c.getContext("2d").drawImage(cameraVideo, 0, 0);
  c.toBlob((blob) => {
    if (blob) setFile(new File([blob], "kamera_ekran.jpg", { type: "image/jpeg" }));
    closeCamera();
  }, "image/jpeg", 0.92);
});

// Kirpma (ROI) Modali
const cropModal = $("cropModal"), cropCanvas = $("cropCanvas"), cropCtx = cropCanvas.getContext("2d");
let cropImg = null, cropRect = null, cropDrag = null;

function drawCrop() {
  if (!cropImg) return;
  cropCtx.clearRect(0, 0, cropCanvas.width, cropCanvas.height);
  cropCtx.drawImage(cropImg, 0, 0, cropCanvas.width, cropCanvas.height);
  if (cropRect && cropRect.w > 4 && cropRect.h > 4) {
    cropCtx.fillStyle = "rgba(2, 6, 23, 0.55)";
    cropCtx.fillRect(0, 0, cropCanvas.width, cropCanvas.height);
    cropCtx.drawImage(cropImg,
      cropRect.x * (cropImg.naturalWidth / cropCanvas.width),
      cropRect.y * (cropImg.naturalHeight / cropCanvas.height),
      cropRect.w * (cropImg.naturalWidth / cropCanvas.width),
      cropRect.h * (cropImg.naturalHeight / cropCanvas.height),
      cropRect.x, cropRect.y, cropRect.w, cropRect.h);
    cropCtx.strokeStyle = "#38bdf8";
    cropCtx.lineWidth = 2;
    cropCtx.strokeRect(cropRect.x, cropRect.y, cropRect.w, cropRect.h);
  }
}

openCropBtn.addEventListener("click", () => {
  if (!selectedFile) return;
  cropImg = new Image();
  cropImg.onload = () => {
    const scale = Math.min(720 / cropImg.naturalWidth, 480 / cropImg.naturalHeight, 1);
    cropCanvas.width = Math.round(cropImg.naturalWidth * scale);
    cropCanvas.height = Math.round(cropImg.naturalHeight * scale);
    cropRect = null;
    drawCrop();
    cropModal.classList.remove("hidden");
  };
  cropImg.src = URL.createObjectURL(selectedFile);
});

function canvasPoint(e) {
  const r = cropCanvas.getBoundingClientRect();
  const pt = e.touches ? e.touches[0] : e;
  return { x: (pt.clientX - r.left) * (cropCanvas.width / r.width), y: (pt.clientY - r.top) * (cropCanvas.height / r.height) };
}
cropCanvas.addEventListener("pointerdown", (e) => { cropDrag = canvasPoint(e); cropCanvas.setPointerCapture(e.pointerId); });
cropCanvas.addEventListener("pointermove", (e) => {
  if (!cropDrag) return;
  const p = canvasPoint(e);
  cropRect = { x: Math.min(cropDrag.x, p.x), y: Math.min(cropDrag.y, p.y), w: Math.abs(p.x - cropDrag.x), h: Math.abs(p.y - cropDrag.y) };
  drawCrop();
});
cropCanvas.addEventListener("pointerup", () => { cropDrag = null; });
$("cropReset").addEventListener("click", () => { cropRect = null; drawCrop(); });
$("cropClose").addEventListener("click", () => cropModal.classList.add("hidden"));
$("cropApply").addEventListener("click", () => {
  if (!cropImg || !cropRect || cropRect.w < 10 || cropRect.h < 10) { cropModal.classList.add("hidden"); return; }
  const sx = cropImg.naturalWidth / cropCanvas.width, sy = cropImg.naturalHeight / cropCanvas.height;
  const out = document.createElement("canvas");
  out.width = Math.round(cropRect.w * sx); out.height = Math.round(cropRect.h * sy);
  out.getContext("2d").drawImage(cropImg, cropRect.x * sx, cropRect.y * sy, out.width, out.height, 0, 0, out.width, out.height);
  out.toBlob((blob) => {
    if (blob) setFile(new File([blob], "kirpilmis_ekran.jpg", { type: "image/jpeg" }));
    cropModal.classList.add("hidden");
  }, "image/jpeg", 0.94);
});

// Mobil QR Modali
async function openQrModal() {
  $("qrModal").classList.remove("hidden");
  const qrImg = $("qrImg");
  qrImg.classList.remove("hidden");
  qrImg.onerror = () => qrImg.classList.add("hidden");
  try {
    const res = await fetch("/api/network");
    const info = await res.json();
    $("qrUrl").textContent = info.url;
    qrImg.src = `https://api.qrserver.com/v1/create-qr-code/?size=200x200&data=${encodeURIComponent(info.url)}`;
  } catch {
    $("qrUrl").textContent = window.location.origin;
    qrImg.classList.add("hidden");
  }
}
$("qrBtn").addEventListener("click", openQrModal);
$("mnavQr").addEventListener("click", openQrModal);
$("qrClose").addEventListener("click", () => $("qrModal").classList.add("hidden"));
$("qrCopy").addEventListener("click", () => {
  navigator.clipboard?.writeText($("qrUrl").textContent);
  $("qrCopy").textContent = "Kopyalandı ✓";
  setTimeout(() => { $("qrCopy").textContent = "Kopyala"; }, 1600);
});

// Mobil alt gezinme
document.querySelectorAll(".mnav-btn[data-target]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".mnav-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const target = $(btn.dataset.target);
    if (target) { target.classList.remove("hidden"); target.scrollIntoView({ behavior: "smooth" }); }
  });
});

// Durum & yukleniyor
function setStatus(msg, { loading = false, error = false } = {}) {
  statusPanel.classList.remove("hidden");
  statusPanel.classList.toggle("error", error);
  statusText.textContent = msg;
  spinner.classList.toggle("hidden", !loading);
  progressSteps.classList.toggle("hidden", !loading);
  if (progressTimer) { clearInterval(progressTimer); progressTimer = null; }
  if (loading) {
    const items = [...progressSteps.querySelectorAll(".ps")];
    let idx = 0;
    items.forEach((el, i) => el.classList.toggle("active", i === 0));
    progressTimer = setInterval(() => {
      idx = (idx + 1) % items.length;
      items.forEach((el, i) => el.classList.toggle("active", i <= idx));
    }, 650);
  }
}
function setBusy(busy) {
  analyzeBtn.disabled = busy || !selectedFile;
  demoBtn.disabled = busy;
  if (realDemoBtn) realDemoBtn.disabled = busy;
}

// Once / Sonra karsilastirma
function updateCompareSlider(val) {
  compareClip.style.clipPath = `inset(0 ${100 - val}% 0 0)`;
  compareHandle.style.left = `${val}%`;
}
compareSlider.addEventListener("input", () => updateCompareSlider(compareSlider.value));
function syncCompareImages() {
  if (!currentData) return;
  const lk = compareLeft.value, rk = compareRight.value;
  compareImgLeft.src = currentData.images[lk];
  compareImgRight.src = currentData.images[rk];
  const lMeta = STEP_META.find(([k]) => k === lk), rMeta = STEP_META.find(([k]) => k === rk);
  compareTagLeft.textContent = lMeta ? lMeta[1] : lk;
  compareTagRight.textContent = rMeta ? rMeta[1] : rk;
}
compareLeft.addEventListener("change", syncCompareImages);
compareRight.addEventListener("change", syncCompareImages);

// Sonuc cizimi
function renderResults(data, label = "") {
  currentData = data;
  const d = data.damage || {};
  const m = data.metrics || null;
  const q = data.quality || null;
  const qBanner = $("qualityBanner");
  if (q && qBanner) {
    qBanner.className = `quality-banner ${q.status}`;
    qBanner.innerHTML = `<strong>[${q.status}] ${q.label}</strong><span>${q.reason}</span>`;
  } else if (qBanner) {
    qBanner.classList.add("hidden");
  }
  $("printMeta").textContent = `${label || "Analiz"} · Tarih: ${new Date().toLocaleString("tr-TR")} · Boyut: ${(data.size || []).join("×")} px · Yöntem: ${selectedPreset}`;

  const cards = [
    { label: "Hasar Oranı", val: `${d.Damage_Percentage ?? 0}%`, cls: "accent" },
    { label: "Bağımsız Çizik", val: `${d.Independent_Scratch_Count ?? 0}`, cls: "" },
    { label: "Toplam Uzunluk", val: `${d.Total_Scratch_Length_px ?? 0} px`, cls: "" },
    { label: "Ortalama Genişlik", val: `${d.Mean_Scratch_Width_px ?? 0} px`, cls: "" },
  ];
  if (m) {
    if (m.Tol_F1_5px !== undefined) {
      cards.push(
        { label: "Tol-F1 (≤5 px, Shi)", val: `${m.Tol_F1_5px}`, cls: "good", pct: Math.round(m.Tol_F1_5px * 100) },
        { label: "Tol-F1 (≤2 px)", val: `${m.Tol_F1}`, cls: "good", pct: Math.round(m.Tol_F1 * 100) },
        { label: "IoU (kesin)", val: `${m.IoU}`, cls: "accent", pct: Math.round(m.IoU * 100) },
        { label: "Tol-Recall (5 px)", val: `${m.Tol_Recall_5px}`, cls: "", pct: Math.round(m.Tol_Recall_5px * 100) }
      );
    } else {
      cards.push(
        { label: "Tol-F1 (≤2 px)", val: `${m.Tol_F1}`, cls: "good", pct: Math.round(m.Tol_F1 * 100) },
        { label: "IoU (kesin)", val: `${m.IoU}`, cls: "accent", pct: Math.round(m.IoU * 100) },
        { label: "Tol-Precision", val: `${m.Tol_Precision}`, cls: "", pct: Math.round(m.Tol_Precision * 100) },
        { label: "Tol-Recall", val: `${m.Tol_Recall}`, cls: "", pct: Math.round(m.Tol_Recall * 100) }
      );
    }
  }
  metricsGrid.innerHTML = cards
    .map((c) => `
      <div class="metric-card ${c.cls}">
        <div class="metric-label">${c.label}</div>
        <div class="metric-value">${c.val}</div>
        ${c.pct !== undefined ? `<div class="metric-bar"><div style="width:${c.pct}%"></div></div>` : ""}
      </div>`).join("");

  const timings = data.trace?.timings || {};
  const stages = ["fourier", "homomorphic", "enhance", "segment"].filter((k) => timings[k] !== undefined);
  const sum = stages.reduce((a, k) => a + timings[k], 0) || 1;
  timingBarWrap.innerHTML = `
    <div class="timing-bar">
      ${stages.map((k) => `<div style="width:${(timings[k] / sum) * 100}%;background:${TIMING_COLORS[k]}"></div>`).join("")}
    </div>
    <div class="timing-legend">
      ${stages.map((k) => `<span><i class="t-dot" style="background:${TIMING_COLORS[k]}"></i>${k}: <strong>${Math.round(timings[k] * 1000)} ms</strong></span>`).join("")}
      <span>Toplam: <strong>${Math.round((timings.total || sum) * 1000)} ms</strong></span>
    </div>`;

  currentSteps = STEP_META.filter(([key]) => Boolean(data.images?.[key]));
  compareLeft.innerHTML = currentSteps.map(([k, title]) => `<option value="${k}">${title}</option>`).join("");
  compareRight.innerHTML = compareLeft.innerHTML;
  compareLeft.value = "gray";
  compareRight.value = "overlay";
  compareSlider.value = "50";
  updateCompareSlider(50);
  syncCompareImages();

  stepsGrid.innerHTML = "";
  currentSteps.forEach(([key, title, desc, formula], i) => {
    const src = data.images[key];
    const card = document.createElement("div");
    card.className = "step-card";
    card.innerHTML = `
      <div class="step-thumb">
        <span class="step-num">${String(i + 1).padStart(2, "0")}</span>
        <img src="${src}" alt="${title}" loading="lazy" />
      </div>
      <div class="step-body">
        <div class="step-top-row">
          <p class="step-title">${title}</p>
          <button type="button" class="code-pill no-print">&lt;/&gt; Kod</button>
        </div>
        <p class="step-desc">${desc}</p>
        <div class="step-formula">${formula}</div>
      </div>`;
    card.querySelector(".step-thumb").addEventListener("click", () => openModal(i, "img"));
    card.querySelector(".code-pill").addEventListener("click", () => openModal(i, "code"));
    stepsGrid.appendChild(card);
  });

  const tr = data.trace || {};
  const peaksPreview = (tr.peaks || []).slice(0, 24).map(([r, c]) => `(${r},${c})`).join(", ");
  traceContent.innerHTML = `
    <table class="trace-table">
      <tr><th>Parametre / Ara Değer</th><th>Sonuç</th></tr>
      <tr><td>Görüntü boyutu / Kutupluluk</td><td>${(data.size || []).join(" × ")} px · ${tr.polarity_used === "bright" ? "Parlak çizik (karanlık alan)" : "Koyu çizik (aydınlık alan)"}</td></tr>
      <tr><td>Tespit edilen FFT tepe sayısı</td><td>${tr.n_peaks ?? "-"} (notch d0 = ${tr.notch_d0 ?? "-"})</td></tr>
      <tr><td>Otsu / Low / High eşikleri</td><td>${tr.otsu ?? "-"} / ${tr.low_thr ?? "-"} / ${tr.high_thr ?? "-"}</td></tr>
      <tr><td>Şekil filtresi bileşen sayısı</td><td>${tr.n_components_before ?? "-"} → ${tr.n_components_after_shape_filter ?? "-"}</td></tr>
      <tr><td>Kanıt kontrastı / Gürültü σ̂</td><td>${tr.evidence_contrast ?? "-"} gri seviye · σ̂ = ${tr.noise_sigma_est ?? "-"}</td></tr>
    </table>
    <div class="peaks-list"><strong>İlk 24 FFT tepesi (r, c):</strong> ${peaksPreview || "yok"}</div>`;

  resultsSection.classList.remove("hidden");
  resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

// Kalici gecmis (localStorage)
function loadHistory() {
  try { return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]"); } catch { return []; }
}
function renderHistory() {
  const list = loadHistory();
  if (!list.length) { secHistory.classList.add("hidden"); return; }
  secHistory.classList.remove("hidden");
  historyList.innerHTML = "";
  list.forEach((item) => {
    const b = document.createElement("button");
    b.className = "hist-item";
    b.innerHTML = `
      <img src="${item.thumb || "/icons/icon-192.png"}" alt="" />
      <div class="hist-info">
        <strong>${item.label}</strong>
        <span>${item.summary} &middot; ${item.time}</span>
      </div>`;
    b.addEventListener("click", () => {
      const cached = sessionCache.get(item.id);
      if (cached) renderResults(cached, item.label);
      else setStatus(`${item.label} (${item.summary}) — görselleri görmek için tekrar analiz et.`);
    });
    historyList.appendChild(b);
  });
}
function saveHistory(label, data) {
  const id = String(Date.now());
  sessionCache.set(id, data);
  const summary = data.metrics ? `Tol-F1 ${data.metrics.Tol_F1}` : `${data.damage.Independent_Scratch_Count} çizik (${data.damage.Damage_Percentage}%)`;
  const list = loadHistory();
  // Kucuk onizleme uret (localStorage kotasini asmamak icin 64px)
  const img = new Image();
  img.onload = () => {
    const c = document.createElement("canvas"); c.width = 64; c.height = 64;
    c.getContext("2d").drawImage(img, 0, 0, 64, 64);
    const thumb = c.toDataURL("image/jpeg", 0.6);
    list.unshift({ id, label, summary, time: new Date().toLocaleTimeString("tr-TR", { hour: "2-digit", minute: "2-digit" }), thumb });
    localStorage.setItem(HISTORY_KEY, JSON.stringify(list.slice(0, 8)));
    renderHistory();
  };
  img.src = data.images.overlay;
}
$("clearHistoryBtn").addEventListener("click", () => { localStorage.removeItem(HISTORY_KEY); sessionCache.clear(); renderHistory(); });
renderHistory();

// API istekleri
async function runRequest(url, formData, label) {
  setBusy(true);
  setStatus(`${label} saf NumPy + açık Cooley–Tukey FFT ile hesaplanıyor...`, { loading: true });
  try {
    const res = await fetch(url, { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `Sunucu hatası (${res.status})`);
    renderResults(data, label);
    saveHistory(label, data);
    setStatus(`Analiz tamamlandı (${Math.round((data.trace?.timings?.total || 0) * 1000)} ms).`);
  } catch (err) {
    setStatus(`Hata: ${err.message}`, { error: true });
  } finally {
    setBusy(false);
  }
}

analyzeBtn.addEventListener("click", () => {
  if (!selectedFile) return;
  const fd = new FormData();
  fd.append("file", selectedFile);
  fd.append("preset", selectedPreset);
  appendParams(fd);
  runRequest("/api/analyze", fd, selectedFile.name.slice(0, 20));
});

demoBtn.addEventListener("click", () => {
  const seed = seedInput.value || "42";
  const fd = new FormData();
  fd.append("seed", seed);
  fd.append("grid_angle", selectedAngle);
  fd.append("preset", selectedPreset);
  appendParams(fd);
  runRequest("/api/demo", fd, `Sentetik ${selectedAngle}° #${seed}`);
});

realDemoBtn?.addEventListener("click", () => {
  const sid = realSelect?.value || "real_11_11842";
  const fd = new FormData();
  fd.append("sample_id", sid);
  fd.append("preset", selectedPreset);
  if (selectedRealGrid !== "") fd.append("grid_angle", selectedRealGrid);
  appendParams(fd);
  const tag = selectedRealGrid !== "" ? `Gerçek ${sid} (+${selectedRealGrid}°)` : `Gerçek ${sid}`;
  runRequest("/api/real_demo", fd, tag);
});

// Indirme & Yazdirma
$("printReportBtn").addEventListener("click", () => window.print());
$("downloadOverlayBtn").addEventListener("click", () => {
  if (!currentData?.images?.overlay) return;
  const a = document.createElement("a");
  a.href = currentData.images.overlay;
  a.download = "cizik_analizi_sonuc.png";
  a.click();
});
$("downloadJsonBtn").addEventListener("click", () => {
  if (!currentData) return;
  const clean = { size: currentData.size, damage: currentData.damage, metrics: currentData.metrics, trace: currentData.trace };
  const blob = new Blob([JSON.stringify(clean, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "cizik_analizi_rapor.json";
  a.click();
});

// Adim Modali (Gorsel & Kod sekmeleri)
function setModalTab(tab) {
  const isCode = tab === "code";
  modalImgPane.classList.toggle("hidden", isCode);
  modalCodePane.classList.toggle("hidden", !isCode);
}
function openModal(idx, tab = "img") {
  modalIndex = (idx + currentSteps.length) % currentSteps.length;
  const [key, title, desc, formula, code] = currentSteps[modalIndex];
  const src = currentData.images[key];
  modalTitle.textContent = `${modalIndex + 1} / ${currentSteps.length} — ${title}`;
  modalImg.src = src;
  modalCaption.textContent = `${desc}  [${formula}]`;
  modalFormula.textContent = `Formül: ${formula}`;
  modalCode.textContent = code;
  modalDownload.href = src;
  modalDownload.download = `${key}.png`;
  setModalTab(tab);
  modal.classList.remove("hidden");
}
$("modalTabImg").addEventListener("click", () => setModalTab("img"));
$("modalTabCode").addEventListener("click", () => setModalTab("code"));
$("modalPrev").addEventListener("click", () => openModal(modalIndex - 1));
$("modalNext").addEventListener("click", () => openModal(modalIndex + 1));
$("modalClose").addEventListener("click", () => modal.classList.add("hidden"));
modal.addEventListener("click", (e) => { if (e.target === modal) modal.classList.add("hidden"); });
document.addEventListener("keydown", (e) => {
  if (modal.classList.contains("hidden")) return;
  if (e.key === "Escape") modal.classList.add("hidden");
  if (e.key === "ArrowLeft") openModal(modalIndex - 1);
  if (e.key === "ArrowRight") openModal(modalIndex + 1);
});

if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => { navigator.serviceWorker.register("/sw.js").catch(() => {}); });
}


// Toplu Analiz (Batch)
let batchFiles = [];
let lastBatchData = null;
const batchInput = $("batchInput"), batchCount = $("batchCount"), batchRunBtn = $("batchRunBtn");
const batchSection = $("batchSection"), batchSummary = $("batchSummary"), batchTableBody = $("batchTableBody");

batchInput.addEventListener("change", () => {
  batchFiles = Array.from(batchInput.files || []);
  batchCount.textContent = batchFiles.length ? `${batchFiles.length} dosya seçildi` : "Seçili dosya yok";
  batchRunBtn.disabled = batchFiles.length === 0;
});

batchRunBtn.addEventListener("click", async () => {
  if (!batchFiles.length) return;
  batchRunBtn.disabled = true;
  setStatus(`${batchFiles.length} fotoğraf toplu analiz ediliyor...`, { loading: true });
  try {
    const fd = new FormData();
    batchFiles.forEach((f) => fd.append("files", f));
    fd.append("preset", selectedPreset);
    appendParams(fd);
    const res = await fetch("/api/batch", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `Sunucu hatası (${res.status})`);
    lastBatchData = data;
    const s = data.summary || {};
    batchSummary.innerHTML = `
      <span class="quality-pill PASS">PASS: ${s.PASS || 0}</span>
      <span class="quality-pill WARN">WARN: ${s.WARN || 0}</span>
      <span class="quality-pill FAIL">FAIL: ${s.FAIL || 0}</span>
      ${s.ERROR ? `<span class="badge">Hata: ${s.ERROR}</span>` : ""}`;
    batchTableBody.innerHTML = (data.items || []).map((it) => {
      if (it.error) {
        return `<tr><td>-</td><td>${it.filename}</td><td colspan="5">${it.error}</td></tr>`;
      }
      const q = it.quality, d = it.damage;
      return `<tr>
        <td><img class="batch-thumb" src="${it.thumb}" alt="" /></td>
        <td><strong>${it.filename}</strong></td>
        <td><span class="quality-pill ${q.status}">${q.status} · ${q.label}</span></td>
        <td>${d.Damage_Percentage}%</td>
        <td>${d.Independent_Scratch_Count}</td>
        <td>${d.Total_Scratch_Length_px} px</td>
        <td>${it.time_ms} ms</td>
      </tr>`;
    }).join("");
    batchSection.classList.remove("hidden");
    batchSection.scrollIntoView({ behavior: "smooth", block: "start" });
    setStatus(`Toplu analiz tamamlandı (${data.total} dosya).`);
  } catch (err) {
    setStatus(`Toplu analiz hatası: ${err.message}`, { error: true });
  } finally {
    batchRunBtn.disabled = batchFiles.length === 0;
  }
});

$("closeBatchBtn").addEventListener("click", () => batchSection.classList.add("hidden"));
$("downloadBatchCsvBtn").addEventListener("click", () => {
  if (!lastBatchData?.items?.length) return;
  const header = ["filename", "status", "label", "damage_pct", "scratch_count", "length_px", "width_px", "time_ms"];
  const rows = lastBatchData.items.map((it) =>
    it.error
      ? [it.filename, "ERROR", it.error, "", "", "", "", ""]
      : [it.filename, it.quality.status, it.quality.label, it.damage.Damage_Percentage,
         it.damage.Independent_Scratch_Count, it.damage.Total_Scratch_Length_px,
         it.damage.Mean_Scratch_Width_px, it.time_ms]
  );
  const csv = [header, ...rows].map((r) => r.map((v) => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "toplu_muayene_raporu.csv";
  a.click();
});
