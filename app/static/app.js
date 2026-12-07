const $ = (id) => document.getElementById(id);

const fileInput = $("fileInput");
const dropzone = $("dropzone");
const dropzoneEmpty = $("dropzoneEmpty");
const previewBox = $("previewBox");
const previewImg = $("previewImg");
const previewName = $("previewName");
const previewInfo = $("previewInfo");
const seedInput = $("seedInput");
const analyzeBtn = $("analyzeBtn");
const demoBtn = $("demoBtn");
const statusPanel = $("statusPanel");
const statusText = $("statusText");
const spinner = $("spinner");
const progressSteps = $("progressSteps");
const historyBar = $("historyBar");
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
const themeToggle = $("themeToggle");

let selectedFile = null;
let selectedPreset = "hybrid";
let selectedAngle = "0";
let currentData = null;
let currentSteps = [];
let modalIndex = 0;
let progressTimer = null;
const historyRuns = [];

const STEP_META = [
  ["gray", "Ham Görüntü", "Gri tona çevrilmiş giriş görüntüsü.", "Y = 0.299R + 0.587G + 0.114B"],
  ["ground_truth", "Ground Truth", "Sentetik numunenin gerçek çizik maskesi.", "GT (yalnız demo)"],
  ["magnitude", "FFT Genlik Spektrumu", "Düzenli ızgara frekans alanında parlak noktalara dönüşür.", "20·log|FFT(p)|"],
  ["notch_mask", "Gaussian Notch Maskesi", "Tespit edilen periyodik tepeleri bastıran bant-durduran filtre.", "∏ (1 − exp(−d² / 2d₀²))"],
  ["notched", "IFFT (Izgara Temizlendi)", "Ters Cooley–Tukey FFT + yumuşatılmış düzgün bileşen.", "Re(IFFT(F·H)) + G*s"],
  ["homomorphic", "Homomorfik Düzeltme", "Parlama ve vinyet log alanında dengelenir.", "exp(IFFT(FFT(ln I)·H))"],
  ["enhanced", "Çizgi Güçlendirme", "Çok ölçekli Gabor + Sato Hessian füzyonu ve CFAR normalizasyon.", "√(R_gabor · R_sato) / floor"],
  ["mask", "İkili Çizik Maskesi", "Histerezis eşikleme, şekil filtresi ve yerel medyan inceltme.", "low < I ∧ connected(high)"],
  ["overlay", "Sonuç (Bindirme)", "Ham görüntü üzerinde tespit (demo: yeşil=TP, kırmızı=FP, mavi=FN).", "Overlay"],
];

const TIMING_COLORS = {
  fourier: "#38bdf8",
  homomorphic: "#818cf8",
  enhance: "#f59e0b",
  segment: "#34d399",
};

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

$("seedDec").addEventListener("click", () => { seedInput.value = Math.max(0, (parseInt(seedInput.value, 10) || 0) - 1); });
$("seedInc").addEventListener("click", () => { seedInput.value = (parseInt(seedInput.value, 10) || 0) + 1; });
$("seedRand").addEventListener("click", () => { seedInput.value = Math.floor(Math.random() * 9000) + 100; });

// Dosya secimi ve surukle-birak
function setFile(f) {
  selectedFile = f || null;
  if (!f) {
    dropzoneEmpty.classList.remove("hidden");
    previewBox.classList.add("hidden");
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
  analyzeBtn.disabled = false;
}

fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
["dragenter", "dragover"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("dragover"); })
);
["dragleave", "drop"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove("dragover"); })
);
dropzone.addEventListener("drop", (e) => {
  const f = e.dataTransfer?.files?.[0];
  if (f) setFile(f);
});

// Durum & yukleniyor animasyonu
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
}

// Once / Sonra karsilastirma
function updateCompareSlider(val) {
  compareClip.style.clipPath = `inset(0 ${100 - val}% 0 0)`;
  compareHandle.style.left = `${val}%`;
}
compareSlider.addEventListener("input", () => updateCompareSlider(compareSlider.value));

function syncCompareImages() {
  if (!currentData) return;
  const lk = compareLeft.value;
  const rk = compareRight.value;
  compareImgLeft.src = currentData.images[lk];
  compareImgRight.src = currentData.images[rk];
  const lMeta = STEP_META.find(([k]) => k === lk);
  const rMeta = STEP_META.find(([k]) => k === rk);
  compareTagLeft.textContent = lMeta ? lMeta[1] : lk;
  compareTagRight.textContent = rMeta ? rMeta[1] : rk;
}
compareLeft.addEventListener("change", syncCompareImages);
compareRight.addEventListener("change", syncCompareImages);

// Sonuc cizimi
function renderResults(data) {
  currentData = data;
  const d = data.damage || {};
  const m = data.metrics || null;

  const cards = [
    { label: "Hasar Oranı", val: `${d.Damage_Percentage ?? 0}%`, cls: "accent" },
    { label: "Bağımsız Çizik", val: `${d.Independent_Scratch_Count ?? 0}`, cls: "" },
    { label: "Toplam Uzunluk", val: `${d.Total_Scratch_Length_px ?? 0} px`, cls: "" },
    { label: "Ortalama Genişlik", val: `${d.Mean_Scratch_Width_px ?? 0} px`, cls: "" },
  ];
  if (m) {
    cards.push(
      { label: "Tol-F1 (≤2 px)", val: `${m.Tol_F1}`, cls: "good", pct: Math.round(m.Tol_F1 * 100) },
      { label: "IoU (kesin)", val: `${m.IoU}`, cls: "accent", pct: Math.round(m.IoU * 100) },
      { label: "Tol-Precision", val: `${m.Tol_Precision}`, cls: "", pct: Math.round(m.Tol_Precision * 100) },
      { label: "Tol-Recall", val: `${m.Tol_Recall}`, cls: "", pct: Math.round(m.Tol_Recall * 100) }
    );
  }
  metricsGrid.innerHTML = cards
    .map((c) => `
      <div class="metric-card ${c.cls}">
        <div class="metric-label">${c.label}</div>
        <div class="metric-value">${c.val}</div>
        ${c.pct !== undefined ? `<div class="metric-bar"><div style="width:${c.pct}%"></div></div>` : ""}
      </div>`)
    .join("");

  // Sure cubugu
  const timings = data.trace?.timings || {};
  const stages = ["fourier", "homomorphic", "enhance", "segment"].filter((k) => timings[k] !== undefined);
  const sum = stages.reduce((a, k) => a + timings[k], 0) || 1;
  timingBarWrap.innerHTML = `
    <div class="timing-bar">
      ${stages.map((k) => `<div style="width:${(timings[k] / sum) * 100}%;background:${TIMING_COLORS[k]}" title="${k}: ${Math.round(timings[k] * 1000)} ms"></div>`).join("")}
    </div>
    <div class="timing-legend">
      ${stages.map((k) => `<span><i class="t-dot" style="background:${TIMING_COLORS[k]}"></i>${k}: <strong>${Math.round(timings[k] * 1000)} ms</strong></span>`).join("")}
      <span>Toplam: <strong>${Math.round((timings.total || sum) * 1000)} ms</strong></span>
    </div>`;

  // Adimlar galerisi & karsilastirma secenekleri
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
        <p class="step-title">${title}</p>
        <p class="step-desc">${desc}</p>
        <div class="step-formula">${formula}</div>
      </div>`;
    card.querySelector(".step-thumb").addEventListener("click", () => openModal(i));
    stepsGrid.appendChild(card);
  });

  // Sayisal iz
  const tr = data.trace || {};
  const peaksPreview = (tr.peaks || []).slice(0, 24).map(([r, c]) => `(${r},${c})`).join(", ");
  traceContent.innerHTML = `
    <table class="trace-table">
      <tr><th>Parametre / Ara Değer</th><th>Sonuç</th></tr>
      <tr><td>Görüntü boyutu</td><td>${(data.size || []).join(" × ")} px</td></tr>
      <tr><td>Tespit edilen FFT tepe sayısı</td><td>${tr.n_peaks ?? "-"} (notch d0 = ${tr.notch_d0 ?? "-"})</td></tr>
      <tr><td>Otsu / Low / High eşikleri</td><td>${tr.otsu ?? "-"} / ${tr.low_thr ?? "-"} / ${tr.high_thr ?? "-"}</td></tr>
      <tr><td>Şekil filtresi bileşen sayısı</td><td>${tr.n_components_before ?? "-"} → ${tr.n_components_after_shape_filter ?? "-"}</td></tr>
      <tr><td>Yoğunluk inceltme (delta)</td><td>${tr.refine_delta ?? "kapalı"}</td></tr>
    </table>
    <div class="peaks-list"><strong>İlk 24 FFT tepesi (r, c):</strong> ${peaksPreview || "yok"}</div>`;

  resultsSection.classList.remove("hidden");
  resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

// Gecmis
function pushHistory(label, data) {
  historyRuns.unshift({ label, data });
  if (historyRuns.length > 5) historyRuns.pop();
  historyBar.classList.remove("hidden");
  historyList.innerHTML = "";
  historyRuns.forEach((item, idx) => {
    const b = document.createElement("button");
    b.className = `hist-chip${idx === 0 ? " active" : ""}`;
    b.textContent = item.label;
    b.addEventListener("click", () => {
      historyList.querySelectorAll(".hist-chip").forEach((c) => c.classList.remove("active"));
      b.classList.add("active");
      renderResults(item.data);
    });
    historyList.appendChild(b);
  });
}

// API istekleri
async function runRequest(url, formData, label) {
  setBusy(true);
  setStatus(`${label} saf NumPy + açık Cooley–Tukey FFT ile hesaplanıyor...`, { loading: true });
  try {
    const res = await fetch(url, { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `Sunucu hatası (${res.status})`);
    renderResults(data);
    const ms = Math.round((data.trace?.timings?.total || 0) * 1000);
    const tag = data.metrics ? `${label} · F1=${data.metrics.Tol_F1}` : `${label} · ${data.damage.Independent_Scratch_Count} çizik`;
    pushHistory(tag, data);
    setStatus(`Analiz tamamlandı (${ms} ms).`);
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
  runRequest("/api/analyze", fd, selectedFile.name.slice(0, 18));
});

demoBtn.addEventListener("click", () => {
  const seed = seedInput.value || "42";
  const fd = new FormData();
  fd.append("seed", seed);
  fd.append("grid_angle", selectedAngle);
  fd.append("preset", selectedPreset);
  runRequest("/api/demo", fd, `Demo ${selectedAngle}° #${seed}`);
});

// Indirme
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

// Modal & klavye gezinme
function openModal(idx) {
  modalIndex = (idx + currentSteps.length) % currentSteps.length;
  const [key, title, desc, formula] = currentSteps[modalIndex];
  const src = currentData.images[key];
  modalTitle.textContent = `${modalIndex + 1} / ${currentSteps.length} — ${title}`;
  modalImg.src = src;
  modalCaption.textContent = `${desc}  [${formula}]`;
  modalDownload.href = src;
  modalDownload.download = `${key}.png`;
  modal.classList.remove("hidden");
}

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
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  });
}
