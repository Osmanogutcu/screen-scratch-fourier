const fileInput = document.getElementById("fileInput");
const presetSelect = document.getElementById("presetSelect");
const angleSelect = document.getElementById("angleSelect");
const seedInput = document.getElementById("seedInput");
const analyzeBtn = document.getElementById("analyzeBtn");
const demoBtn = document.getElementById("demoBtn");
const previewBox = document.getElementById("previewBox");
const previewImg = document.getElementById("previewImg");
const previewName = document.getElementById("previewName");
const statusBar = document.getElementById("statusBar");
const resultsSection = document.getElementById("resultsSection");
const metricsGrid = document.getElementById("metricsGrid");
const stepsGrid = document.getElementById("stepsGrid");
const traceContent = document.getElementById("traceContent");
const modal = document.getElementById("modal");
const modalImg = document.getElementById("modalImg");
const modalCaption = document.getElementById("modalCaption");
const modalClose = document.getElementById("modalClose");

let selectedFile = null;

const STEP_META = [
  ["gray", "1. Ham Görüntü", "Gri tona çevrilmiş ve boyutlandırılmış giriş görüntüsü."],
  ["ground_truth", "2. Ground Truth", "Sentetik numunenin gerçek çizik maskesi (yalnız demo modunda)."],
  ["magnitude", "FFT Genlik Spektrumu", "2B Fourier dönüşümünün log-genliği; düzenli ızgara parlak noktalar oluşturur."],
  ["notch_mask", "Gaussian Notch Maskesi", "Otomatik bulunan periyodik ızgara/moiré tepelerinin bastırıldığı frekans maskesi."],
  ["notched", "IFFT (Izgara Temizlendi)", "Notch sonrası ters Fourier dönüşümü; ızgara silinirken çizikler korunur."],
  ["homomorphic", "Homomorfik Düzeltme", "Log alanında düşük frekanslı parlama ve vinyet dengelenir."],
  ["enhanced", "Çizgi Güçlendirme", "Çok ölçekli Gabor + Sato Hessian füzyonu ve yerel yanıt normalizasyonu."],
  ["mask", "İkili Çizik Maskesi", "Histerezis eşikleme, şekil filtresi ve yerel medyan inceltme çıktısı."],
  ["overlay", "Sonuç (Bindirme)", "Ham görüntü üzerinde tespitler (demo: yeşil=TP, kırmızı=FP, mavi=FN)."],
];

function setStatus(msg, isError = false) {
  if (!msg) {
    statusBar.classList.add("hidden");
    return;
  }
  statusBar.textContent = msg;
  statusBar.classList.toggle("error", isError);
  statusBar.classList.remove("hidden");
}

function setBusy(busy) {
  analyzeBtn.disabled = busy || !selectedFile;
  demoBtn.disabled = busy;
}

fileInput.addEventListener("change", () => {
  const f = fileInput.files[0];
  selectedFile = f || null;
  if (f) {
    previewImg.src = URL.createObjectURL(f);
    previewName.textContent = `${f.name} (${(f.size / 1024).toFixed(0)} KB)`;
    previewBox.classList.remove("hidden");
    analyzeBtn.disabled = false;
  } else {
    previewBox.classList.add("hidden");
    analyzeBtn.disabled = true;
  }
});

function renderResults(data) {
  const d = data.damage || {};
  const m = data.metrics || null;
  const items = [
    ["Hasar Oranı", `${d.Damage_Percentage ?? 0}%`],
    ["Çizik Sayısı", `${d.Independent_Scratch_Count ?? 0}`],
    ["Toplam Uzunluk", `${d.Total_Scratch_Length_px ?? 0} px`],
    ["Ortalama Genişlik", `${d.Mean_Scratch_Width_px ?? 0} px`],
  ];
  if (m) {
    items.push(["Tol-F1 (≤2 px)", `${m.Tol_F1}`]);
    items.push(["IoU (kesin)", `${m.IoU}`]);
    items.push(["Tol-Precision", `${m.Tol_Precision}`]);
    items.push(["Tol-Recall", `${m.Tol_Recall}`]);
  }
  metricsGrid.innerHTML = items
    .map(([label, val]) => `<div class="metric-card"><div class="metric-label">${label}</div><div class="metric-value">${val}</div></div>`)
    .join("");

  stepsGrid.innerHTML = "";
  for (const [key, title, desc] of STEP_META) {
    const src = data.images && data.images[key];
    if (!src) continue;
    const card = document.createElement("div");
    card.className = "step-card";
    card.innerHTML = `
      <img src="${src}" alt="${title}" loading="lazy" />
      <div class="step-body">
        <p class="step-title">${title}</p>
        <p class="step-desc">${desc}</p>
      </div>`;
    card.querySelector("img").addEventListener("click", () => {
      modalImg.src = src;
      modalCaption.textContent = `${title} — ${desc}`;
      modal.classList.remove("hidden");
    });
    stepsGrid.appendChild(card);
  }

  const tr = data.trace || {};
  const timings = tr.timings || {};
  const peaksPreview = (tr.peaks || []).slice(0, 20).map(([r, c]) => `(${r},${c})`).join(", ");
  const timingRows = Object.entries(timings)
    .map(([k, v]) => `<tr><td>${k}</td><td>${Math.round(v * 1000)} ms</td></tr>`)
    .join("");

  traceContent.innerHTML = `
    <table class="trace-table">
      <tr><th>Parametre / Ara Değer</th><th>Sonuç</th></tr>
      <tr><td>Görüntü boyutu</td><td>${(data.size || []).join(" × ")} px</td></tr>
      <tr><td>Tespit edilen FFT tepe sayısı</td><td>${tr.n_peaks ?? "-"} (notch d0 = ${tr.notch_d0 ?? "-"})</td></tr>
      <tr><td>Otsu / Low / High eşikleri</td><td>${tr.otsu ?? "-"} / ${tr.low_thr ?? "-"} / ${tr.high_thr ?? "-"}</td></tr>
      <tr><td>Şekil filtresi bileşen sayısı</td><td>${tr.n_components_before ?? "-"} → ${tr.n_components_after_shape_filter ?? "-"}</td></tr>
      <tr><td>Yoğunluk inceltme (delta)</td><td>${tr.refine_delta ?? "kapalı"}</td></tr>
    </table>
    <table class="trace-table">
      <tr><th>Adım</th><th>Süre</th></tr>
      ${timingRows}
    </table>
    <div class="peaks-list"><strong>İlk 20 FFT tepesi (r, c):</strong> ${peaksPreview || "yok"}</div>
  `;

  resultsSection.classList.remove("hidden");
  resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function runRequest(url, formData, label) {
  setBusy(true);
  setStatus(`${label} hesaplanıyor (saf NumPy)...`);
  try {
    const res = await fetch(url, { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `Sunucu hatası (${res.status})`);
    }
    renderResults(data);
    setStatus(`Tamamlandı (${Math.round((data.trace?.timings?.total || 0) * 1000)} ms).`);
  } catch (err) {
    setStatus(`Hata: ${err.message}`, true);
  } finally {
    setBusy(false);
  }
}

analyzeBtn.addEventListener("click", () => {
  if (!selectedFile) return;
  const fd = new FormData();
  fd.append("file", selectedFile);
  fd.append("preset", presetSelect.value);
  runRequest("/api/analyze", fd, "Fotoğraf");
});

demoBtn.addEventListener("click", () => {
  const fd = new FormData();
  fd.append("seed", seedInput.value || "42");
  fd.append("grid_angle", angleSelect.value || "0");
  fd.append("preset", presetSelect.value);
  runRequest("/api/demo", fd, "Demo numune");
});

modalClose.addEventListener("click", () => modal.classList.add("hidden"));
modal.addEventListener("click", (e) => {
  if (e.target === modal) modal.classList.add("hidden");
});

if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  });
}
