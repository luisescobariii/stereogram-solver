// --- UI & LOGIC ---
const ui = {
  imageInput: document.getElementById("imageInput"),
  urlInput: document.getElementById("urlInput"),
  loadUrlBtn: document.getElementById("loadUrlBtn"),
  solveBtn: document.getElementById("solveBtn"),
  status: document.getElementById("statusMessage"),
  progressBar: document.getElementById("progressBar"),
  progressSection: document.getElementById("progressSection"),
  progressText: document.getElementById("progressText"),
  etaText: document.getElementById("etaText"),
  sourceCanvas: document.getElementById("sourceCanvas"),
  resultCanvas: document.getElementById("resultCanvas"),
  invertBtn: document.getElementById("invertBtn"),
  autoMode: document.getElementById("autoModeSwitch"),
  algoMode: document.getElementById("algorithmMode"),
  resMode: document.getElementById("processRes"),
  manualCtrl: document.getElementById("manualControls"),
  minShift: document.getElementById("minShift"),
  maxShift: document.getElementById("maxShift"),
  sharpness: document.getElementById("sharpness"),
  denoise: document.getElementById("denoiseLevel"),
  smoothPenalty: document.getElementById("smoothPenalty"),
  minShiftVal: document.getElementById("minShiftVal"),
  maxShiftVal: document.getElementById("maxShiftVal"),
  descWindow: document.getElementById("desc-window"),
  descScanline: document.getElementById("desc-scanline"),
  descSgmStd: document.getElementById("desc-sgm_standard"),
  descSgmLrc: document.getElementById("desc-sgm_lrc"),
};

const ctxSource = ui.sourceCanvas.getContext("2d");
const ctxResult = ui.resultCanvas.getContext("2d");
let img = new Image(),
  startTime = 0,
  isProcessing = false;

const worker = new Worker("worker.js", { type: "module" });

// --- INVERT BUTTON ---
ui.invertBtn.addEventListener("click", () => {
  ui.resultCanvas.classList.toggle("inverted");
  ui.invertBtn.classList.toggle("active");
});

function setInvertState(shouldInvert) {
  if (shouldInvert) {
    ui.resultCanvas.classList.add("inverted");
    ui.invertBtn.classList.add("active");
  } else {
    ui.resultCanvas.classList.remove("inverted");
    ui.invertBtn.classList.remove("active");
  }
}

// --- WORKER HANDLING ---
worker.onmessage = (e) => {
  const { type, value, step, result, message } = e.data;
  console.log("worker response:", type);
  if (type === "progress") {
    ui.progressBar.value = value;
    ui.progressText.textContent = `${step} ${Math.round(value)}%`;
    if (value > 2) {
      const el = (Date.now() - startTime) / 1000;
      ui.etaText.textContent = `ETA: ${Math.max(
        0,
        el * (100 / value) - el
      ).toFixed(1)}s`;
    }
  } else if (type === "done") {
    finishProcessing(result);
  } else if (type === "error") {
    ui.status.textContent = "Error: " + message;
    resetState();
  }
};

function finishProcessing(data) {
  const validW = ui.resultCanvas.width;
  const h = ui.resultCanvas.height;
  const originalW = data.length / h;
  const imgData = ctxResult.createImageData(validW, h);
  const dst = imgData.data;

  // Auto-Invert Detection (Logic Only, visual done via CSS)
  if (ui.autoMode.checked) {
    let bSum = 0,
      bCount = 0,
      cSum = 0,
      cCount = 0;
    const margin = Math.floor(originalW * 0.1);
    for (let y = 0; y < h; y += 8) {
      for (let x = 0; x < originalW; x += 8) {
        const v = data[y * originalW + x];
        if (x < margin || x > originalW - margin) {
          bSum += v;
          bCount++;
        } else if (
          x > originalW * 0.35 &&
          x < originalW * 0.65 &&
          y > h * 0.35 &&
          y < h * 0.65
        ) {
          cSum += v;
          cCount++;
        }
      }
    }
    // If background is lighter (closer?) or center darker
    // Normally: BG=0 (black/far), Center=1 (white/near).
    // If BG > 0.6 it's likely inverted.
    const shouldInvert =
      bCount &&
      cCount &&
      (bSum / bCount > 0.6 || cSum / cCount < bSum / bCount);
    setInvertState(shouldInvert);
  } else {
    // Keep current button state or reset?
    // Let's keep current state to avoid jarring shifts unless it's a new solve
  }

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < validW; x++) {
      let v = data[y * originalW + x];
      // Normalize brightness
      v = Math.max(0, Math.min(1, (v - 0.05) * 1.25));
      const c = Math.floor(v * 255);
      const i = (y * validW + x) * 4;
      dst[i] = dst[i + 1] = dst[i + 2] = c;
      dst[i + 3] = 255;
    }
  }
  ctxResult.putImageData(imgData, 0, 0);
  resetState();
  ui.status.textContent = `Done! (${((Date.now() - startTime) / 1000).toFixed(
    2
  )}s)`;
}

function resetState() {
  ui.solveBtn.disabled = false;
  ui.solveBtn.removeAttribute("aria-busy");
  ui.progressSection.classList.remove("active");
  isProcessing = false;
}

function updateUI() {
  if (ui.autoMode.checked) {
    ui.manualCtrl.classList.add("hidden");
  } else {
    ui.manualCtrl.classList.remove("hidden");
    const m = ui.algoMode.value;
    document
      .getElementById("windowControls")
      .classList.toggle("hidden", m !== "window");
    document
      .getElementById("dpControls")
      .classList.toggle("hidden", m === "window");
  }

  // Update description visibility list
  [
    "window",
    "scanline",
    "sgm_standard",
    "sgm_lrc",
    "graph_cut",
    "webgl",
  ].forEach((k) => {
    const el = document.getElementById(`desc-${k}`);
    if (el) el.classList.toggle("active", ui.algoMode.value === k);
  });
}

function loadImage(src) {
  ui.status.textContent = "Loading...";
  img = new Image();
  img.crossOrigin = "Anonymous";
  img.onload = () => {
    let w = img.width,
      h = img.height;
    const max = 1000;
    if (w > max) {
      h = h * (max / w);
      w = max;
    }
    ui.sourceCanvas.width = w;
    ui.sourceCanvas.height = h;
    ctxSource.drawImage(img, 0, 0, w, h);

    try {
      const row = ctxSource.getImageData(0, h / 2, w, 1).data;
      let minD = Infinity,
        per = 0;
      for (let lag = 30; lag < Math.min(w / 2, 400); lag++) {
        let d = 0,
          c = 0;
        for (let x = 0; x < w - lag; x += 4) {
          d += Math.abs(row[x * 4] - row[(x + lag) * 4]);
          c++;
        }
        if (d / c < minD) {
          minD = d / c;
          per = lag;
        }
      }
      if (per > 0) {
        ui.minShift.value = Math.max(10, per - 60);
        ui.maxShift.value = per + 20;
        ui.minShiftVal.textContent = ui.minShift.value;
        ui.maxShiftVal.textContent = ui.maxShift.value;
      }
    } catch (e) {}

    ui.solveBtn.disabled = false;
    ui.status.textContent = "Ready.";
    if (ui.autoMode.checked) startSolve();
  };
  img.onerror = () => {
    alert("Error loading image.");
    ui.status.textContent = "Error.";
  };
  img.src = src;
}

function startSolve() {
  console.log("startSolve()", isProcessing);
  if (isProcessing) return;
  isProcessing = true;
  ui.solveBtn.disabled = true;
  ui.solveBtn.setAttribute("aria-busy", "true");
  ui.progressSection.classList.add("active");
  ui.progressBar.value = 0;
  ui.progressText.textContent = "Starting...";
  startTime = Date.now();

  const scale = parseFloat(ui.resMode.value);
  const w = Math.floor(ui.sourceCanvas.width * scale);
  const h = Math.floor(ui.sourceCanvas.height * scale);
  const off = document.createElement("canvas");
  off.width = w;
  off.height = h;
  off.getContext("2d").drawImage(ui.sourceCanvas, 0, 0, w, h);

  const opts = {
    mode: ui.algoMode.value,
    minS: Math.floor(parseInt(ui.minShift.value) * scale),
    maxS: Math.floor(parseInt(ui.maxShift.value) * scale),
    winW: Math.max(1, 7 - parseInt(ui.sharpness.value)),
    denoise: parseInt(ui.denoise.value),
    penalty: parseInt(ui.smoothPenalty.value),
  };
  if (ui.autoMode.checked) {
    opts.winW = 2;
    opts.denoise = 2;
    opts.penalty = 20;
  }

  const validW = Math.max(1, w - opts.maxS);
  ui.resultCanvas.width = validW;
  ui.resultCanvas.height = h;
  worker.postMessage({
    cmd: "process",
    width: w,
    height: h,
    data: off.getContext("2d").getImageData(0, 0, w, h).data,
    options: opts,
  });
}

ui.autoMode.addEventListener("change", updateUI);
ui.algoMode.addEventListener("change", updateUI);
ui.minShift.addEventListener(
  "input",
  () => (ui.minShiftVal.textContent = ui.minShift.value)
);
ui.maxShift.addEventListener(
  "input",
  () => (ui.maxShiftVal.textContent = ui.maxShift.value)
);
ui.imageInput.addEventListener("change", (e) => {
  if (e.target.files[0]) {
    const r = new FileReader();
    r.onload = (v) => loadImage(v.target.result);
    r.readAsDataURL(e.target.files[0]);
  }
});
ui.loadUrlBtn.addEventListener("click", () => {
  if (ui.urlInput.value) loadImage(ui.urlInput.value);
});
ui.solveBtn.addEventListener("click", startSolve);
updateUI();
