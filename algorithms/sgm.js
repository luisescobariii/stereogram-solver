import { applyMedianFilter } from "./utils.js";

export function runSGM_Standard(src, w, h, opts) {
  const disp = computeSGM_Volume(
    src,
    w,
    h,
    opts,
    false,
    0,
    100,
    "SGM Processing"
  );
  const result = new Float32Array(w * h);
  const range = opts.maxS - opts.minS + 1;
  for (let i = 0; i < w * h; i++) result[i] = disp[i] / (range - 1);
  return result;
}

export function runSGM_LRC(src, w, h, opts) {
  const dispLeft = computeSGM_Volume(
    src,
    w,
    h,
    opts,
    false,
    0,
    45,
    "SGM Forward Pass"
  );
  const dispRight = computeSGM_Volume(
    src,
    w,
    h,
    opts,
    true,
    45,
    45,
    "SGM Reverse Pass"
  );
  self.postMessage({ type: "progress", value: 90, step: "Consistency Check" });
  return consistencyCheck(dispLeft, dispRight, w, h, opts.minS, opts.maxS);
}

function computeSGM_Volume(src, w, h, opts, reverse, pStart, pScale, pLabel) {
  const { minS, maxS, penalty } = opts;
  const range = maxS - minS + 1;
  const P1 = penalty * 3,
    P2 = penalty * 12;
  const S = new Float32Array(w * h * range);

  const getCost = (x, y, d) => {
    const s = minS + d;
    let targetX = reverse ? x - s : x + s;
    if (targetX < 0 || targetX >= w) return 765;
    const i1 = (y * w + x) * 4,
      i2 = (y * w + targetX) * 4;
    return (
      Math.abs(src[i1] - src[i2]) +
      Math.abs(src[i1 + 1] - src[i2 + 1]) +
      Math.abs(src[i1 + 2] - src[i2 + 2])
    );
  };

  const currPath = new Float32Array(range);
  const prevPath = new Float32Array(range);
  let lastReport = Date.now();

  // 1. Horizontal
  for (let y = 0; y < h; y++) {
    if (Date.now() - lastReport > 150) {
      self.postMessage({
        type: "progress",
        value: pStart + (y / h) * (pScale * 0.5),
        step: pLabel,
      });
      lastReport = Date.now();
    }
    prevPath.fill(0);
    const startX = reverse ? w - 1 : 0,
      endX = reverse ? -1 : w,
      stepX = reverse ? -1 : 1;
    for (let x = startX; x !== endX; x += stepX) {
      let minPrev = Infinity;
      for (let k = 0; k < range; k++)
        if (prevPath[k] < minPrev) minPrev = prevPath[k];
      for (let d = 0; d < range; d++) {
        const cost = getCost(x, y, d);
        let l_prev = prevPath[d];
        if (d > 0) l_prev = Math.min(l_prev, prevPath[d - 1] + P1);
        if (d < range - 1) l_prev = Math.min(l_prev, prevPath[d + 1] + P1);
        l_prev = Math.min(l_prev, minPrev + P2);
        currPath[d] = cost + l_prev - minPrev;
        S[(y * w + x) * range + d] += currPath[d];
      }
      prevPath.set(currPath);
    }
  }

  // 2. Vertical (Top->Bottom)
  const prevRowPath = new Float32Array(w * range);
  const currRowPath = new Float32Array(w * range);
  prevRowPath.fill(0);
  for (let y = 0; y < h; y++) {
    if (Date.now() - lastReport > 150) {
      self.postMessage({
        type: "progress",
        value: pStart + pScale * 0.5 + (y / h) * (pScale * 0.5),
        step: pLabel,
      });
      lastReport = Date.now();
    }
    for (let x = 0; x < w; x++) {
      let minPrev = Infinity;
      for (let k = 0; k < range; k++)
        if (prevRowPath[x * range + k] < minPrev)
          minPrev = prevRowPath[x * range + k];
      for (let d = 0; d < range; d++) {
        const cost = getCost(x, y, d);
        const idx = x * range + d;
        let l_prev = prevRowPath[idx];
        if (d > 0)
          l_prev = Math.min(l_prev, prevRowPath[x * range + d - 1] + P1);
        if (d < range - 1)
          l_prev = Math.min(l_prev, prevRowPath[x * range + d + 1] + P1);
        l_prev = Math.min(l_prev, minPrev + P2);
        const val = cost + l_prev - minPrev;
        currRowPath[idx] = val;
        S[(y * w + x) * range + d] += val;
      }
    }
    prevRowPath.set(currRowPath);
  }

  const result = new Int16Array(w * h);
  for (let i = 0; i < w * h; i++) {
    let minS_val = Infinity,
      bestD = 0;
    for (let d = 0; d < range; d++) {
      if (S[i * range + d] < minS_val) {
        minS_val = S[i * range + d];
        bestD = d;
      }
    }
    result[i] = bestD;
  }
  return result;
}

function consistencyCheck(leftMap, rightMap, w, h, minS, maxS) {
  const result = new Float32Array(w * h);
  const range = maxS - minS + 1;
  const valid = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x,
        d_L = leftMap[idx];
      const shift = minS + d_L,
        x_R = x + shift;
      let d_R = -1;
      if (x_R < w) d_R = rightMap[y * w + x_R];
      if (x_R < w && Math.abs(d_L - d_R) <= 1) {
        valid[idx] = 1;
        result[idx] = d_L / (range - 1);
      } else {
        valid[idx] = 0;
        result[idx] = 0;
      }
    }
  }
  for (let y = 0; y < h; y++) {
    let lastValid = 0;
    for (let x = 0; x < w; x++) {
      if (valid[y * w + x]) lastValid = result[y * w + x];
      else result[y * w + x] = lastValid;
    }
    let firstValidIdx = -1;
    for (let x = 0; x < w; x++) {
      if (valid[y * w + x]) {
        firstValidIdx = x;
        break;
      }
    }
    if (firstValidIdx > 0) {
      const val = result[y * w + firstValidIdx];
      for (let x = 0; x < firstValidIdx; x++) result[y * w + x] = val;
    }
  }
  return applyMedianFilter(result, w, h, 3);
}
