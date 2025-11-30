import { applyMedianFilter } from "./utils.js";

export function runWindowMatching(src, w, h, opts) {
  const { minS, maxS, winW, denoise } = opts;
  const map = new Float32Array(w * h);
  let lastReport = Date.now();
  for (let y = 0; y < h; y++) {
    if (Date.now() - lastReport > 100) {
      self.postMessage({
        type: "progress",
        value: (y / h) * 100,
        step: "Scanning",
      });
      lastReport = Date.now();
    }
    for (let x = 0; x < w; x++) {
      if (x + maxS + winW >= w) {
        map[y * w + x] = 0;
        continue;
      }
      let minDiff = Infinity,
        bestS = minS;
      for (let s = minS; s <= maxS; s++) {
        let diff = 0;
        for (let wx = 0; wx < winW; wx++) {
          const i1 = (y * w + x + wx) * 4,
            i2 = (y * w + x + wx + s) * 4;
          diff +=
            Math.abs(src[i1] - src[i2]) +
            Math.abs(src[i1 + 1] - src[i2 + 1]) +
            Math.abs(src[i1 + 2] - src[i2 + 2]);
        }
        if (diff < minDiff) {
          minDiff = diff;
          bestS = s;
        }
      }
      map[y * w + x] = (bestS - minS) / (maxS - minS);
    }
  }
  if (denoise > 0) return applyMedianFilter(map, w, h, 1 + denoise * 2);
  return map;
}
