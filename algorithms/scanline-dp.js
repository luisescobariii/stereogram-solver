export function runScanlineDP(src, w, h, opts) {
  const { minS, maxS, penalty } = opts;
  const map = new Float32Array(w * h);
  const range = maxS - minS + 1;
  const smoothnessP = penalty * 3;
  let prevCost = new Float32Array(range);
  let currCost = new Float32Array(range);
  const trace = new Uint16Array(w * range); // Flattened trace table for row
  let lastReport = Date.now();

  for (let y = 0; y < h; y++) {
    if (Date.now() - lastReport > 100) {
      self.postMessage({
        type: "progress",
        value: (y / h) * 100,
        step: "Optimizing Lines",
      });
      lastReport = Date.now();
    }
    prevCost.fill(0);

    // Forward
    for (let x = 0; x < w - maxS; x++) {
      // Find min of prev
      let minPrev = Infinity,
        minPrevIdx = 0;
      for (let k = 0; k < range; k++)
        if (prevCost[k] < minPrev) {
          minPrev = prevCost[k];
          minPrevIdx = k;
        }

      const xBase = x * range;
      const srcBase = (y * w + x) * 4;

      for (let d = 0; d < range; d++) {
        const s = minS + d;
        const i2 = (y * w + x + s) * 4;
        const dataCost =
          Math.abs(src[srcBase] - src[i2]) +
          Math.abs(src[srcBase + 1] - src[i2 + 1]) +
          Math.abs(src[srcBase + 2] - src[i2 + 2]);

        const cSame = prevCost[d];
        const cJump = minPrev + smoothnessP;

        if (cSame <= cJump) {
          currCost[d] = dataCost + cSame;
          trace[xBase + d] = d;
        } else {
          currCost[d] = dataCost + cJump;
          trace[xBase + d] = minPrevIdx; // Store index we jumped from
        }
      }
      [prevCost, currCost] = [currCost, prevCost]; // Swap
    }

    // Backtrack
    let bestD = 0,
      minC = Infinity;
    for (let d = 0; d < range; d++)
      if (prevCost[d] < minC) {
        minC = prevCost[d];
        bestD = d;
      }

    for (let x = w - maxS - 1; x >= 0; x--) {
      map[y * w + x] = bestD / (range - 1);
      bestD = trace[x * range + bestD];
    }
  }
  return map;
}
