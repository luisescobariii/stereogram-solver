export function applyMedianFilter(data, w, h, kSize) {
  const output = new Float32Array(data.length);
  const half = Math.floor(kSize / 2);
  const window = new Float32Array(kSize * kSize);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (x < half || x >= w - half || y < half || y >= h - half) {
        output[y * w + x] = data[y * w + x];
        continue;
      }
      let c = 0;
      for (let ky = -half; ky <= half; ky++)
        for (let kx = -half; kx <= half; kx++)
          window[c++] = data[(y + ky) * w + (x + kx)];
      window.sort();
      output[y * w + x] = window[Math.floor(c / 2)];
    }
  }
  return output;
}
