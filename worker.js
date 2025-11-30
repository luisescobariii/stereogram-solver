import { runWindowMatching } from "./algorithms/window-matching.js";
import { runScanlineDP } from "./algorithms/scanline-dp.js";
import { runSGM_Standard, runSGM_LRC } from "./algorithms/sgm.js";
import { runGraphCuts } from "./algorithms/graph-cut.js";
import { GPUGraphCut } from "./algorithms/gpu-graph-cut.js";

onmessage = (e) => {
  const { cmd, width, height, data, options } = e.data;
  console.log("worker:", cmd);

  if (cmd === "process") {
    try {
      let result;
      if (options.mode === "window") {
        result = runWindowMatching(data, width, height, options);
      } else if (options.mode === "scanline") {
        result = runScanlineDP(data, width, height, options);
      } else if (options.mode === "sgm_standard") {
        result = runSGM_Standard(data, width, height, options);
      } else if (options.mode === "sgm_lrc") {
        result = runSGM_LRC(data, width, height, options);
      } else if (options.mode === "graph_cut") {
        result = runGraphCuts(data, width, height, options);
      } else if (options.mode === "webgl") {
        // Create OffscreenCanvas
        const canvas = new OffscreenCanvas(width, height);
        const gpuSolver = new GPUGraphCut(canvas, width, height);

        result = gpuSolver.run(data, options, (iter, maxIter, alpha, range) => {
          // Throttled Progress Updates
          const total = iter * range + alpha;
          const maxTotal = maxIter * range;
          const pct = (total / maxTotal) * 100;
          if (alpha % 10 === 0) {
            postMessage({
              type: "progress",
              value: pct,
              step: `GPU Optimization (Pass ${iter + 1})`,
            });
          }
        });
      }

      postMessage({ type: "done", result: result });
    } catch (err) {
      console.error(err);
      postMessage({
        type: "error",
        message: err.message || "Unknown worker error",
      });
    }
  }
};
