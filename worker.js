import { runWindowMatching } from "./algorithms/window-matching.js";
import { runScanlineDP } from "./algorithms/scanline-dp.js";
import { runSGM_Standard, runSGM_LRC } from "./algorithms/sgm.js";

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
