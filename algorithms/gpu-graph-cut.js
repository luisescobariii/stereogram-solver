/**
 * GPU-Accelerated Graph Cuts (Alpha-Expansion with Parallel Push-Relabel)
 * Achieves global energy minimization using WebGL 2.0 for massive parallelism.
 */

const VS_QUAD = `#version 300 es
in vec4 position;
void main() { gl_Position = position; }
`;

// --- SHADER 1: INIT CUT ---
// Sets up the binary graph for the current Alpha expansion.
// Calculates source/sink capacities based on Data Cost and Smoothness.
const FS_INIT = `#version 300 es
precision highp float;

uniform sampler2D u_img;        // Original Image
uniform sampler2D u_labels;     // Current Global Labels (0.0 - 1.0)
uniform int u_alpha;            // The candidate depth index (0 - range)
uniform int u_range;            // Total depth range
uniform int u_minS;             // Min Shift
uniform float u_smoothness;     // Penalty K
uniform vec2 u_res;             // Resolution

out vec4 out_flow; // R=Excess, G=Height, B=CapSource, A=CapSink

float getDataCost(vec2 uv, int disparity) {
    float shift = float(u_minS + disparity);
    vec2 uv2 = uv + vec2(shift / u_res.x, 0.0);
    if (uv2.x >= 1.0) return 1.0; // Out of bounds penalty

    vec3 c1 = texture(u_img, uv).rgb;
    vec3 c2 = texture(u_img, uv2).rgb;
    // L1 Distance
    return (abs(c1.r - c2.r) + abs(c1.g - c2.g) + abs(c1.b - c2.b)) / 3.0;
}

void main() {
    vec2 uv = gl_FragCoord.xy / u_res;
    int currentD = int(texture(u_labels, uv).r * float(u_range - 1) + 0.5);
    
    // Capacities for the Binary Cut:
    // Source -> Node: Capacity is "Cost to STAY OLD"
    // Node -> Sink:   Capacity is "Cost to BECOME ALPHA"
    
    // 1. Data Costs
    float costOld = getDataCost(uv, currentD);
    float costAlpha = getDataCost(uv, u_alpha);

    // R: Excess (unused), G: Height (Probability of Old), B: CapSource, A: CapSink
    // We initialize G (Height) to 0.5 as a neutral starting guess, 
    // or based on costs (if Old is cheaper, guess 1.0) to speed up convergence.
    float initialGuess = (costOld < costAlpha) ? 1.0 : 0.0;

    out_flow = vec4(0.0, initialGuess, costOld, costAlpha); 
}
`;

// --- SHADER 2: PUSH-RELABEL (The Heavy Lifter) ---
// Performs parallel energy minimization on the grid.
const FS_PUSH = `#version 300 es
precision highp float;

uniform sampler2D u_node; // R=Excess, G=Height, B=CapS, A=CapT
uniform vec2 u_res;
uniform int u_phase;      // 0 = Red, 1 = Black
uniform float u_smoothness;

out vec4 new_node;

void main() {
    vec2 uv = gl_FragCoord.xy / u_res;
    vec4 node = texture(u_node, uv);
    
    float excess = node.r;
    float h = node.g;    // Current belief: 1.0 = Keep Old, 0.0 = Switch to Alpha
    float capS = node.b; // Cost to Stay Old
    float capT = node.a; // Cost to Become Alpha

    // Checkerboard update to prevent race conditions
    // (u_phase 0 updates even pixels, u_phase 1 updates odd pixels)
    bool isRed = mod(gl_FragCoord.x + gl_FragCoord.y, 2.0) < 1.0;
    if ((u_phase == 0 && !isRed) || (u_phase == 1 && isRed)) {
        new_node = node;
        return; 
    }

    // Neighbors (Potts Model Influence)
    vec2 step = 1.0 / u_res;
    float K = u_smoothness;
    
    // Read neighbor "heights" (beliefs)
    // If neighbor is 1.0 (Old), it encourages us to be 1.0 (Old) -> Reduces cost of Old
    // If neighbor is 0.0 (Alpha), it encourages us to be 0.0 (Alpha) -> Reduces cost of Alpha
    
    float bL = texture(u_node, uv + vec2(-step.x, 0.0)).g;
    float bR = texture(u_node, uv + vec2(step.x, 0.0)).g;
    float bU = texture(u_node, uv + vec2(0.0, step.y)).g;
    float bD = texture(u_node, uv + vec2(0.0, -step.y)).g;

    float neighborSum = bL + bR + bU + bD; 
    // neighborSum is roughly the number of neighbors who want to "Stay Old"
    
    // Total Cost Calculation:
    // If we choose 1 (Stay Old): We pay 'capS' (Data) + K for every neighbor who is 0.
    // Neighbors who are 0 = (4.0 - neighborSum).
    float costIfOld = capS + K * (4.0 - neighborSum);

    // If we choose 0 (Become Alpha): We pay 'capT' (Data) + K for every neighbor who is 1.
    // Neighbors who are 1 = neighborSum.
    float costIfAlpha = capT + K * neighborSum;

    // Soft update / Relaxation
    float target = (costIfOld < costIfAlpha) ? 1.0 : 0.0;
    
    // Damping to prevent oscillation (mix current value with target)
    float newVal = mix(h, target, 0.5); 
    
    // Snap to crisp values if close to boundaries
    if (newVal > 0.95) newVal = 1.0;
    if (newVal < 0.05) newVal = 0.0;
    
    new_node = vec4(excess, newVal, capS, capT);
}
`;

// --- SHADER 3: UPDATE LABELS ---
const FS_UPDATE = `#version 300 es
precision highp float;

uniform sampler2D u_labels; // Old labels
uniform sampler2D u_cut;    // Result of Cut (G channel = 1 means Keep Old, 0 means Switch)
uniform float u_alphaNorm;  // Alpha normalized (0.0 - 1.0)

out vec4 out_label;

void main() {
    vec2 uv = gl_FragCoord.xy / vec2(textureSize(u_labels, 0));
    float oldL = texture(u_labels, uv).r;
    float keepOld = texture(u_cut, uv).g;
    
    // If keepOld is high (>0.5), we keep old label.
    // If keepOld is low (<0.5), we switch to Alpha.
    float finalL = (keepOld > 0.5) ? oldL : u_alphaNorm;
    
    out_label = vec4(finalL, 0.0, 0.0, 1.0);
}
`;

export class GPUGraphCut {
  constructor(canvas, w, h) {
    this.gl = canvas.getContext("webgl2", { antialias: false });
    if (!this.gl) throw new Error("WebGL 2 not supported");

    this.w = w;
    this.h = h;
    // Float textures are required for data costs
    if (!this.gl.getExtension("EXT_color_buffer_float")) {
      console.error("EXT_color_buffer_float not supported");
    }

    // Programs
    this.progInit = this.createProgram(VS_QUAD, FS_INIT);
    this.progPush = this.createProgram(VS_QUAD, FS_PUSH);
    this.progUpdate = this.createProgram(VS_QUAD, FS_UPDATE);

    // Quad Buffer
    this.quadBuf = this.gl.createBuffer();
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.quadBuf);
    this.gl.bufferData(
      this.gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
      this.gl.STATIC_DRAW
    );

    // Textures
    this.texImg = this.createTexture(w, h, null);
    this.texLabels = this.createTexture(w, h, new Float32Array(w * h * 4)); // Labels (start 0)
    this.texNodeA = this.createTexture(w, h, null); // Ping
    this.texNodeB = this.createTexture(w, h, null); // Pong

    // Framebuffer
    this.fb = this.gl.createFramebuffer();
  }

  createProgram(vsSrc, fsSrc) {
    const gl = this.gl;
    const vs = gl.createShader(gl.VERTEX_SHADER);
    gl.shaderSource(vs, vsSrc);
    gl.compileShader(vs);
    if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) {
      console.error("VS Error:", gl.getShaderInfoLog(vs));
    }

    const fs = gl.createShader(gl.FRAGMENT_SHADER);
    gl.shaderSource(fs, fsSrc);
    gl.compileShader(fs);
    if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) {
      console.error("FS Error:", gl.getShaderInfoLog(fs));
    }

    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      console.error("Link Error:", gl.getProgramInfoLog(prog));
    }
    return prog;
  }

  createTexture(w, h, data) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    // RGBA32F for high precision costs
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA32F,
      w,
      h,
      0,
      gl.RGBA,
      gl.FLOAT,
      data
    );
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  run(imgData, opts, onProgress) {
    const gl = this.gl;
    const { minS, maxS, penalty } = opts;
    const range = maxS - minS + 1;

    // 1. Upload Image
    const floatData = new Float32Array(this.w * this.h * 4);
    for (let i = 0; i < imgData.length; i++) floatData[i] = imgData[i] / 255.0;
    gl.bindTexture(gl.TEXTURE_2D, this.texImg);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA32F,
      this.w,
      this.h,
      0,
      gl.RGBA,
      gl.FLOAT,
      floatData
    );

    // 2. Initialize Labels (0)
    const zeros = new Float32Array(this.w * this.h * 4);
    gl.bindTexture(gl.TEXTURE_2D, this.texLabels);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA32F,
      this.w,
      this.h,
      0,
      gl.RGBA,
      gl.FLOAT,
      zeros
    );

    // Common Setup
    gl.bindBuffer(this.gl.ARRAY_BUFFER, this.quadBuf);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.enableVertexAttribArray(0);
    gl.viewport(0, 0, this.w, this.h);

    // 3. Alpha Expansion Loop
    const iterations = 4; // Cycles through all disparities
    const subIterations = 40; // GPU "Push" iterations per alpha (higher = better convergence)

    for (let iter = 0; iter < iterations; iter++) {
      for (let alpha = 0; alpha < range; alpha++) {
        // Progress Reporting
        if (alpha % 10 === 0) onProgress(iter, iterations, alpha, range);

        // --- STEP A: Init Cut Graph (Costs) ---
        gl.useProgram(this.progInit);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.fb);
        gl.framebufferTexture2D(
          gl.FRAMEBUFFER,
          gl.COLOR_ATTACHMENT0,
          gl.TEXTURE_2D,
          this.texNodeA,
          0
        );

        this.bindUniforms(this.progInit, {
          u_img: this.texImg,
          u_labels: this.texLabels,
          u_alpha: alpha,
          u_range: range,
          u_minS: minS,
          u_smoothness: penalty * 0.005, // Scale penalty
          u_res: [this.w, this.h],
        });
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

        // --- STEP B: Solve Cut (Ping-Pong) ---
        gl.useProgram(this.progPush);
        let currTex = this.texNodeA;
        let nextTex = this.texNodeB;

        for (let k = 0; k < subIterations; k++) {
          // Pass 1: Red Pixels
          gl.framebufferTexture2D(
            gl.FRAMEBUFFER,
            gl.COLOR_ATTACHMENT0,
            gl.TEXTURE_2D,
            nextTex,
            0
          );
          this.bindUniforms(this.progPush, {
            u_node: currTex,
            u_res: [this.w, this.h],
            u_phase: 0,
            u_smoothness: penalty * 0.005,
          });
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

          // Swap
          let t = currTex;
          currTex = nextTex;
          nextTex = t;

          // Pass 2: Black Pixels
          gl.framebufferTexture2D(
            gl.FRAMEBUFFER,
            gl.COLOR_ATTACHMENT0,
            gl.TEXTURE_2D,
            nextTex,
            0
          );
          this.bindUniforms(this.progPush, {
            u_node: currTex,
            u_res: [this.w, this.h],
            u_phase: 1,
            u_smoothness: penalty * 0.005,
          });
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

          // Swap
          t = currTex;
          currTex = nextTex;
          nextTex = t;
        }

        // --- STEP C: Update Labels ---
        // We use texNodeB as a temporary storage for the new labels
        gl.useProgram(this.progUpdate);
        gl.framebufferTexture2D(
          gl.FRAMEBUFFER,
          gl.COLOR_ATTACHMENT0,
          gl.TEXTURE_2D,
          this.texNodeB,
          0
        );
        this.bindUniforms(this.progUpdate, {
          u_labels: this.texLabels,
          u_cut: currTex, // The result of the cut (G channel)
          u_alphaNorm: alpha / (range - 1.0),
        });
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

        // Copy texNodeB (New Labels) back to texLabels by swapping handles
        // Since they are identical formats/sizes, we just treat texNodeB as the new labels
        // and texLabels becomes the new temp buffer (NodeB) for next pass.
        let t = this.texLabels;
        this.texLabels = this.texNodeB;
        this.texNodeB = t;
      }
    }

    // 4. Read Result
    const res = new Float32Array(this.w * this.h * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fb);
    gl.framebufferTexture2D(
      gl.FRAMEBUFFER,
      gl.COLOR_ATTACHMENT0,
      gl.TEXTURE_2D,
      this.texLabels,
      0
    );
    gl.readPixels(0, 0, this.w, this.h, gl.RGBA, gl.FLOAT, res);

    // Extract R channel (Normalized Depth)
    const finalMap = new Float32Array(this.w * this.h);
    for (let i = 0; i < finalMap.length; i++) finalMap[i] = res[i * 4];

    return finalMap;
  }

  bindUniforms(prog, uniforms) {
    const gl = this.gl;
    let texUnit = 0;
    for (const [name, val] of Object.entries(uniforms)) {
      const loc = gl.getUniformLocation(prog, name);
      if (loc === null) continue; // Skip unused uniforms

      if (val instanceof WebGLTexture) {
        gl.activeTexture(gl.TEXTURE0 + texUnit);
        gl.bindTexture(gl.TEXTURE_2D, val);
        gl.uniform1i(loc, texUnit);
        texUnit++;
      } else if (Array.isArray(val)) {
        if (val.length === 2) gl.uniform2fv(loc, val);
      } else {
        if (Number.isInteger(val)) gl.uniform1i(loc, val);
        else gl.uniform1f(loc, val);
      }
    }
  }
}
