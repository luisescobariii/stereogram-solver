/**
 * Global Energy Minimization via Graph Cuts (Alpha-Expansion)
 * FIXED VERSION: Robust Iterative Max-Flow to prevent infinite loops.
 */

export function runGraphCuts(src, w, h, opts) {
  const { minS, maxS, penalty } = opts;
  const range = maxS - minS + 1;
  const size = w * h;

  // 1. Initialize Labels (Disparity Map)
  // Start with 0 (min shift).
  const labels = new Int32Array(size).fill(0);

  // Precompute Data Costs (Volume)
  // L1 difference for every pixel at every shift
  const dataCosts = new Uint8Array(size * range);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      const srcBase = idx * 4;
      for (let d = 0; d < range; d++) {
        const s = minS + d;
        const x2 = x + s;
        let cost = 255;
        if (x2 < w) {
          const i2 = (y * w + x2) * 4;
          cost =
            (Math.abs(src[srcBase] - src[i2]) +
              Math.abs(src[srcBase + 1] - src[i2 + 1]) +
              Math.abs(src[srcBase + 2] - src[i2 + 2])) /
            3;
        }
        dataCosts[idx * range + d] = Math.min(255, cost);
      }
    }
  }

  // 2. Alpha-Expansion Loop
  // We use a high penalty for smoothness to get that "cutout" look
  const smoothnessWeight = penalty * 4;
  let changed = true;
  let iterations = 0;
  const maxIterations = 4; // Usually converges in 2-3

  while (changed && iterations < maxIterations) {
    changed = false;
    iterations++;

    // Iterate through all possible disparities
    for (let alpha = 0; alpha < range; alpha++) {
      // Notify UI of granular progress
      // We throttle this slightly to avoid flooding the message queue
      if (alpha % 2 === 0 || alpha === range - 1) {
        const totalProgress =
          ((iterations - 1) / maxIterations) * 100 +
          (alpha / range) * (100 / maxIterations);
        self.postMessage({
          type: "progress",
          value: totalProgress,
          step: `Refining Layer ${iterations} (Depth ${alpha}/${range})`,
        });
      }

      const isImproved = expandAlpha(
        alpha,
        labels,
        w,
        h,
        range,
        dataCosts,
        smoothnessWeight
      );
      if (isImproved) changed = true;
    }
  }

  // 3. Convert result
  const result = new Float32Array(size);
  for (let i = 0; i < size; i++) {
    result[i] = labels[i] / (range - 1);
  }
  return result;
}

function expandAlpha(alpha, labels, w, h, range, dataCosts, smoothnessK) {
  const size = w * h;
  const graph = new Graph(size + 2);

  const nodeMap = new Int32Array(size).fill(-1);
  const activeNodes = [];

  // 1. Build Nodes
  // Create graph nodes for pixels that are NOT already alpha
  for (let i = 0; i < size; i++) {
    if (labels[i] !== alpha) {
      nodeMap[i] = graph.addNode();
      activeNodes.push(i);
    }
  }

  if (activeNodes.length === 0) return false;

  // 2. Build Edges
  for (let i = 0; i < activeNodes.length; i++) {
    const idx = activeNodes[i];
    const u = nodeMap[idx];
    const x = idx % w;
    const y = Math.floor(idx / w);

    const oldLabel = labels[idx];

    // --- Terminal Edges ---
    // Capacity = Cost we pay if we CUT the link.
    // If u connects to Source (Alpha), we cut the Sink link. We pay Sink-Link Capacity.
    // So Sink-Link Capacity = Cost of becoming Alpha.
    const costStayOld = dataCosts[idx * range + oldLabel];
    const costBecomeAlpha = dataCosts[idx * range + alpha];

    graph.addTermWeights(u, costStayOld, costBecomeAlpha);

    // --- Neighbors ---
    addNeighbor(
      x,
      y,
      x + 1,
      y,
      w,
      h,
      idx,
      u,
      alpha,
      labels,
      nodeMap,
      graph,
      smoothnessK
    );
    addNeighbor(
      x,
      y,
      x,
      y + 1,
      w,
      h,
      idx,
      u,
      alpha,
      labels,
      nodeMap,
      graph,
      smoothnessK
    );
  }

  // 3. Solve Max Flow
  graph.maxFlow();

  // 4. Update Labels
  let improvement = false;
  for (let i = 0; i < activeNodes.length; i++) {
    const idx = activeNodes[i];
    const u = nodeMap[idx];

    // If node is reachable from Source, it belongs to the Source partition (Alpha)
    if (graph.isSourceReachable(u)) {
      labels[idx] = alpha;
      improvement = true;
    }
  }

  return improvement;
}

function addNeighbor(
  x1,
  y1,
  x2,
  y2,
  w,
  h,
  idx1,
  u,
  alpha,
  labels,
  nodeMap,
  graph,
  K
) {
  if (x2 >= w || y2 >= h) return;

  const idx2 = y2 * w + x2;
  const label2 = labels[idx2];
  const v = nodeMap[idx2];

  if (label2 === alpha) {
    // Neighbor IS alpha (fixed node).
    // If u becomes Alpha (Source), they match (0 cost).
    // If u stays Old (Sink), they mismatch (K cost).
    // So we add K to the Source Link capacity (making it harder to stay Old).
    graph.addTermWeights(u, K, 0);
  } else {
    // Neighbor is also mutable (v).
    // Add undirected edge between u and v with capacity K.
    // Penalizes (Alpha, Old) or (Old, Alpha).
    graph.addEdge(u, v, K, K);
  }
}

/**
 * Robust Iterative Max-Flow (Dinic's Algorithm)
 */
class Graph {
  constructor(estSize) {
    this.source = 0;
    this.sink = 1;
    this.nodeCount = 2;
    this.adj = [[], []]; // Adjacency list
    this.edges = []; // Edge data
  }

  addNode() {
    const id = this.nodeCount++;
    this.adj.push([]);
    return id;
  }

  addTermWeights(u, capSource, capSink) {
    // Add capacity from Source -> u
    this.addEdge(this.source, u, capSource);
    // Add capacity from u -> Sink
    this.addEdge(u, this.sink, capSink);
  }

  addEdge(u, v, cap, revCap = 0) {
    // Forward edge
    this.adj[u].push(this.edges.length);
    this.edges.push({ to: v, cap: cap, flow: 0, rev: this.edges.length + 1 });

    // Backward edge
    this.adj[v].push(this.edges.length);
    this.edges.push({
      to: u,
      cap: revCap,
      flow: 0,
      rev: this.edges.length - 1,
    });
  }

  bfs(level) {
    level.fill(-1);
    level[this.source] = 0;
    const q = [this.source];
    let head = 0;
    while (head < q.length) {
      const u = q[head++];
      for (const idx of this.adj[u]) {
        const e = this.edges[idx];
        if (e.cap - e.flow > 0 && level[e.to] === -1) {
          level[e.to] = level[u] + 1;
          q.push(e.to);
        }
      }
    }
    return level[this.sink] !== -1;
  }

  maxFlow() {
    let flow = 0;
    const level = new Int32Array(this.nodeCount);
    const ptr = new Int32Array(this.nodeCount);
    const stack = [];

    while (this.bfs(level)) {
      ptr.fill(0);

      while (true) {
        // Start DFS from Source
        stack.length = 0;
        stack.push({ u: this.source, minCap: Infinity, edgeFrom: -1 });
        let pushed = 0;

        while (stack.length > 0) {
          const top = stack[stack.length - 1];
          const u = top.u;

          if (u === this.sink) {
            // Path found!
            pushed = top.minCap;
            break;
          }

          let found = false;
          // Iterate edges starting from ptr[u]
          for (let i = ptr[u]; i < this.adj[u].length; i++) {
            const id = this.adj[u][i];
            const e = this.edges[id];

            // If valid edge in level graph
            if (level[u] + 1 === level[e.to] && e.cap - e.flow > 0) {
              stack.push({
                u: e.to,
                minCap: Math.min(top.minCap, e.cap - e.flow),
                edgeFrom: id,
              });
              ptr[u] = i; // Keep pointer here for now
              found = true;
              break;
            }
          }

          if (!found) {
            // Dead end: Backtrack
            stack.pop();
            // CRITICAL FIX: If we backtrack, the PARENT must skip this edge next time.
            if (stack.length > 0) {
              const parent = stack[stack.length - 1];
              ptr[parent.u]++; // Advance parent's pointer past the failed edge
            }
          }
        }

        if (pushed === 0) break; // No more paths

        // Apply flow along the found path
        flow += pushed;
        for (let i = 1; i < stack.length; i++) {
          const id = stack[i].edgeFrom;
          this.edges[id].flow += pushed;
          const rev = this.edges[id].rev;
          this.edges[rev].flow -= pushed;
        }
      }
    }
    return flow;
  }

  isSourceReachable(u) {
    const visited = new Uint8Array(this.nodeCount);
    const q = [this.source];
    visited[this.source] = 1;
    let head = 0;

    while (head < q.length) {
      const curr = q[head++];
      if (curr === u) return true;
      for (const idx of this.adj[curr]) {
        const e = this.edges[idx];
        if (e.cap - e.flow > 0 && !visited[e.to]) {
          visited[e.to] = 1;
          q.push(e.to);
        }
      }
    }
    return false;
  }
}
