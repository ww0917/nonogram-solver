// Nonogram solver: exact line propagation by dynamic programming over
// placements, probing (try a cell both ways, keep forced conclusions),
// and depth-first backtracking under fixed work budgets.
// Node 22, stdlib only. Deterministic: no clock, no randomness, and no
// input other than the puzzle files influences the output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const CAP = 1e12;
const DEBUG = process.env.NONO_DEBUG === '1';

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// Line solver: for one line (clue blocks, known cells 0 unknown / 1 filled /
// 2 empty) counts placements with forward/backward DP and derives, per cell,
// whether filled / empty is possible and (capped) in how many placements.
// pref[i][j]: ways to place blocks 0..j-1 in cells [0..i).
// suff[i][j]: ways to place blocks j..k-1 in cells [i..n).
class LineSolver {
  constructor(maxN, maxK) {
    this.S = maxK + 1;
    this.pref = new Float64Array((maxN + 1) * (maxK + 1));
    this.suff = new Float64Array((maxN + 1) * (maxK + 1));
    this.pe = new Int32Array(maxN + 1);
    this.forced = new Int8Array(maxN);
    this.fillCnt = new Float64Array(maxN);
  }

  // Returns total number of consistent placements (0 = contradiction),
  // and writes forced cells (0 unknown / 1 filled / 2 empty) into
  // this.forced and capped fill counts into this.fillCnt.
  solve(clue, known, n) {
    const k = clue.length;
    const S = this.S;
    const pref = this.pref;
    const suff = this.suff;
    const pe = this.pe;
    pe[0] = 0;
    for (let i = 0; i < n; i++) pe[i + 1] = pe[i] + (known[i] === 2 ? 1 : 0);
    const noEmpty = (s, e) => pe[e] - pe[s] === 0;

    for (let i = 0; i <= n; i++) {
      const base = i * S;
      for (let j = 0; j <= k; j++) {
        pref[base + j] = 0;
        suff[base + j] = 0;
      }
    }
    pref[0] = 1;
    for (let i = 1; i <= n; i++) {
      for (let j = 0; j <= k; j++) {
        let v = 0;
        if (known[i - 1] !== 1) v = Math.min(CAP, v + pref[(i - 1) * S + j]);
        if (j > 0) {
          const b = clue[j - 1];
          const s = i - b;
          if (s >= 0 && noEmpty(s, i)) {
            if (s === 0) {
              if (j === 1) v = Math.min(CAP, v + 1);
            } else if (known[s - 1] !== 1) {
              v = Math.min(CAP, v + pref[(s - 1) * S + j - 1]);
            }
          }
        }
        pref[i * S + j] = v;
      }
    }

    suff[n * S + k] = 1;
    for (let i = n - 1; i >= 0; i--) {
      for (let j = k; j >= 0; j--) {
        let v = 0;
        if (known[i] !== 1) v = Math.min(CAP, v + suff[(i + 1) * S + j]);
        if (j < k) {
          const b = clue[j];
          const e = i + b;
          if (e <= n && noEmpty(i, e)) {
            if (e === n) {
              if (j === k - 1) v = Math.min(CAP, v + 1);
            } else if (known[e] !== 1) {
              v = Math.min(CAP, v + suff[(e + 1) * S + j + 1]);
            }
          }
        }
        suff[i * S + j] = v;
      }
    }

    const total = pref[n * S + k];

    const fillCnt = this.fillCnt;
    for (let p = 0; p < n; p++) fillCnt[p] = 0;
    for (let j = 0; j < k; j++) {
      const b = clue[j];
      for (let s = 0; s + b <= n; s++) {
        const e = s + b;
        if (!noEmpty(s, e)) continue;
        const before =
          s === 0 ? (j === 0 ? 1 : 0) : known[s - 1] !== 1 ? pref[(s - 1) * S + j] : 0;
        if (!before) continue;
        let after;
        if (e === n) {
          if (j !== k - 1) continue;
          after = 1;
        } else {
          if (known[e] === 1) continue;
          after = suff[(e + 1) * S + j + 1];
          if (!after) continue;
        }
        const add = Math.min(CAP, before * after);
        for (let p = s; p < e; p++) fillCnt[p] = Math.min(CAP, fillCnt[p] + add);
      }
    }

    const forced = this.forced;
    for (let p = 0; p < n; p++) {
      let ec = 0;
      if (known[p] !== 1) {
        for (let j = 0; j <= k; j++) {
          const fv = pref[p * S + j];
          if (!fv) continue;
          const bv = suff[(p + 1) * S + j];
          if (!bv) continue;
          ec = Math.min(CAP, ec + Math.min(CAP, fv * bv));
        }
      }
      const fc = fillCnt[p];
      forced[p] = fc > 0 && ec === 0 ? 1 : fc === 0 && ec > 0 ? 2 : 0;
    }
    return total;
  }
}

// Per-puzzle solving state.
class PuzzleSolver {
  constructor(puzzle) {
    this.w = puzzle.width;
    this.h = puzzle.height;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    let maxK = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) if (c.length > maxK) maxK = c.length;
    this.ls = new LineSolver(Math.max(this.w, this.h), maxK);
    this.rowKnown = new Int8Array(Math.max(this.w, this.h));
    this.colKnown = new Int8Array(Math.max(this.w, this.h));
    this.work = 0;
    // Fixed work budget per puzzle. Puzzles either solve within a few
    // thousand line solves or not at all (verified: a 44x43 practice
    // puzzle stayed unsolved at 3,000,000), so a modest cap keeps the
    // whole set well inside the 60 s wall while failing fast on the hard
    // ones instead of burning the budget.
    this.workLimit = 50000;
    this.probeBudget = 800;
  }

  // Propagate lines in the queue (line ids: 0..h-1 rows, h..h+w-1 cols)
  // to a fixed point. Returns 'ok' or 'contra'.
  propagate(grid, queue) {
    const { w, h, rows, cols, ls } = this;
    const inQ = new Uint8Array(h + w);
    for (const id of queue) inQ[id] = 1;
    let head = 0;
    while (head < queue.length) {
      const id = queue[head++];
      inQ[id] = 0;
      if (id < h) {
        const y = id;
        for (let x = 0; x < w; x++) this.rowKnown[x] = grid[y * w + x];
        const total = ls.solve(rows[y], this.rowKnown, w);
        this.work++;
        if (total === 0) return 'contra';
        const forced = ls.forced;
        for (let x = 0; x < w; x++) {
          const f = forced[x];
          if (f && grid[y * w + x] === 0) {
            grid[y * w + x] = f;
            const cid = h + x;
            if (!inQ[cid]) {
              inQ[cid] = 1;
              queue.push(cid);
            }
          }
        }
      } else {
        const x = id - h;
        for (let y = 0; y < h; y++) this.colKnown[y] = grid[y * w + x];
        const total = ls.solve(cols[x], this.colKnown, h);
        this.work++;
        if (total === 0) return 'contra';
        const forced = ls.forced;
        for (let y = 0; y < h; y++) {
          const f = forced[y];
          if (f && grid[y * w + x] === 0) {
            grid[y * w + x] = f;
            if (!inQ[y]) {
              inQ[y] = 1;
              queue.push(y);
            }
          }
        }
      }
    }
    return 'ok';
  }

  allLines() {
    const q = [];
    for (let i = 0; i < this.h + this.w; i++) q.push(i);
    return q;
  }

  isSolved(grid) {
    for (let i = 0; i < grid.length; i++) if (grid[i] === 0) return false;
    return true;
  }

  // Pick a branch cell: in the line with the fewest unknown cells, the
  // cell whose fill ratio is closest to one half. Returns
  // { idx, row, col, order } or null when solved.
  pickBranch(grid) {
    const { w, h, rows, cols, ls } = this;
    let bestLine = -1;
    let bestUnknown = Infinity;
    let bestIsRow = true;
    for (let y = 0; y < h; y++) {
      let u = 0;
      for (let x = 0; x < w; x++) if (grid[y * w + x] === 0) u++;
      if (u > 0 && u < bestUnknown) {
        bestUnknown = u;
        bestLine = y;
        bestIsRow = true;
      }
    }
    for (let x = 0; x < w; x++) {
      let u = 0;
      for (let y = 0; y < h; y++) if (grid[y * w + x] === 0) u++;
      if (u > 0 && u < bestUnknown) {
        bestUnknown = u;
        bestLine = x;
        bestIsRow = false;
      }
    }
    if (bestLine < 0) return null;
    let total;
    let fillCnt;
    let n;
    if (bestIsRow) {
      const y = bestLine;
      for (let x = 0; x < w; x++) this.rowKnown[x] = grid[y * w + x];
      total = ls.solve(rows[y], this.rowKnown, w);
      this.work++;
      fillCnt = ls.fillCnt;
      n = w;
    } else {
      const x = bestLine;
      for (let y = 0; y < h; y++) this.colKnown[y] = grid[y * w + x];
      total = ls.solve(cols[x], this.colKnown, h);
      this.work++;
      fillCnt = ls.fillCnt;
      n = h;
    }
    if (total === 0) return null;
    let bestCell = -1;
    let bestScore = Infinity;
    let bestFilledFirst = true;
    for (let i = 0; i < n; i++) {
      const idx = bestIsRow ? bestLine * w + i : i * w + bestLine;
      if (grid[idx] !== 0) continue;
      const ratio = fillCnt[i] / total;
      const score = Math.abs(ratio - 0.5);
      if (score < bestScore) {
        bestScore = score;
        bestCell = idx;
        bestFilledFirst = ratio >= 0.5;
      }
    }
    if (bestCell < 0) return null;
    const row = Math.floor(bestCell / w);
    const col = bestCell % w;
    return {
      idx: bestCell,
      row,
      col,
      order: bestFilledFirst ? [1, 2] : [2, 1],
      isRow: bestIsRow,
      line: bestLine,
    };
  }

  // One probing round over the branch line: try each unknown cell of that
  // line both ways, propagate, keep forced conclusions. Returns
  // 'solved' | 'progress' | 'none'. Mutates grid on progress/solved.
  probe(grid) {
    const { w, h } = this;
    const br = this.pickBranch(grid);
    if (!br) return this.isSolved(grid) ? 'solved' : 'none';
    const cells = [];
    if (br.isRow) {
      for (let x = 0; x < w; x++) {
        const idx = br.line * w + x;
        if (grid[idx] === 0) cells.push(idx);
      }
    } else {
      for (let y = 0; y < h; y++) {
        const idx = y * w + br.line;
        if (grid[idx] === 0) cells.push(idx);
      }
    }
    let probes = 0;
    for (const idx of cells) {
      if (probes >= this.probeBudget || this.work > this.workLimit) return 'none';
      const row = Math.floor(idx / w);
      const col = idx % w;
      const grids = [];
      let contradiction = 0;
      let solvedGrid = null;
      for (const v of [1, 2]) {
        const g = grid.slice();
        g[idx] = v;
        probes++;
        const st = this.propagate(g, [row, h + col]);
        if (st === 'contra') {
          contradiction = v;
          break;
        }
        if (this.isSolved(g)) {
          solvedGrid = g;
          break;
        }
        grids.push(g);
      }
      if (solvedGrid) {
        grid.set(solvedGrid);
        return 'solved';
      }
      if (contradiction) {
        const forced = contradiction === 1 ? 2 : 1;
        grid[idx] = forced;
        const st = this.propagate(grid, [row, h + col]);
        if (st === 'contra') return 'none';
        return this.isSolved(grid) ? 'solved' : 'progress';
      }
      if (grids.length === 2) {
        let changed = false;
        const affected = new Set();
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === 0 && grids[0][i] !== 0 && grids[0][i] === grids[1][i]) {
            grid[i] = grids[0][i];
            affected.add(Math.floor(i / w));
            affected.add(h + (i % w));
            changed = true;
          }
        }
        if (changed) {
          const st = this.propagate(grid, [...affected]);
          if (st === 'contra') return 'none';
          return this.isSolved(grid) ? 'solved' : 'progress';
        }
      }
    }
    return 'none';
  }

  dfs(grid, queue, depth) {
    if (depth > 1000 || this.work > this.workLimit) return null;
    const st = this.propagate(grid, queue);
    if (st === 'contra') return null;
    if (this.isSolved(grid)) return grid;
    const br = this.pickBranch(grid);
    if (!br) return null;
    for (const v of br.order) {
      const g = grid.slice();
      g[br.idx] = v;
      const r = this.dfs(g, [br.row, this.h + br.col], depth + 1);
      if (r) return r;
      if (this.work > this.workLimit) return null;
    }
    return null;
  }

  solve() {
    const grid = new Int8Array(this.w * this.h);
    const st = this.propagate(grid, this.allLines());
    if (st === 'contra' || this.isSolved(grid)) return grid;
    for (let round = 0; round < 500; round++) {
      if (this.work > this.workLimit) break;
      const r = this.probe(grid);
      if (r === 'solved') return grid;
      if (r === 'none') break;
    }
    if (this.isSolved(grid)) return grid;
    const sol = this.dfs(grid, [], 0);
    if (sol) return sol;
    return grid;
  }
}

function gridText(grid, w, h) {
  const lines = [];
  for (let y = 0; y < h; y++) {
    let s = '';
    for (let x = 0; x < w; x++) s += grid[y * w + x] === 1 ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const pfile = join(I, id, 'puzzle.txt');
  let text;
  try {
    text = readFileSync(pfile, 'utf8');
  } catch {
    continue;
  }
  const puzzle = parsePuzzle(text);
  const solver = new PuzzleSolver(puzzle);
  const grid = solver.solve();
  if (DEBUG) {
    console.error(`${id} ${puzzle.width}x${puzzle.height} work=${solver.work} solved=${solver.isSolved(grid)}`);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(grid, puzzle.width, puzzle.height));
}
