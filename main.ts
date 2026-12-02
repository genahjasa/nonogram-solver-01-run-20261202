// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026"
// bounty (nonogram-solver-01-run-20261202), written in this build session.
//
// Strategy: an exact line solver (dynamic programming over block placements:
// every cell that is filled in all consistent completions of a line, or empty
// in all of them, is forced), propagated to a fixed point over rows and columns,
// then deterministic backtracking search. Search branches on the line with the
// fewest consistent placements (enumerated, at most 64) when one is tightly
// constrained, else on the most constrained unknown cell (filled first, then
// empty). The search budget is counted in line solves, never in wall-clock
// time, so two executions write the same bytes.
//
// Input:  $MAKEFUN_INPUT_DIR/<id>/puzzle.txt  ("<w> <h>", then one clue line per
//         row, then one per column; an empty clue is "0").
// Output: $MAKEFUN_OUTPUT_DIR/<id>/solution.txt (one line per row, '#' filled,
//         '.' empty). A puzzle the search does not finish is answered with its
//         partial grid (unknown cells empty): a valid answer worth 0 points.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

/** Reused scratch buffers for the line DP, sized to the puzzle's maxima. */
class LineScratch {
  canF: Uint8Array;
  canE: Uint8Array;
  badF: Int32Array;
  pre: Uint8Array;
  suf: Uint8Array;
  cnt: Int32Array;
  fillPos: Uint8Array;
  emptyPos: Uint8Array;

  constructor(maxN: number, maxM: number) {
    this.canF = new Uint8Array(maxN);
    this.canE = new Uint8Array(maxN);
    this.badF = new Int32Array(maxN + 1);
    const size = (maxN + 1) * (maxM + 1);
    this.pre = new Uint8Array(size);
    this.suf = new Uint8Array(size);
    this.cnt = new Int32Array(size);
    this.fillPos = new Uint8Array(maxN);
    this.emptyPos = new Uint8Array(maxN);
  }
}

/**
 * Exact line solve. `cells` holds the line's current states (-1 unknown,
 * 0 empty, 1 filled) and is updated in place with every forced cell.
 * `unknowns` is how many cells of the line are still unknown: when it is 0
 * the line only needs its consistency verified (a cheaper prefix DP).
 * Returns false when no completion of the line is consistent with the
 * known cells (a contradiction).
 *
 * Method: prefix DP pre[i][j] = the first j blocks fit in cells [0, i);
 * suffix DP suf[i][j] = blocks j.. fit in cells [i, n). A cell can be empty
 * when some split of the blocks around it is feasible; a cell can be filled
 * when some block covering it starts at a feasible position.
 */
function solveLine(
  clue: number[],
  cells: Int8Array,
  n: number,
  s: LineScratch,
  unknowns: number,
): boolean {
  const m = clue.length;
  const W = m + 1;
  const { canF, canE, badF, pre, suf, fillPos, emptyPos } = s;
  for (let i = 0; i < n; i++) {
    canF[i] = cells[i] !== EMPTY ? 1 : 0;
    canE[i] = cells[i] !== FILLED ? 1 : 0;
  }
  badF[0] = 0;
  for (let i = 0; i < n; i++) badF[i + 1] = badF[i] + (canF[i] ? 0 : 1);
  const region = (n + 1) * W;
  pre.fill(0, 0, region);
  pre[0] = 1;
  for (let i = 1; i <= n; i++) {
    const base = i * W;
    const prev = (i - 1) * W;
    pre[base] = pre[prev] && canE[i - 1] ? 1 : 0;
    for (let j = 1; j <= m; j++) {
      let v = canE[i - 1] && pre[prev + j] ? 1 : 0;
      const c = clue[j - 1];
      if (!v && i >= c && badF[i] - badF[i - c] === 0) {
        const st = i - c;
        if (st === 0 ? j === 1 : canE[st - 1] && pre[(st - 1) * W + (j - 1)]) {
          v = 1;
        }
      }
      pre[base + j] = v;
    }
  }
  if (!pre[n * W + m]) return false;
  if (unknowns === 0) return true;
  suf.fill(0, 0, region);
  suf[n * W + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * W;
    const next = (i + 1) * W;
    suf[base + m] = canE[i] && suf[next + m] ? 1 : 0;
    for (let j = m - 1; j >= 0; j--) {
      let v = canE[i] && suf[next + j] ? 1 : 0;
      const c = clue[j];
      if (!v && i + c <= n && badF[i + c] - badF[i] === 0) {
        const e = i + c;
        if (e === n ? j === m - 1 : canE[e] && suf[(e + 1) * W + (j + 1)]) {
          v = 1;
        }
      }
      suf[base + j] = v;
    }
  }
  for (let i = 0; i < n; i++) {
    emptyPos[i] = 0;
    if (canE[i]) {
      for (let j = 0; j <= m; j++) {
        if (pre[i * W + j] && suf[(i + 1) * W + j]) {
          emptyPos[i] = 1;
          break;
        }
      }
    }
  }
  fillPos.fill(0, 0, n);
  for (let j = 0; j < m; j++) {
    const c = clue[j];
    for (let st = 0; st + c <= n; st++) {
      if (badF[st + c] - badF[st] !== 0) continue;
      if (!(st === 0 ? j === 0 : canE[st - 1] && pre[(st - 1) * W + j])) {
        continue;
      }
      const e = st + c;
      if (!(e === n ? j === m - 1 : canE[e] && suf[(e + 1) * W + (j + 1)])) {
        continue;
      }
      for (let i = st; i < e; i++) fillPos[i] = 1;
    }
  }
  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) continue;
    if (!emptyPos[i] && !fillPos[i]) return false;
    if (fillPos[i] && !emptyPos[i]) cells[i] = FILLED;
    else if (emptyPos[i] && !fillPos[i]) cells[i] = EMPTY;
  }
  return true;
}

/** Number of consistent completions of a line, capped at `cap`. */
function countPlacements(
  clue: number[],
  cells: Int8Array,
  n: number,
  s: LineScratch,
  cap: number,
): number {
  const m = clue.length;
  const W = m + 1;
  const { canF, canE, badF, cnt } = s;
  for (let i = 0; i < n; i++) {
    canF[i] = cells[i] !== EMPTY ? 1 : 0;
    canE[i] = cells[i] !== FILLED ? 1 : 0;
  }
  badF[0] = 0;
  for (let i = 0; i < n; i++) badF[i + 1] = badF[i] + (canF[i] ? 0 : 1);
  const region = (n + 1) * W;
  cnt.fill(0, 0, region);
  cnt[0] = 1;
  for (let i = 1; i <= n; i++) {
    const base = i * W;
    const prev = (i - 1) * W;
    cnt[base] = canE[i - 1] ? cnt[prev] : 0;
    for (let j = 1; j <= m; j++) {
      let v = canE[i - 1] ? cnt[prev + j] : 0;
      const c = clue[j - 1];
      if (i >= c && badF[i] - badF[i - c] === 0) {
        const st = i - c;
        const add =
          st === 0 ? (j === 1 ? 1 : 0) : canE[st - 1] ? cnt[(st - 1) * W + (j - 1)] : 0;
        v += add;
        if (v > cap) v = cap;
      }
      cnt[base + j] = v;
    }
  }
  return cnt[n * W + m];
}

/**
 * Enumerate the line's consistent completions (as full 0/1 arrays), at most
 * `maxList` of them. Only called when countPlacements says there are few.
 */
function enumeratePlacements(
  clue: number[],
  cells: Int8Array,
  n: number,
  maxList: number,
): Int8Array[] {
  const out: Int8Array[] = [];
  const cur = new Int8Array(n);
  for (let i = 0; i < n; i++) cur[i] = cells[i] === FILLED ? FILLED : EMPTY;
  const m = clue.length;
  const rec = (j: number, lo: number): void => {
    if (out.length >= maxList) return;
    if (j === m) {
      for (let i = lo; i < n; i++) if (cells[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const c = clue[j];
    for (let st = lo; st + c <= n; st++) {
      // Gap cells [lo, st) must be empty-able; a known filled cell ends the run.
      let gapOk = true;
      for (let i = lo; i < st; i++) {
        if (cells[i] === FILLED) {
          gapOk = false;
          break;
        }
      }
      if (!gapOk) break;
      if (st > 0 && cells[st - 1] === FILLED) continue;
      let blockOk = true;
      for (let i = st; i < st + c; i++) {
        if (cells[i] === EMPTY) {
          blockOk = false;
          break;
        }
      }
      if (!blockOk) continue;
      for (let i = st; i < st + c; i++) cur[i] = FILLED;
      rec(j + 1, st + c + 1);
      for (let i = st; i < st + c; i++) {
        cur[i] = cells[i] === FILLED ? FILLED : EMPTY;
      }
      if (out.length >= maxList) return;
    }
  };
  rec(0, 0);
  return out;
}

class Solver {
  readonly w: number;
  readonly h: number;
  readonly rows: number[][];
  readonly cols: number[][];
  grid: Int8Array;
  rowUnknown: Int32Array;
  colUnknown: Int32Array;
  scratch: LineScratch;
  lineBuf: Int8Array;
  beforeBuf: Int8Array;
  dirtyRows: Uint8Array;
  dirtyCols: Uint8Array;
  nodes = 0;
  nodeLimit: number;
  aborted = false;

  constructor(p: Puzzle, nodeLimit: number) {
    this.w = p.width;
    this.h = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(p.width * p.height).fill(UNKNOWN);
    this.rowUnknown = new Int32Array(p.height).fill(p.width);
    this.colUnknown = new Int32Array(p.width).fill(p.height);
    const maxM = Math.max(
      0,
      ...p.rows.map((r) => r.length),
      ...p.cols.map((c) => c.length),
    );
    this.scratch = new LineScratch(Math.max(p.width, p.height), maxM);
    this.lineBuf = new Int8Array(Math.max(p.width, p.height));
    this.beforeBuf = new Int8Array(Math.max(p.width, p.height));
    this.dirtyRows = new Uint8Array(p.height).fill(1);
    this.dirtyCols = new Uint8Array(p.width).fill(1);
    this.nodeLimit = nodeLimit;
  }

  private setCell(x: number, y: number, v: number): void {
    const i = y * this.w + x;
    if (this.grid[i] === UNKNOWN) {
      this.rowUnknown[y]--;
      this.colUnknown[x]--;
    }
    this.grid[i] = v;
  }

  /**
   * Propagate to a fixed point, solving only lines marked dirty (the dirty
   * sets persist across search calls: a branch marks just the lines its
   * changed cells touch, so a search node costs a cascade, not a full sweep).
   * Returns 'solved' | 'stuck' | 'contradiction'.
   */
  propagate(): string {
    const dirtyRows = this.dirtyRows;
    const dirtyCols = this.dirtyCols;
    let changed = true;
    while (changed) {
      changed = false;
      for (let y = 0; y < this.h; y++) {
        if (!dirtyRows[y]) continue;
        dirtyRows[y] = 0;
        this.nodes++;
        if (this.nodes > this.nodeLimit) {
          this.aborted = true;
          return 'contradiction';
        }
        for (let x = 0; x < this.w; x++) {
          this.lineBuf[x] = this.grid[y * this.w + x];
        }
        this.beforeBuf.set(this.lineBuf.subarray(0, this.w));
        if (
          !solveLine(this.rows[y], this.lineBuf, this.w, this.scratch, this.rowUnknown[y])
        ) {
          return 'contradiction';
        }
        for (let x = 0; x < this.w; x++) {
          if (this.lineBuf[x] !== this.beforeBuf[x]) {
            this.setCell(x, y, this.lineBuf[x]);
            dirtyCols[x] = 1;
            changed = true;
          }
        }
      }
      for (let x = 0; x < this.w; x++) {
        if (!dirtyCols[x]) continue;
        dirtyCols[x] = 0;
        this.nodes++;
        if (this.nodes > this.nodeLimit) {
          this.aborted = true;
          return 'contradiction';
        }
        for (let y = 0; y < this.h; y++) {
          this.lineBuf[y] = this.grid[y * this.w + x];
        }
        this.beforeBuf.set(this.lineBuf.subarray(0, this.h));
        if (
          !solveLine(this.cols[x], this.lineBuf, this.h, this.scratch, this.colUnknown[x])
        ) {
          return 'contradiction';
        }
        for (let y = 0; y < this.h; y++) {
          if (this.lineBuf[y] !== this.beforeBuf[y]) {
            this.setCell(x, y, this.lineBuf[y]);
            dirtyRows[y] = 1;
            changed = true;
          }
        }
      }
    }
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] === UNKNOWN) return 'stuck';
    }
    return 'solved';
  }

  private pickCell(): number {
    let best = -1;
    let bestScore = Infinity;
    for (let y = 0; y < this.h; y++) {
      if (this.rowUnknown[y] === 0) continue;
      for (let x = 0; x < this.w; x++) {
        const i = y * this.w + x;
        if (this.grid[i] !== UNKNOWN) continue;
        const score = this.rowUnknown[y] + this.colUnknown[x];
        if (score < bestScore) {
          bestScore = score;
          best = i;
        }
      }
    }
    return best;
  }

  /** The row or column with the fewest consistent placements (>1), if small. */
  private pickBranchLine(): { isRow: boolean; index: number; count: number } | null {
    // Only the lines with the fewest unknown cells can have few placements:
    // count placements for at most the six most constrained of them, found
    // in one allocation-free pass.
    const topIsRow = new Uint8Array(6);
    const topIndex = new Int32Array(6);
    const topUnknown = new Int32Array(6).fill(1 << 30);
    let topN = 0;
    const consider = (isRow: boolean, index: number, unknown: number) => {
      if (unknown === 0) return;
      if (topN < 6 || unknown < topUnknown[topN - 1]) {
        let at = topN < 6 ? topN++ : topN - 1;
        while (at > 0 && unknown < topUnknown[at - 1]) {
          topIsRow[at] = topIsRow[at - 1];
          topIndex[at] = topIndex[at - 1];
          topUnknown[at] = topUnknown[at - 1];
          at--;
        }
        topIsRow[at] = isRow ? 1 : 0;
        topIndex[at] = index;
        topUnknown[at] = unknown;
      }
    };
    for (let y = 0; y < this.h; y++) consider(true, y, this.rowUnknown[y]);
    for (let x = 0; x < this.w; x++) consider(false, x, this.colUnknown[x]);
    let best: { isRow: boolean; index: number; count: number } | null = null;
    for (let t = 0; t < topN; t++) {
      const isRow = topIsRow[t] === 1;
      const index = topIndex[t];
      const clue = isRow ? this.rows[index] : this.cols[index];
      const n = isRow ? this.w : this.h;
      for (let i = 0; i < n; i++) {
        this.lineBuf[i] = isRow
          ? this.grid[index * this.w + i]
          : this.grid[i * this.w + index];
      }
      this.nodes++;
      const c = countPlacements(clue, this.lineBuf, n, this.scratch, 65);
      if (c > 1 && (best === null || c < best.count)) {
        best = { isRow, index, count: c };
      }
    }
    return best !== null && best.count <= 64 ? best : null;
  }

  private save(): {
    grid: Int8Array;
    row: Int32Array;
    col: Int32Array;
    dRow: Uint8Array;
    dCol: Uint8Array;
  } {
    return {
      grid: this.grid.slice(),
      row: this.rowUnknown.slice(),
      col: this.colUnknown.slice(),
      dRow: this.dirtyRows.slice(),
      dCol: this.dirtyCols.slice(),
    };
  }

  private restore(s: {
    grid: Int8Array;
    row: Int32Array;
    col: Int32Array;
    dRow: Uint8Array;
    dCol: Uint8Array;
  }): void {
    this.grid = s.grid;
    this.rowUnknown = s.row;
    this.colUnknown = s.col;
    this.dirtyRows = s.dRow;
    this.dirtyCols = s.dCol;
    // NOTE: nodes is deliberately NOT restored: the budget counts every line
    // solve of the whole puzzle, so backtracking cannot reset it.
    this.aborted = false;
  }

  /** Depth-first search from the current grid. Returns a solved grid or null. */
  search(): Int8Array | null {
    const status = this.propagate();
    if (status === 'solved') return this.grid;
    if (status === 'contradiction' || this.aborted) return null;

    const branch = this.pickBranchLine();
    if (branch !== null) {
      const clue = branch.isRow ? this.rows[branch.index] : this.cols[branch.index];
      const n = branch.isRow ? this.w : this.h;
      for (let i = 0; i < n; i++) {
        this.lineBuf[i] = branch.isRow
          ? this.grid[branch.index * this.w + i]
          : this.grid[i * this.w + branch.index];
      }
      const placements = enumeratePlacements(clue, this.lineBuf, n, 64);
      for (const placement of placements) {
        const saved = this.save();
        for (let i = 0; i < n; i++) {
          if (branch.isRow) {
            if (placement[i] !== this.grid[branch.index * this.w + i]) {
              this.setCell(i, branch.index, placement[i]);
              this.dirtyCols[i] = 1;
            }
          } else if (placement[i] !== this.grid[i * this.w + branch.index]) {
            this.setCell(branch.index, i, placement[i]);
            this.dirtyRows[i] = 1;
          }
        }
        const result = this.search();
        if (result !== null) return result;
        if (this.aborted) return null;
        this.restore(saved);
      }
      return null;
    }

    const cell = this.pickCell();
    if (cell < 0) return this.grid;
    const x = cell % this.w;
    const y = (cell / this.w) | 0;
    for (const v of [FILLED, EMPTY]) {
      const saved = this.save();
      this.setCell(x, y, v);
      this.dirtyRows[y] = 1;
      this.dirtyCols[x] = 1;
      const result = this.search();
      if (result !== null) return result;
      if (this.aborted) return null;
      this.restore(saved);
    }
    return null;
  }
}

/** Node budget for one puzzle, counted in line solves (deterministic). */
function nodeBudgetFor(p: Puzzle): number {
  const cells = p.width * p.height;
  return 10000 + 30 * cells;
}

function solvePuzzle(p: Puzzle): Int8Array {
  const solver = new Solver(p, nodeBudgetFor(p));
  const solved = solver.search();
  if (solved !== null) return solved;
  // Unfinished: answer the partial grid (unknown cells empty). Valid, 0 points.
  const out = solver.grid.slice();
  for (let i = 0; i < out.length; i++) if (out[i] === UNKNOWN) out[i] = EMPTY;
  return out;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
