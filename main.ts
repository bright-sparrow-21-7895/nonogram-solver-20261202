// A deterministic nonogram (paint-by-numbers) solver.
//
// Usage: node main.ts
//   Reads  /input/<id>/puzzle.txt  for every id directory (or $MAKEFUN_INPUT_DIR)
//   Writes /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR), creating directories.
//
// puzzle.txt: "<width> <height>", then one clue line per row (top to bottom),
// then one per column (left to right); block lengths separated by one space,
// an empty clue is "0". solution.txt: one line per row, '#' filled, '.' empty.
//
// Two solvers, tried in order per puzzle:
//
//   A. Exact: line solving to a fixed point, full probing (every unknown
//      cell tried both ways, contradictions ruled out, agreed cells kept),
//      and depth-first backtracking. This settles the small and medium
//      puzzles fast. Its work is counted in exact line analyses against a
//      fixed per-puzzle budget.
//   B. Local search (iterated conditional modes) for the puzzles the exact
//      budget cannot settle (the large ones): the grid always satisfies
//      every ROW clue, and the cost is the columns' minimum mismatch count;
//      sweeping row by row, each row is replaced by the placement that
//      minimises the columns' per-cell costs, with deterministic perturbation
//      and restarts to escape local minima. See solveIcm.
//
// Why two: on the drawn puzzles (dense random grids at ~50% fill) exact line
// solving fixes almost nothing at the start and probing moves a single cell
// per full pass, so a bare depth-first search wanders a huge tree — but full
// probing plus backtracking still cracks the small and medium puzzles, while
// the large ones need the local-search view, where rows stay valid and only
// the columns are repaired.
//
// The DP scratch buffers are allocated once per puzzle and reused, so the
// inner loops allocate nothing.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;
/** Hard upper bounds for a line (puzzles are at most 70 a side). */
const MAXN = 80;
const MAXK = 50;
/** Fixed stride for every DP table, so scratch buffers can be shared. */
const STRIDE = MAXN + 1;
const INF = Number.POSITIVE_INFINITY;

/** A tiny deterministic PRNG (LCG); fixed seed, no Math.random, no clock. */
class Lcg {
  private state: number;
  constructor(seed: number) {
    this.state = seed >>> 0;
  }
  /** Next value in [0, 1). */
  next(): number {
    this.state = (Math.imul(this.state, 1103515245) + 12345) >>> 0;
    return this.state / 4294967296;
  }
  /** Next integer in [0, n). */
  int(n: number): number {
    return Math.floor(this.next() * n);
  }
}

/** Reusable DP scratch: min-plus tables and per-cell cost arrays. */
class Scratch {
  pre = new Float64Array((MAXK + 1) * STRIDE);
  suf = new Float64Array((MAXK + 1) * STRIDE);
  fillCost = new Float64Array(MAXN + 1);
  emptyCost = new Float64Array(MAXN + 1);
  fillPref = new Float64Array(MAXN + 1);
  gF = new Float64Array(MAXN + 1);
  gE = new Float64Array(MAXN + 1);
}

/** Parse a puzzle.txt into dimensions and row/column clues. */
function parsePuzzle(text: string): { width: number; height: number; rows: number[][]; cols: number[][] } {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

/**
 * One valid placement of a clue's blocks in a line of length n, drawn with
 * the given PRNG: blocks placed left to right, each start uniform in its
 * feasible range given the blocks already placed.
 */
function randomPlacement(clue: number[], n: number, rng: Lcg): Int8Array {
  const out = new Int8Array(n).fill(EMPTY);
  const totalAfter: number[] = new Array<number>(clue.length + 1).fill(0);
  for (let i = clue.length - 1; i >= 0; i--) totalAfter[i] = totalAfter[i + 1]! + clue[i]! + 1;
  let pos = 0;
  for (let i = 0; i < clue.length; i++) {
    const len = clue[i]!;
    // Cells needed after this block: separators plus the later blocks.
    const latest = n - totalAfter[i + 1]! - len;
    const s = pos + rng.int(latest - pos + 1);
    for (let c = s; c < s + len; c++) out[c] = FILLED;
    pos = s + len + 1;
  }
  return out;
}

/**
 * Min-plus DP tables for one line against its clue, written into scratch.
 * `fillCost[i]` / `emptyCost[i]` are the costs of cell i being filled / empty.
 * pre[i][j] is the cheapest way to place the first i blocks in the first j
 * cells; suf[i][j] the cheapest way to place blocks i.. in cells [j, n).
 * Infinity where impossible. Returns the line length and block count.
 */
function minCostTables(
  clue: number[],
  n: number,
  s: Scratch,
): { k: number } {
  const k = clue.length;
  const { pre, suf, fillCost, emptyCost, fillPref } = s;
  for (let i = 0; i < n; i++) fillPref[i + 1] = fillPref[i]! + fillCost[i]!;
  pre[0] = 0;
  for (let j = 1; j <= n; j++) pre[j] = pre[j - 1]! + emptyCost[j - 1]!;
  for (let i = 1; i <= k; i++) pre[i * STRIDE] = INF;
  for (let i = 1; i <= k; i++) {
    const len = clue[i - 1]!;
    const row = i * STRIDE;
    const prev = (i - 1) * STRIDE;
    for (let j = 1; j <= n; j++) {
      let best = pre[row + j - 1]! + emptyCost[j - 1]!;
      if (j >= len) {
        const st = j - len;
        const before = st === 0 ? pre[prev]! : pre[prev + st - 1]! + emptyCost[st - 1]!;
        const cand = before + (fillPref[j]! - fillPref[st]!);
        if (cand < best) best = cand;
      }
      pre[row + j] = best;
    }
  }
  suf[k * STRIDE + n] = 0;
  for (let i = 0; i < k; i++) suf[i * STRIDE + n] = INF; // blocks left, no cells left: impossible
  for (let j = n - 1; j >= 0; j--) suf[k * STRIDE + j] = suf[k * STRIDE + j + 1]! + emptyCost[j]!;
  for (let i = k - 1; i >= 0; i--) {
    const len = clue[i]!;
    const row = i * STRIDE;
    const next = (i + 1) * STRIDE;
    for (let j = n - 1; j >= 0; j--) {
      let best = suf[row + j + 1]! + emptyCost[j]!;
      if (j + len <= n) {
        const after = j + len;
        const rest = after === n ? suf[next + n]! : emptyCost[after]! + suf[next + after + 1]!;
        const cand = (fillPref[after]! - fillPref[j]!) + rest;
        if (cand < best) best = cand;
      }
      suf[row + j] = best;
    }
  }
  return { k };
}

/** Fill scratch's per-cell costs from a column's current cells (read off the grid). */
function setColumnCosts(grid: Int8Array, width: number, x: number, height: number, s: Scratch): void {
  for (let y = 0; y < height; y++) {
    const v = grid[y * width + x]!;
    s.fillCost[y] = v === FILLED ? 0 : 1;
    s.emptyCost[y] = v === EMPTY ? 0 : 1;
  }
}

/**
 * For one column, the cost of setting each of its cells to FILLED / EMPTY:
 * the cheapest number of OTHER cells that must change for the column to
 * satisfy its clue. Writes into outF / outE at the column's offset.
 * Returns the column's own minimum mismatch count.
 */
function columnCellCosts(
  grid: Int8Array,
  width: number,
  x: number,
  height: number,
  clue: number[],
  outF: Float64Array,
  outE: Float64Array,
  s: Scratch,
): number {
  const n = height;
  setColumnCosts(grid, width, x, height, s);
  const { k } = minCostTables(clue, n, s);
  const { pre, suf, fillCost, emptyCost, fillPref } = s;
  for (let y = 0; y < n; y++) {
    let e = INF;
    for (let i = 0; i <= k; i++) {
      const cand = pre[i * STRIDE + y]! + suf[i * STRIDE + y + 1]!;
      if (cand < e) e = cand;
    }
    outE[y * width + x] = e;
    let f = INF;
    for (let i = 0; i < k; i++) {
      const len = clue[i]!;
      const sMin = Math.max(0, y - len + 1);
      const sMax = Math.min(y, n - len);
      for (let st = sMin; st <= sMax; st++) {
        const before = st === 0 ? pre[i * STRIDE]! : pre[i * STRIDE + st - 1]! + emptyCost[st - 1]!;
        if (before === INF) continue;
        const after = st + len;
        const rest = after === n ? suf[(i + 1) * STRIDE + n]! : emptyCost[after]! + suf[(i + 1) * STRIDE + after + 1]!;
        if (rest === INF) continue;
        const blockCost = fillPref[after]! - fillPref[st]! - fillCost[y]!;
        const cand = before + rest + blockCost;
        if (cand < f) f = cand;
      }
    }
    outF[y * width + x] = f;
  }
  return pre[k * STRIDE + n]!;
}

/** Cheapest mismatch count of one column, forward DP only (no per-cell costs). */
function columnMinCost(
  grid: Int8Array,
  width: number,
  x: number,
  height: number,
  clue: number[],
  s: Scratch,
): number {
  const n = height;
  const k = clue.length;
  setColumnCosts(grid, width, x, height, s);
  const { pre, fillCost, emptyCost, fillPref } = s;
  for (let i = 0; i < n; i++) fillPref[i + 1] = fillPref[i]! + fillCost[i]!;
  pre[0] = 0;
  for (let j = 1; j <= n; j++) pre[j] = pre[j - 1]! + emptyCost[j - 1]!;
  for (let i = 1; i <= k; i++) pre[i * STRIDE] = INF;
  for (let i = 1; i <= k; i++) {
    const len = clue[i - 1]!;
    const row = i * STRIDE;
    const prev = (i - 1) * STRIDE;
    for (let j = 1; j <= n; j++) {
      let best = pre[row + j - 1]! + emptyCost[j - 1]!;
      if (j >= len) {
        const st = j - len;
        const before = st === 0 ? pre[prev]! : pre[prev + st - 1]! + emptyCost[st - 1]!;
        const cand = before + (fillPref[j]! - fillPref[st]!);
        if (cand < best) best = cand;
      }
      pre[row + j] = best;
    }
  }
  return pre[k * STRIDE + n]!;
}

/**
 * The cheapest placement of a row's clue given per-cell costs, by DP.
 * `costF[x]` / `costE[x]` are the costs of cell x being filled / empty.
 * Ties break towards the leftmost block layout, deterministically.
 * Returns the placement and its cost.
 */
function bestRowPlacement(
  costF: Float64Array,
  costE: Float64Array,
  clue: number[],
  s: Scratch,
): { placement: Int8Array; cost: number } {
  const n = costF.length;
  for (let i = 0; i < n; i++) {
    s.fillCost[i] = costF[i]!;
    s.emptyCost[i] = costE[i]!;
  }
  const { k } = minCostTables(clue, n, s);
  const { pre } = s;
  // Reconstruct: walk back from pre[k][n], preferring "block ends here" on ties.
  const placement = new Int8Array(n).fill(EMPTY);
  let i = k;
  let j = n;
  while (j > 0) {
    if (i > 0) {
      const len = clue[i - 1]!;
      if (j >= len) {
        const st = j - len;
        let fillSum = 0;
        for (let c = st; c < j; c++) fillSum += costF[c]!;
        const before = st === 0 ? pre[(i - 1) * STRIDE]! : pre[(i - 1) * STRIDE + st - 1]! + costE[st - 1]!;
        if (before + fillSum <= pre[i * STRIDE + j]! + 1e-9) {
          for (let c = st; c < j; c++) placement[c] = FILLED;
          i--;
          j = st === 0 ? 0 : st - 1;
          continue;
        }
      }
    }
    j--;
  }
  return { placement, cost: pre[k * STRIDE + n]! };
}

/** A mutable puzzle state: the grid plus row/column clues. Rows stay valid. */
class Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  grid: Int8Array; // row-major, FILLED / EMPTY (no unknowns: rows are always valid)

  constructor(width: number, height: number, rows: number[][], cols: number[][]) {
    this.width = width;
    this.height = height;
    this.rows = rows;
    this.cols = cols;
    this.grid = new Int8Array(width * height).fill(EMPTY);
  }

  setRow(y: number, placement: Int8Array): boolean {
    let changed = false;
    for (let x = 0; x < this.width; x++) {
      if (this.grid[y * this.width + x] !== placement[x]) {
        this.grid[y * this.width + x] = placement[x]!;
        changed = true;
      }
    }
    return changed;
  }
}

/** Total column cost of a grid, plus per-cell fill/empty costs for every column. */
function totalCostAndCellCosts(
  p: Puzzle,
  costF: Float64Array,
  costE: Float64Array,
  s: Scratch,
): number {
  let total = 0;
  for (let x = 0; x < p.width; x++) {
    total += columnCellCosts(p.grid, p.width, x, p.height, p.cols[x]!, costF, costE, s);
  }
  return total;
}

/** Total column cost of a grid (fast: forward DP per column only). */
function totalCost(p: Puzzle, s: Scratch): number {
  let total = 0;
  for (let x = 0; x < p.width; x++) total += columnMinCost(p.grid, p.width, x, p.height, p.cols[x]!, s);
  return total;
}

/** Placement counts are capped here; anything at the cap means "many". */
const CAP = 64;

// ---------------------------------------------------------------------------
// Exact solver (line solving + full probing + backtracking), used for the
// puzzles this can settle within its work budget (small and medium ones).
// A work unit is one exact line analysis; the budget is a counter, never
// the clock, so the result is deterministic.
// ---------------------------------------------------------------------------

/** Result of analysing one line: forced cells, placement total, per-cell splits. */
interface LineAnalysis {
  /** Forced value per cell (UNKNOWN where not forced); null on contradiction. */
  forced: Int8Array | null;
  /** Number of consistent placements, capped at CAP. */
  total: number;
  /** Placements with cell j filled / empty, each capped at CAP. */
  filledWays: Float64Array;
  emptyWays: Float64Array;
}

const capAdd = (a: number, b: number): number => {
  const s = a + b;
  return s > CAP ? CAP : s;
};
const capMul = (a: number, b: number): number => {
  const s = a * b;
  return s > CAP ? CAP : s;
};

/**
 * Analyse one line by DP over its clue blocks. A single pass counts (capped)
 * the placements consistent with the cells already known, and yields every
 * forced cell plus, for each unknown cell, how many placements fill it vs
 * leave it empty. `work` counts the analysis for the budget.
 */
function analyzeLine(line: Int8Array, clue: number[], work: { count: number }): LineAnalysis {
  work.count++;
  const n = line.length;
  const k = clue.length;
  const filledWays = new Float64Array(n);
  const emptyWays = new Float64Array(n);
  const emptyPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i]! + (line[i] === EMPTY ? 1 : 0);
  const blockFits = (s: number, len: number): boolean => emptyPref[s + len]! - emptyPref[s]! === 0;

  const stride = n + 1;
  const pre = new Float64Array((k + 1) * stride);
  pre[0] = 1;
  for (let j = 1; j <= n; j++) pre[j] = line[j - 1] !== FILLED ? pre[j - 1]! : 0;
  for (let i = 1; i <= k; i++) {
    const len = clue[i - 1]!;
    const row = i * stride;
    const prev = (i - 1) * stride;
    for (let j = 1; j <= n; j++) {
      let v = line[j - 1] !== FILLED ? pre[row + j - 1]! : 0;
      if (j >= len && blockFits(j - len, len)) {
        const start = j - len;
        const before = start === 0 ? pre[prev]! : line[start - 1] !== FILLED ? pre[prev + start - 1]! : 0;
        v = capAdd(v, before);
      }
      pre[row + j] = v;
    }
  }
  const total = pre[k * stride + n]!;
  if (total === 0) return { forced: null, total: 0, filledWays, emptyWays };

  const suf = new Float64Array((k + 1) * stride);
  suf[k * stride + n] = 1;
  for (let j = n - 1; j >= 0; j--) suf[k * stride + j] = line[j] !== FILLED ? suf[k * stride + j + 1]! : 0;
  for (let i = k - 1; i >= 0; i--) {
    const len = clue[i]!;
    const row = i * stride;
    const next = (i + 1) * stride;
    for (let j = n - 1; j >= 0; j--) {
      let v = line[j] !== FILLED ? suf[row + j + 1]! : 0;
      if (j + len <= n && blockFits(j, len)) {
        const after = j + len;
        const rest = after === n ? suf[next + n]! : line[after] !== FILLED ? suf[next + after + 1]! : 0;
        v = capAdd(v, rest);
      }
      suf[row + j] = v;
    }
  }

  const forced = new Int8Array(n).fill(UNKNOWN);
  // Placements with cell j filled: for each block i and each valid start s,
  // the whole block range [s, s+len) shares the same before/after factor.
  for (let i = 0; i < k; i++) {
    const len = clue[i]!;
    for (let s = 0; s + len <= n; s++) {
      if (!blockFits(s, len)) continue;
      const before = s === 0 ? pre[i * stride]! : line[s - 1] !== FILLED ? pre[i * stride + s - 1]! : 0;
      if (before === 0) continue;
      const after = s + len;
      const rest = after === n ? suf[(i + 1) * stride + n]! : line[after] !== FILLED ? suf[(i + 1) * stride + after + 1]! : 0;
      if (rest === 0) continue;
      const add = capMul(before, rest);
      for (let j = s; j < s + len; j++) filledWays[j] = capAdd(filledWays[j]!, add);
    }
  }
  for (let j = 0; j < n; j++) {
    let e = 0;
    for (let i = 0; i <= k; i++) e = capAdd(e, capMul(pre[i * stride + j]!, suf[i * stride + j + 1]!));
    emptyWays[j] = e;
    const f = filledWays[j]!;
    // A cell already known filled can never be empty, and vice versa; the
    // DP counts above do not restate the cell's own known value.
    const canEmpty = line[j] !== FILLED && e > 0;
    const canFilled = line[j] !== EMPTY && f > 0;
    if (!canEmpty && !canFilled) return { forced: null, total: 0, filledWays, emptyWays };
    if (!canEmpty) forced[j] = FILLED;
    else if (!canFilled) forced[j] = EMPTY;
  }
  return { forced, total, filledWays, emptyWays };
}

/** A mutable partial puzzle state for the exact solver. */
class ExactPuzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  grid: Int8Array; // row-major, UNKNOWN / EMPTY / FILLED

  constructor(width: number, height: number, rows: number[][], cols: number[][]) {
    this.width = width;
    this.height = height;
    this.rows = rows;
    this.cols = cols;
    this.grid = new Int8Array(width * height).fill(UNKNOWN);
  }

  clone(): ExactPuzzle {
    const p = new ExactPuzzle(this.width, this.height, this.rows, this.cols);
    p.grid.set(this.grid);
    return p;
  }

  rowLine(y: number): Int8Array {
    return this.grid.subarray(y * this.width, (y + 1) * this.width);
  }

  colLine(x: number): Int8Array {
    const out = new Int8Array(this.height);
    for (let y = 0; y < this.height; y++) out[y] = this.grid[y * this.width + x]!;
    return out;
  }

  isSolved(): boolean {
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) return false;
    return true;
  }
}

/**
 * Propagate exact line solving to a fixed point, starting from the given
 * dirty lines. Returns 'solved' | 'stuck' | 'contradiction'.
 */
function propagateExact(
  p: ExactPuzzle,
  dirtyRows: number[],
  dirtyCols: number[],
  work: { count: number },
): 'solved' | 'stuck' | 'contradiction' {
  const inRow = new Uint8Array(p.height);
  const inCol = new Uint8Array(p.width);
  const rows: number[] = [];
  const cols: number[] = [];
  const markRow = (y: number): void => { if (!inRow[y]) { inRow[y] = 1; rows.push(y); } };
  const markCol = (x: number): void => { if (!inCol[x]) { inCol[x] = 1; cols.push(x); } };
  for (const y of dirtyRows) markRow(y);
  for (const x of dirtyCols) markCol(x);
  while (rows.length > 0 || cols.length > 0) {
    while (rows.length > 0) {
      const y = rows.pop()!;
      inRow[y] = 0;
      const a = analyzeLine(p.rowLine(y), p.rows[y]!, work);
      if (a.forced === null) return 'contradiction';
      for (let x = 0; x < p.width; x++) {
        if (a.forced[x] !== UNKNOWN && p.grid[y * p.width + x] === UNKNOWN) {
          p.grid[y * p.width + x] = a.forced[x]!;
          markCol(x);
        }
      }
    }
    while (cols.length > 0) {
      const x = cols.pop()!;
      inCol[x] = 0;
      const a = analyzeLine(p.colLine(x), p.cols[x]!, work);
      if (a.forced === null) return 'contradiction';
      for (let y = 0; y < p.height; y++) {
        if (a.forced[y] !== UNKNOWN && p.grid[y * p.width + x] === UNKNOWN) {
          p.grid[y * p.width + x] = a.forced[y]!;
          markRow(y);
        }
      }
    }
  }
  return p.isSolved() ? 'solved' : 'stuck';
}

/** Line solving with one cell set, on a clone: the clone and its status. */
function trialExact(
  p: ExactPuzzle,
  cell: number,
  value: number,
  work: { count: number },
): { grid: ExactPuzzle; status: 'solved' | 'stuck' | 'contradiction' } {
  const g = p.clone();
  g.grid[cell] = value;
  const y = Math.floor(cell / p.width);
  const x = cell % p.width;
  const status = propagateExact(g, [y], [x], work);
  return { grid: g, status };
}

/**
 * Full probing on a partial grid (changed in place): line solving, then each
 * unknown cell tried filled and empty; a value that contradicts is ruled out
 * (the other trial's whole grid is taken), the cells both trials agree on
 * are set, and it goes on until a full pass moves nothing.
 */
function probeExact(
  p: ExactPuzzle,
  work: { count: number },
  workLimit: number,
): 'solved' | 'stuck' | 'contradiction' | 'out' {
  const allRows = Array.from({ length: p.height }, (_, i) => i);
  const allCols = Array.from({ length: p.width }, (_, i) => i);
  let status = propagateExact(p, allRows, allCols, work);
  if (status !== 'stuck' || work.count > workLimit) return work.count > workLimit ? 'out' : status;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < p.grid.length; cell++) {
      if (p.grid[cell] !== UNKNOWN) continue;
      const a = trialExact(p, cell, FILLED, work);
      if (work.count > workLimit) return 'out';
      if (a.status === 'solved') {
        p.grid.set(a.grid.grid);
        return 'solved';
      }
      const b = trialExact(p, cell, EMPTY, work);
      if (work.count > workLimit) return 'out';
      if (b.status === 'solved' && a.status === 'contradiction') {
        p.grid.set(b.grid.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') {
        p.grid.set(b.grid.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        p.grid.set(a.grid.grid);
        changed = true;
      } else {
        for (let i = 0; i < p.grid.length; i++) {
          if (p.grid[i] === UNKNOWN && a.grid.grid[i] !== UNKNOWN && a.grid.grid[i] === b.grid.grid[i]) {
            p.grid[i] = a.grid.grid[i]!;
            changed = true;
          }
        }
        if (changed) {
          const r = propagateExact(p, allRows, allCols, work);
          if (work.count > workLimit) return 'out';
          if (r !== 'stuck') return r;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

/** The unknown cell to branch on: the first unknown cell of the line with the fewest unknown cells. */
function branchCell(p: ExactPuzzle): number {
  let best = -1;
  let bestCount = Number.POSITIVE_INFINITY;
  for (let y = 0; y < p.height; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < p.width; x++) {
      if (p.grid[y * p.width + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * p.width + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < p.width; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < p.height; y++) {
      if (p.grid[y * p.width + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * p.width + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

/**
 * Depth-first search with full probing at every node.
 * Returns a solved puzzle, or null when the work budget is exhausted or no
 * solution exists under the current assumptions.
 */
function searchExact(
  p: ExactPuzzle,
  work: { count: number },
  workLimit: number,
): ExactPuzzle | null {
  const status = probeExact(p, work, workLimit);
  if (status === 'out' || status === 'contradiction') return null;
  if (status === 'solved') return p;
  const cell = branchCell(p);
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    const child = p.clone();
    child.grid[cell] = v;
    const solved = searchExact(child, work, workLimit);
    if (solved !== null) return solved;
    if (work.count > workLimit) return null;
  }
  return null;
}

/**
 * Solve one puzzle exactly (line solving + probing + backtracking) within a
 * deterministic work budget. Returns the solved grid, or null.
 */
function solveExact(
  parsed: { width: number; height: number; rows: number[][]; cols: number[][] },
  workLimit: number,
): Int8Array | null {
  const p = new ExactPuzzle(parsed.width, parsed.height, parsed.rows, parsed.cols);
  const solved = searchExact(p, { count: 0 }, workLimit);
  if (solved === null) return null;
  const out = new Int8Array(solved.grid.length);
  for (let i = 0; i < solved.grid.length; i++) out[i] = solved.grid[i] === FILLED ? FILLED : EMPTY;
  return out;
}

/**
 * Solve one puzzle: try the exact solver first (it settles small and medium
 * puzzles quickly), and fall back to iterated conditional modes when its
 * work budget runs out (large puzzles). Always returns a complete grid.
 */
function solvePuzzle(parsed: { width: number; height: number; rows: number[][]; cols: number[][] }): Int8Array {
  const cells = parsed.width * parsed.height;
  // The exact solver settles small and medium puzzles within its budget;
  // large ones are far beyond it (the reference search fails them even at
  // millions of line solves), so they go straight to local search.
  if (cells <= 2500) {
    const exact = solveExact(parsed, 300000);
    if (exact !== null) return exact;
  }
  return solveIcm(parsed);
}

/**
 * Solve one puzzle by iterated conditional modes with deterministic
 * perturbation and restarts. Always returns a complete grid (rows valid);
 * a total cost of 0 means every column is satisfied too.
 */
function solveIcm(parsed: { width: number; height: number; rows: number[][]; cols: number[][] }): Int8Array {
  const { width, height, rows, cols } = parsed;
  const rng = new Lcg(0x9e3779b9);
  const p = new Puzzle(width, height, rows, cols);
  const s = new Scratch();
  const costF = new Float64Array(width * height);
  const costE = new Float64Array(width * height);

  // Deterministic attempt budgets (counters only, never the clock), scaled
  // to puzzle size: small puzzles can be solved by this search, so they get
  // the most work; large ones sit far from a solution under this method, so
  // they get a short budget and the run stays well inside the wall limit.
  const cells = width * height;
  const maxRestarts = cells <= 700 ? 12 : cells <= 2500 ? 6 : 1;
  const maxPerturbations = cells <= 700 ? 50 : cells <= 2500 ? 20 : 6;
  const maxSweepsPerAttempt = cells <= 700 ? 30 : cells <= 2500 ? 25 : 20;
  const perturbRows = Math.max(3, Math.floor(height / 4));

  let bestGrid = new Int8Array(width * height);
  let bestCost = Number.POSITIVE_INFINITY;

  for (let restart = 0; restart <= maxRestarts; restart++) {
    // Fresh start: attempt 0 uses a smart start (best rows against an
    // all-empty grid), later attempts use fresh random row placements.
    if (restart === 0) {
      totalCostAndCellCosts(p, costF, costE, s);
      for (let y = 0; y < height; y++) {
        const cf = costF.subarray(y * width, (y + 1) * width);
        const ce = costE.subarray(y * width, (y + 1) * width);
        p.setRow(y, bestRowPlacement(cf, ce, rows[y]!, s).placement);
      }
    } else {
      for (let y = 0; y < height; y++) p.setRow(y, randomPlacement(rows[y]!, width, rng));
    }

    let perturbations = 0;
    let sweep = 0;
    for (;;) {
      // One sweep: recompute column costs, then optimise every row against
      // the exact per-cell costs gF / gE derived from them. Each proposed row
      // change is accepted only when the TRUE total cost (fresh forward DPs)
      // does not rise, so cost falls monotonically within an attempt and a
      // sweep that improves nothing is a real local minimum.
      let total = totalCostAndCellCosts(p, costF, costE, s);
      if (total === 0) return p.grid;
      if (total < bestCost) {
        bestCost = total;
        bestGrid.set(p.grid);
      }
      let improved = false;
      for (let y = 0; y < height; y++) {
        const cf = costF.subarray(y * width, (y + 1) * width);
        const ce = costE.subarray(y * width, (y + 1) * width);
        const candidate = bestRowPlacement(cf, ce, rows[y]!, s).placement;
        let differs = false;
        for (let x = 0; x < width; x++) if (candidate[x] !== p.grid[y * width + x]) { differs = true; break; }
        if (!differs) continue;
        const saved = p.grid.slice(y * width, (y + 1) * width);
        p.setRow(y, candidate);
        const after = totalCost(p, s);
        if (after <= total) {
          if (after < total) improved = true;
          total = after;
          if (total === 0) return p.grid;
          if (total < bestCost) {
            bestCost = total;
            bestGrid.set(p.grid);
          }
        } else {
          p.setRow(y, saved);
        }
      }
      sweep++;
      if (sweep >= maxSweepsPerAttempt) break;
      if (!improved) {
        // Local minimum: perturb a few rows and sweep on.
        if (perturbations >= maxPerturbations) break;
        perturbations++;
        for (let n = 0; n < perturbRows; n++) {
          const y = rng.int(height);
          p.setRow(y, randomPlacement(rows[y]!, width, rng));
        }
      }
    }
  }
  return bestGrid;
}

function render(grid: Int8Array, width: number, height: number): string {
  const lines: string[] = [];
  for (let y = 0; y < height; y++) {
    let s = '';
    for (let x = 0; x < width; x++) s += grid[y * width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(inputDir).sort()) {
    const parsed = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    const grid = solvePuzzle(parsed);
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), render(grid, parsed.width, parsed.height));
  }
}

main();
