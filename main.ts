// Nonogram solver (v2).
//
// Stage 1: exact line-consistency propagation (DP over a per-line block
// automaton) + depth-first search, as in v1. Solves the small/medium tiers.
// Stage 2 (puzzles stage 1 cannot finish): a CDCL SAT solver over a
// block-placement encoding of the clues (per line: exactly one start per
// block via a sequential-counter encoding, block ordering via "starts at or
// after" chain variables, cell coverage equivalence), seeded with phases and
// variable activities from a counting-DP belief-propagation pass.
// A grid is only written after an exact check that it satisfies every clue;
// otherwise the stage-1 partial grid is written (valid format).
// Fully deterministic: no clock, no randomness, no environment input; all
// budgets are work counters (search nodes / SAT conflicts).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Line automaton
// For a clue [c0..c(k-1)] the states are:
//   A_j   (0 <= j <= k): between blocks, the next block to place is j.
//   B_jr  (0 <= j < k, 1 <= r <= c_j): inside block j, r cells filled so far.
// Transitions:
//   A_j   --empty--> A_j ;  A_j --filled--> B_j1 (if j < k)
//   B_jr  --filled--> B_j(r+1) (if r < c_j)
//   B_jr  --empty--> A_(j+1) (if r == c_j)
// Accepting states: A_k and B_(k-1, c_{k-1}).
// ---------------------------------------------------------------------------
function buildAutomaton(clue) {
  // States are laid out block by block: A_0, B_0,1..B_0,c0, A_1, B_1,1..,
  // so both automaton transitions become shift-and-mask operations on a
  // bitset (see lineAnalyze).
  const k = clue.length;
  const aId = new Int32Array(k + 1);
  const bEnd = new Int32Array(k);
  let s = 0;
  for (let j = 0; j <= k; j++) {
    aId[j] = s++;
    if (j < k) { s += clue[j]; bEnd[j] = s - 1; }
  }
  const states = s;
  const bit = (i) => 1n << BigInt(i);
  const allBits = (1n << BigInt(states)) - 1n;
  let aBits = 0n;
  let bendBits = 0n;
  for (let j = 0; j <= k; j++) aBits |= bit(aId[j]);
  for (let j = 0; j < k; j++) bendBits |= bit(bEnd[j]);
  const acceptMask = bit(aId[k]) | (k > 0 ? bit(bEnd[k - 1]) : 0n);
  // Filled transition is +1 for every state except A_k and the B ends;
  // its forbidden targets are exactly A_1..A_k.
  const filledOkMask = allBits & ~(aBits ^ bit(aId[0]));
  const filledSourcesMask = allBits & ~bit(aId[k]) & ~bendBits;
  return {
    states, start: aId[0], startBit: bit(aId[0]), clue,
    aBits, bendBits, acceptMask, filledOkMask, filledSourcesMask,
  };
}

// Shared DP buffers (single-threaded, used sequentially). Fbuf/Bbuf hold
// per-position state bitsets for the line currently being analysed.
const MAXN = 72;
const Fbuf = new Array(MAXN + 1).fill(0n);
const Bbuf = new Array(MAXN + 1).fill(0n);

// ---------------------------------------------------------------------------
// Puzzle solver
// ---------------------------------------------------------------------------
class Solver {
  constructor(width, height, rowClues, colClues) {
    this.w = width;
    this.h = height;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.rowAuto = rowClues.map(buildAutomaton);
    this.colAuto = colClues.map(buildAutomaton);
    this.nodes = 0;
    this.nodeBudget = 0;
    this.aborted = false;
    this.inRow = new Uint8Array(height);
    this.inCol = new Uint8Array(width);
    this.canF = new Uint8Array(MAXN);
    this.canE = new Uint8Array(MAXN);
  }

  // Analyse one line with the bitset automaton DP. Fills canF/canE when
  // wantPoss. Returns 1 when the line has a valid completion, -1 otherwise.
  lineAnalyze(auto, grid, base, stride, n, wantCount, wantPoss) {
    const cellAt = (i) => grid[base + i * stride];
    Fbuf[0] = auto.startBit;
    for (let i = 0; i < n; i++) {
      const f = Fbuf[i];
      if (f === 0n) return -1;
      const cell = cellAt(i);
      let v = 0n;
      if (cell !== FILLED) v |= (f & auto.aBits) | ((f & auto.bendBits) << 1n);
      if (cell !== EMPTY) v |= (f << 1n) & auto.filledOkMask;
      Fbuf[i + 1] = v;
    }
    if ((Fbuf[n] & auto.acceptMask) === 0n) return -1;
    Bbuf[n] = auto.acceptMask;
    for (let i = n - 1; i >= 0; i--) {
      const cell = cellAt(i);
      const t = Bbuf[i + 1];
      let v = 0n;
      if (cell !== FILLED) v |= (t & auto.aBits) | ((t >> 1n) & auto.bendBits);
      if (cell !== EMPTY) v |= (t >> 1n) & auto.filledSourcesMask;
      Bbuf[i] = v;
    }
    if ((Bbuf[0] & auto.startBit) === 0n) return -1;
    if (wantPoss) {
      const canF = this.canF;
      const canE = this.canE;
      for (let i = 0; i < n; i++) {
        const t = Bbuf[i + 1];
        const pf = (t >> 1n) & auto.filledSourcesMask;
        const pe = (t & auto.aBits) | ((t >> 1n) & auto.bendBits);
        canF[i] = (Fbuf[i] & pf) !== 0n ? 1 : 0;
        canE[i] = (Fbuf[i] & pe) !== 0n ? 1 : 0;
      }
    }
    return 1;
  }

  // Propagate line consistency to a fixpoint. `grid` is mutated.
  // Returns 0 = contradiction, 1 = ok.
  propagate(grid, seedAll, seedRows, seedCols) {
    const { w, h } = this;
    let qh = 0;
    const queue = [];
    const inRow = this.inRow;
    const inCol = this.inCol;
    inRow.fill(0);
    inCol.fill(0);
    const pushRow = (y) => { if (!inRow[y]) { inRow[y] = 1; queue.push(y); } };
    const pushCol = (x) => { if (!inCol[x]) { inCol[x] = 1; queue.push(h + x); } };
    if (seedAll) {
      for (let y = 0; y < h; y++) pushRow(y);
      for (let x = 0; x < w; x++) pushCol(x);
    } else {
      for (const y of seedRows) pushRow(y);
      for (const x of seedCols) pushCol(x);
    }
    while (qh < queue.length) {
      const code = queue[qh++];
      if (code < h) {
        const y = code;
        inRow[y] = 0;
        if (this.lineAnalyze(this.rowAuto[y], grid, y * w, 1, w, false, true) < 0) return 0;
        const canF = this.canF;
        const canE = this.canE;
        const base = y * w;
        for (let x = 0; x < w; x++) {
          if (grid[base + x] === UNKNOWN) {
            if (canF[x] && !canE[x]) { grid[base + x] = FILLED; pushCol(x); }
            else if (canE[x] && !canF[x]) { grid[base + x] = EMPTY; pushCol(x); }
            else if (!canF[x] && !canE[x]) return 0;
          }
        }
      } else {
        const x = code - h;
        inCol[x] = 0;
        if (this.lineAnalyze(this.colAuto[x], grid, x, w, h, false, true) < 0) return 0;
        const canF = this.canF;
        const canE = this.canE;
        for (let y = 0; y < h; y++) {
          const idx = y * w + x;
          if (grid[idx] === UNKNOWN) {
            if (canF[y] && !canE[y]) { grid[idx] = FILLED; pushRow(y); }
            else if (canE[y] && !canF[y]) { grid[idx] = EMPTY; pushRow(y); }
            else if (!canF[y] && !canE[y]) return 0;
          }
        }
      }
    }
    return 1;
  }

  // Pick the tightest line: fewest cells that must still become empty
  // (unknowns minus filled cells still to place). Returns
  // { isRow, index, positions } with the line's unknown positions, or null
  // when the grid is fully assigned.
  pickLine(grid) {
    const { w, h } = this;
    let best = null;
    let bestScore = Infinity;
    let bestUnk = Infinity;
    for (let y = 0; y < h; y++) {
      let unk = 0;
      let filledKnown = 0;
      const positions = [];
      const base = y * w;
      for (let x = 0; x < w; x++) {
        const v = grid[base + x];
        if (v === UNKNOWN) { unk++; positions.push(x); }
        else if (v === FILLED) filledKnown++;
      }
      if (unk === 0) continue;
      let need = 0;
      for (const c of this.rowClues[y]) need += c;
      const score = unk - (need - filledKnown);
      if (score < bestScore || (score === bestScore && unk < bestUnk)) {
        bestScore = score; bestUnk = unk;
        best = { isRow: true, index: y, positions };
      }
    }
    for (let x = 0; x < w; x++) {
      let unk = 0;
      let filledKnown = 0;
      const positions = [];
      for (let y = 0; y < h; y++) {
        const v = grid[y * w + x];
        if (v === UNKNOWN) { unk++; positions.push(y); }
        else if (v === FILLED) filledKnown++;
      }
      if (unk === 0) continue;
      let need = 0;
      for (const c of this.colClues[x]) need += c;
      const score = unk - (need - filledKnown);
      if (score < bestScore || (score === bestScore && unk < bestUnk)) {
        bestScore = score; bestUnk = unk;
        best = { isRow: false, index: x, positions };
      }
    }
    return best;
  }

  // Depth-first search. `grid` must already be propagated and consistent.
  // Returns a solved grid or null.
  search(grid) {
    if (this.aborted) return null;
    const pick = this.pickLine(grid);
    if (!pick) return grid; // fully assigned and consistent: solved
    return this.assignLine(grid, pick, 0);
  }

  // Assign the picked line's unknown cells one at a time, in order,
  // propagating after each; then return to general search.
  assignLine(grid, pick, posIdx) {
    if (this.aborted) return null;
    const { w } = this;
    const { isRow, index, positions } = pick;
    if (posIdx >= positions.length) return this.search(grid);
    const pos = positions[posIdx];
    const idx = isRow ? index * w + pos : pos * w + index;
    if (grid[idx] !== UNKNOWN) return this.assignLine(grid, pick, posIdx + 1);
    if (++this.nodes > this.nodeBudget) { this.aborted = true; return null; }
    // Value order from the line's remaining fill ratio.
    const clues = isRow ? this.rowClues[index] : this.colClues[index];
    let need = 0;
    for (const c of clues) need += c;
    let filledKnown = 0;
    let unk = 0;
    const n2 = isRow ? w : this.h;
    for (let p = 0; p < n2; p++) {
      const v = grid[isRow ? index * w + p : p * w + index];
      if (v === FILLED) filledKnown++;
      else if (v === UNKNOWN) unk++;
    }
    const ratio = unk > 0 ? (need - filledKnown) / unk : 0.5;
    const order = ratio >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const val of order) {
      const child = new Uint8Array(grid);
      child[idx] = val;
      const seedRows = isRow ? [index] : [pos];
      const seedCols = isRow ? [pos] : [index];
      if (this.propagate(child, false, seedRows, seedCols)) {
        const solved = this.assignLine(child, pick, posIdx + 1);
        if (solved) return solved;
        if (this.aborted) return null;
      }
    }
    return null;
  }

  solve(nodeBudget) {
    this.nodeBudget = nodeBudget;
    this.nodes = 0;
    this.aborted = false;
    const grid = new Uint8Array(this.w * this.h);
    if (!this.propagate(grid, true, null, null)) return grid;
    const solved = this.search(grid);
    if (solved) return solved;
    // Budget exhausted: fall back to the propagated partial grid so the
    // output format is still valid.
    return grid;
  }
}


// ---------------------------------------------------------------------------
// Encoder: builds clause list (flat JS arrays) for a nonogram.
// Literal encoding: lit = 2*var (positive) or 2*var+1 (negative).
// ---------------------------------------------------------------------------
class Encoder {
  constructor(width, height) {
    this.nVars = 0;
    this.lits = [];        // flat literal storage
    this.offs = [];        // clause offsets into lits
    this.units = [];       // unit literals
    this.defaultPhase = []; // per var: 1 = prefer true, 0 = prefer false
    // cell vars: var id = y*width + x + 1 (0 unused)
    this.cellVar = (x, y) => y * width + x + 1;
    this.nVars = width * height + 1;
    this.branchable = [];
    for (let v = 0; v < this.nVars; v++) { this.defaultPhase.push(v === 0 ? 0 : 1); this.branchable.push(1); }
  }
  newVar(phase, branchable = 0) {
    const v = this.nVars++;
    this.defaultPhase.push(phase ? 1 : 0);
    this.branchable.push(branchable);
    return v;
  }
  addClause(cl) {
    if (cl.length === 0) throw new Error('empty clause');
    if (cl.length === 1) { this.units.push(cl[0]); return; }
    this.offs.push(this.lits.length);
    for (const l of cl) this.lits.push(l);
  }
  encodeLine(cells, clue) {
    const n = cells.length, k = clue.length;
    const P = (v) => 2 * v, N = (v) => 2 * v + 1;
    if (k === 0) { for (const c of cells) this.units.push(N(c)); return; }
    const pre = [0];
    for (let j = 0; j < k; j++) pre.push(pre[j] + clue[j]);
    const total = pre[k];
    const starts = [];   // per block: [{s, v}]
    const gvars = [];    // per block: Map t -> var for "block starts at >= t", t in [lo, hi+1]
    for (let j = 0; j < k; j++) {
      const lo = pre[j] + j;
      const hi = n - (total - pre[j]) - (k - 1 - j);
      const arr = [];
      for (let s = lo; s <= hi; s++) arr.push({ s, v: this.newVar(0, 1) });
      starts.push(arr);
      this.addClause(arr.map((e) => P(e.v))); // ALO
      // AMO via Sinz sequential encoding (aux vars, all binary clauses)
      if (arr.length > 1) {
        const aux = [];
        for (let i = 0; i < arr.length - 1; i++) aux.push(this.newVar(0));
        this.addClause([N(arr[0].v), P(aux[0])]);
        this.addClause([N(arr[arr.length - 1].v), N(aux[aux.length - 1])]);
        for (let i = 1; i < arr.length - 1; i++) {
          this.addClause([N(arr[i].v), P(aux[i])]);
          this.addClause([N(aux[i - 1]), P(aux[i])]);
          this.addClause([N(arr[i].v), N(aux[i - 1])]);
        }
      }
      // G-chain for this block: G_t = "starts at >= t"
      const g = new Map();
      for (let t = lo; t <= hi + 1; t++) g.set(t, this.newVar(0));
      gvars.push(g);
      this.units.push(P(g.get(lo)));       // starts >= lo (always)
      this.units.push(N(g.get(hi + 1)));    // not starts >= hi+1
      for (let t = lo; t <= hi; t++) {
        const gt = g.get(t), gt1 = g.get(t + 1);
        this.addClause([N(gt1), P(gt)]);    // G_{t+1} -> G_t
        const b = arr[t - lo].v;
        this.addClause([N(b), P(gt)]);      // B_t -> G_t
        this.addClause([N(b), N(gt1)]);     // B_t -> not G_{t+1}
        this.addClause([N(gt), P(b), P(gt1)]); // G_t -> B_t or G_{t+1}
      }
    }
    // separation: B_{j,s} -> G_{j+1, s + c_j + 1}
    for (let j = 0; j < k - 1; j++) {
      const lo2 = pre[j + 1] + (j + 1);
      const hi2 = n - (total - pre[j + 1]) - (k - 1 - (j + 1));
      for (const a of starts[j]) {
        const need = a.s + clue[j] + 1;
        if (need <= lo2) continue;               // trivially true
        if (need > hi2 + 1) { this.units.push(N(a.v)); continue; } // impossible start
        const g = gvars[j + 1].get(Math.min(need, hi2 + 1));
        this.addClause([N(a.v), P(g)]);
      }
    }
    // coverage
    for (let i = 0; i < n; i++) {
      const cov = [];
      for (let j = 0; j < k; j++)
        for (const e of starts[j])
          if (e.s <= i && i < e.s + clue[j]) cov.push(e.v);
      this.addClause([N(cells[i]), ...cov.map((v) => P(v))]);
      for (const v of cov) this.addClause([N(v), P(cells[i])]);
    }
  }
  encode(width, height, rows, cols) {
    for (let y = 0; y < height; y++) {
      const cells = [];
      for (let x = 0; x < width; x++) cells.push(this.cellVar(x, y));
      this.encodeLine(cells, rows[y]);
    }
    for (let x = 0; x < width; x++) {
      const cells = [];
      for (let y = 0; y < height; y++) cells.push(this.cellVar(x, y));
      this.encodeLine(cells, cols[x]);
    }
  }
}

// ---------------------------------------------------------------------------
// CDCL solver (MiniSat-style, flat clause storage).
// ---------------------------------------------------------------------------
class SatSolver {
  constructor(enc) {
    const n = enc.nVars;
    this.nVars = n;
    this.assign = new Int8Array(n);      // 0 unassigned, 1 true, -1 false
    this.level = new Int32Array(n);
    this.reason = new Int32Array(n).fill(-1);
    this.activity = new Float64Array(n);
    this.polarity = new Int8Array(n);
    for (let v = 0; v < n; v++) this.polarity[v] = enc.defaultPhase[v] ? 1 : -1;
    this.seen = new Uint8Array(n);
    this.trail = [];
    this.trailLim = [];
    this.qhead = 0;
    // clauses (plain JS arrays so learnt clauses can be appended cheaply)
    this.cdata = enc.lits;
    this.coff = enc.offs;
    this.csize = new Array(this.coff.length);
    for (let i = 0; i < this.coff.length; i++) {
      const end = i + 1 < this.coff.length ? this.coff[i + 1] : this.cdata.length;
      this.csize[i] = end - this.coff[i];
    }
    this.nClauses = this.coff.length;
    this.learntIds = []; // clause indices that are learnt
    this.watches = new Array(2 * n);
    for (let i = 0; i < 2 * n; i++) this.watches[i] = [];
    for (let c = 0; c < this.nClauses; c++) {
      const off = this.coff[c];
      this.watches[this.cdata[off]].push(c);
      this.watches[this.cdata[off + 1]].push(c);
    }
    this.units = enc.units;
    this.varInc = 1;
    this.conflicts = 0;
    this.branchable = enc.branchable;
    this.heap = [];        // binary heap of vars by activity (max)
    this.heapPos = new Int32Array(n).fill(-1);
    for (let v = 1; v < n; v++) this.heapInsert(v);
    this.cact = new Array(this.nClauses).fill(0); // clause activity (learnts)
    this.removed = new Uint8Array(Math.max(1 << 20, this.nClauses + 1)); // removed clause flags (grows)
    this.clauseInc = 1;
    this.ok = true;
  }

  // --- heap (order by activity desc, tie: smaller var id first) ---
  heapLess(a, b) { // is a "smaller priority" than b?
    const d = this.activity[a] - this.activity[b];
    if (d !== 0) return d < 0;
    return a > b;
  }
  heapInsert(v) {
    if (this.heapPos[v] !== -1) return;
    this.heapPos[v] = this.heap.length;
    this.heap.push(v);
    this.heapPercolateUp(this.heapPos[v]);
  }
  heapPercolateUp(i) {
    const v = this.heap[i];
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!this.heapLess(this.heap[p], v)) break;
      this.heap[i] = this.heap[p]; this.heapPos[this.heap[i]] = i;
      i = p;
    }
    this.heap[i] = v; this.heapPos[v] = i;
  }
  heapPercolateDown(i) {
    const v = this.heap[i];
    const n = this.heap.length;
    for (;;) {
      const l = 2 * i + 1, r = l + 1;
      let best = i;
      if (l < n && this.heapLess(this.heap[best], this.heap[l])) best = l;
      if (r < n && this.heapLess(this.heap[best], this.heap[r])) best = r;
      if (best === i) break;
      this.heap[i] = this.heap[best]; this.heapPos[this.heap[i]] = i;
      i = best;
    }
    this.heap[i] = v; this.heapPos[v] = i;
  }
  heapPopMax() {
    const top = this.heap[0];
    const last = this.heap.pop();
    this.heapPos[top] = -1;
    if (this.heap.length > 0) {
      this.heap[0] = last; this.heapPos[last] = 0;
      this.heapPercolateDown(0);
    }
    return top;
  }
  heapUpdate(v) { if (this.heapPos[v] !== -1) this.heapPercolateUp(this.heapPos[v]); }

  litVal(lit) {
    const a = this.assign[lit >> 1];
    if (a === 0) return 0;
    const isTrue = (a === 1) === ((lit & 1) === 0);
    return isTrue ? 1 : -1;
  }
  decisionLevel() { return this.trailLim.length; }

  enqueue(lit, reason) {
    const v = lit >> 1;
    const val = (lit & 1) === 0 ? 1 : -1;
    if (this.assign[v] !== 0) return this.assign[v] === val;
    this.assign[v] = val;
    this.level[v] = this.decisionLevel();
    this.reason[v] = reason;
    this.trail.push(lit);
    return true;
  }

  propagate() {
    let confl = -1;
    while (this.qhead < this.trail.length) {
      const p = this.trail[this.qhead++]; // literal that became true
      const fp = p ^ 1;                    // literal that became false
      const ws = this.watches[fp];
      let i = 0, j = 0;
      while (i < ws.length) {
        const c = ws[i++];
        if (this.removed[c]) continue;
        const off = this.coff[c], sz = this.csize[c];
        // make the false watched literal sit at position 1
        if (this.cdata[off] === fp) {
          this.cdata[off] = this.cdata[off + 1];
          this.cdata[off + 1] = fp;
        }
        const first = this.cdata[off];
        // clause satisfied by first watched literal?
        if (this.litVal(first) === 1) { ws[j++] = c; continue; }
        // look for a replacement watch
        let found = false;
        for (let k = 2; k < sz; k++) {
          if (this.litVal(this.cdata[off + k]) !== -1) {
            const tmp = this.cdata[off + 1];
            this.cdata[off + 1] = this.cdata[off + k];
            this.cdata[off + k] = tmp;
            this.watches[this.cdata[off + 1]].push(c);
            found = true;
            break;
          }
        }
        if (found) continue; // clause leaves this watch list
        ws[j++] = c;         // clause stays in this watch list
        const fv = this.litVal(first);
        if (fv === -1) {
          // conflict: copy the rest and stop
          while (i < ws.length) ws[j++] = ws[i++];
          confl = c;
          this.qhead = this.trail.length;
          break;
        } else {
          // unit
          if (!this.enqueue(first, c)) {
            while (i < ws.length) ws[j++] = ws[i++];
            confl = c;
            this.qhead = this.trail.length;
            break;
          }
        }
      }
      ws.length = j;
      if (confl !== -1) return confl;
    }
    return -1;
  }

  cancelUntil(level) {
    if (this.decisionLevel() <= level) return;
    const target = this.trailLim[level];
    for (let i = this.trail.length - 1; i >= target; i--) {
      const v = this.trail[i] >> 1;
      this.polarity[v] = this.assign[v];
      this.assign[v] = 0;
      this.reason[v] = -1;
      this.heapInsert(v);
    }
    this.trail.length = target;
    this.trailLim.length = level;
    this.qhead = Math.min(this.qhead, this.trail.length);
  }

  bumpVar(v) {
    this.activity[v] += this.varInc;
    if (this.activity[v] > 1e100) {
      for (let i = 0; i < this.nVars; i++) this.activity[i] *= 1e-100;
      this.varInc *= 1e-100;
    }
    this.heapUpdate(v);
  }

  analyze(confl) {
    const learnt = [0];
    let idx = this.trail.length - 1;
    let pathC = 0, p = -1, btLevel = 0;
    const dl = this.decisionLevel();
    do {
      this.bumpClause(confl);
      const off = this.coff[confl], sz = this.csize[confl];
      for (let j = p === -1 ? 0 : 1; j < sz; j++) {
        const q = this.cdata[off + j];
        const v = q >> 1;
        if (!this.seen[v] && this.level[v] > 0) {
          this.bumpVar(v);
          this.seen[v] = 1;
          if (this.level[v] >= dl) pathC++;
          else {
            learnt.push(q);
            if (this.level[v] > btLevel) btLevel = this.level[v];
          }
        }
      }
      while (!this.seen[this.trail[idx--] >> 1]) {}
      p = this.trail[idx + 1];
      confl = this.reason[p >> 1];
      this.seen[p >> 1] = 0;
      pathC--;
    } while (pathC > 0);
    learnt[0] = p ^ 1;
    for (const q of learnt) this.seen[q >> 1] = 0; // clear seen flags (MiniSat cleanup)
    return { learnt, btLevel };
  }

  addLearnt(learnt) {
    if (learnt.length === 1) return -1;
    const id = this.nClauses++;
    const off = this.cdata.length;
    for (let i = 0; i < learnt.length; i++) this.cdata.push(learnt[i]);
    this.coff.push(off);
    this.csize.push(learnt.length);
    this.watches[learnt[0]].push(id);
    this.watches[learnt[1]].push(id);
    this.learntIds.push(id);
    this.cact.push(0);
    if (id >= this.removed.length) {
      const nr = new Uint8Array(Math.max(id + 1, this.removed.length * 2));
      nr.set(this.removed); this.removed = nr;
    }
    return id;
  }

  bumpClause(c) {
    this.cact[c] += this.clauseInc;
    if (this.cact[c] > 1e20) {
      for (let i = 0; i < this.cact.length; i++) this.cact[i] *= 1e-20;
      this.clauseInc *= 1e-20;
    }
  }

  locked(c) {
    // clause is the reason for some currently assigned var (its first literal's var)
    const v = this.cdata[this.coff[c]] >> 1;
    return this.assign[v] !== 0 && this.reason[v] === c;
  }

  reduceDB() {
    const ids = this.learntIds;
    ids.sort((a, b) => (this.cact[a] - this.cact[b]) || (this.csize[b] - this.csize[a]));
    const half = ids.length >> 1;
    const keep = [];
    for (let i = 0; i < ids.length; i++) {
      const c = ids[i];
      if (i < half && this.csize[c] > 2 && !this.locked(c)) this.removed[c] = 1;
      else keep.push(c);
    }
    this.learntIds = keep;
    // compact watch lists of removed entries occasionally is handled lazily in propagate
  }


  seedFromBP(p, cellVarOf) {
    // p: Float64Array of per-cell filled probabilities, indexed y*W+x as in cellVarOf
    for (let idx = 0; idx < p.length; idx++) {
      const v = cellVarOf(idx);
      this.polarity[v] = p[idx] > 0.5 ? 1 : -1;
      this.activity[v] = Math.abs(p[idx] - 0.5) * 2; // 0..1 confidence
    }
    // rebuild heap with new activities
    this.heap = [];
    this.heapPos.fill(-1);
    for (let v = 1; v < this.nVars; v++) this.heapInsert(v);
  }

  pickBranchingVar() {
    while (this.heap.length > 0) {
      const v = this.heapPopMax();
      if (this.assign[v] === 0) return v;
    }
    return -1;
  }

  luby(i) {
    // Luby sequence
    let size = 1, seq = 0;
    while (size < i + 1) { seq++; size = 2 * size + 1; }
    while (size - 1 !== i) {
      size = (size - 1) >> 1;
      seq--;
      i = i % size;
    }
    return 1 << seq;
  }

  solve(conflictBudget) {
    // level-0 units
    for (const u of this.units) {
      if (!this.enqueue(u, -1)) { this.ok = false; return false; }
    }
    if (this.propagate() !== -1) { this.ok = false; return false; }
    let restartIdx = 0;
    let conflictsAtRestart = 0;
    this.learntsAtReduce = 0;
    while (this.conflicts < conflictBudget) {
      const confl = this.propagate();
      if (confl !== -1) {
        this.conflicts++;
        if (this.decisionLevel() === 0) { this.ok = false; return false; }
        const { learnt, btLevel } = this.analyze(confl);
        this.cancelUntil(btLevel);
        if (learnt.length === 1) {
          if (!this.enqueue(learnt[0], -1)) { this.ok = false; return false; }
        } else {
          const id = this.addLearnt(learnt);
          this.enqueue(learnt[0], id);
        }
        this.varInc /= 0.95;
        this.clauseInc /= 0.999;
        if (this.learntIds.length - this.learntsAtReduce > 2000) {
          this.cancelUntil(0);
          this.reduceDB();
          this.learntsAtReduce = this.learntIds.length;
          conflictsAtRestart = this.conflicts;
        }
        if (this.conflicts - conflictsAtRestart >= this.luby(restartIdx + 1) * 100) {
          restartIdx++;
          this.cancelUntil(0);
          conflictsAtRestart = this.conflicts;
        }
      } else {
        const v = this.pickBranchingVar();
        if (v === -1) return true; // SAT
        this.trailLim.push(this.trail.length);
        const lit = this.polarity[v] === 1 ? 2 * v : 2 * v + 1;
        this.enqueue(lit, -1);
      }
    }
    return false; // budget exhausted (unknown)
  }
}

// Automaton transitions, explicit form (same layout as v1 bitset version):
// states: A_0, B_0,1..B_0,c0, A_1, B_1,1.., A_k
// trans[s] = { f: nextStateOnFilled or -1, e: nextStateOnEmpty or -1 }
function buildTrans(clue) {
  const k = clue.length;
  const aId = new Int32Array(k + 1);
  let s = 0;
  for (let j = 0; j <= k; j++) { aId[j] = s++; if (j < k) s += clue[j]; }
  const S = s;
  const tf = new Int32Array(S).fill(-1);
  const te = new Int32Array(S).fill(-1);
  for (let j = 0; j <= k; j++) {
    const a = aId[j];
    te[a] = a; // A_j on empty -> A_j
    if (j < k) tf[a] = a + 1; // A_j on filled -> B_j,1
    if (j < k) {
      for (let r = 1; r <= clue[j]; r++) {
        const st = a + r;
        if (r < clue[j]) tf[st] = st + 1; // extend run
        else te[st] = aId[j + 1]; // close block
      }
    }
  }
  const accept = new Uint8Array(S);
  accept[aId[k]] = 1;
  if (k > 0) accept[aId[k - 1] + clue[k - 1]] = 1;
  return { S, tf, te, accept, start: aId[0] };
}

// Weighted marginal DP for one line.
// pw[i] = weight for cell i filled, qw[i] = weight for empty.
// fixed[i]: 0 unknown, 1 must fill, 2 must empty (hard constraints zero the other weight).
// Returns Float64Array of P(cell filled) per cell, or null if total weight is 0.
function lineMarginals(tr, pw, qw, n) {
  const { S, tf, te, accept, start } = tr;
  // forward: F[i] = Float64Array(S) distribution after i cells
  const F = new Array(n + 1);
  F[0] = new Float64Array(S); F[0][start] = 1;
  for (let i = 0; i < n; i++) {
    const cur = F[i], nxt = new Float64Array(S);
    const wf = pw[i], we = qw[i];
    for (let s = 0; s < S; s++) {
      const v = cur[s];
      if (v === 0) continue;
      const f = tf[s]; if (f >= 0 && wf > 0) nxt[f] += v * wf;
      const e = te[s]; if (e >= 0 && we > 0) nxt[e] += v * we;
    }
    F[i + 1] = nxt;
  }
  let total = 0;
  for (let s = 0; s < S; s++) if (accept[s]) total += F[n][s];
  if (total === 0) return null;
  // backward: B[i] = weight of completions of cells i..n-1 ending in accept, per state at i
  const B = new Array(n + 1);
  B[n] = new Float64Array(S);
  for (let s = 0; s < S; s++) B[n][s] = accept[s] ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    const cur = new Float64Array(S), nxt = B[i + 1];
    const wf = pw[i], we = qw[i];
    for (let s = 0; s < S; s++) {
      let v = 0;
      const f = tf[s]; if (f >= 0 && wf > 0) v += wf * nxt[f];
      const e = te[s]; if (e >= 0 && we > 0) v += we * nxt[e];
      cur[s] = v;
    }
    B[i] = cur;
  }
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let wfSum = 0;
    const Fi = F[i], Bi1 = B[i + 1];
    const wf = pw[i];
    if (wf > 0) {
      for (let s = 0; s < S; s++) {
        const f = tf[s];
        if (f >= 0 && Fi[s] !== 0) wfSum += Fi[s] * wf * Bi1[f];
      }
    }
    out[i] = wfSum / total;
  }
  return out;
}

function runBP(puz, rounds, damping = 0.5, verbose = true) {
  const { width: W, height: H, rows, cols } = puz;
  const rowTr = rows.map(buildTrans);
  const colTr = cols.map(buildTrans);
  let p = new Float64Array(W * H).fill(0.5);
  const pw = new Float64Array(Math.max(W, H));
  const qw = new Float64Array(Math.max(W, H));
  for (let round = 0; round < rounds; round++) {
    const newP = new Float64Array(W * H);
    // row marginals
    const rowMarg = new Float64Array(W * H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { const v = p[y * W + x]; pw[x] = v; qw[x] = 1 - v; }
      const m = lineMarginals(rowTr[y], pw, qw, W);
      if (!m) return { ok: false, round };
      for (let x = 0; x < W; x++) rowMarg[y * W + x] = m[x];
    }
    // column marginals
    const colMarg = new Float64Array(W * H);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { const v = p[y * W + x]; pw[y] = v; qw[y] = 1 - v; }
      const m = lineMarginals(colTr[x], pw, qw, H);
      if (!m) return { ok: false, round };
      for (let y = 0; y < H; y++) colMarg[y * W + x] = m[y];
    }
    let maxDelta = 0, confident = 0;
    for (let i = 0; i < W * H; i++) {
      const a = Math.min(1 - 1e-9, Math.max(1e-9, rowMarg[i]));
      const b = Math.min(1 - 1e-9, Math.max(1e-9, colMarg[i]));
      let combined = (a * b) / (a * b + (1 - a) * (1 - b));
      combined = Math.min(1 - 1e-6, Math.max(1e-6, combined));
      const v = damping * p[i] + (1 - damping) * combined;
      newP[i] = v;
      const d = Math.abs(v - p[i]); if (d > maxDelta) maxDelta = d;
      if (v > 0.99 || v < 0.01) confident++;
    }
    p = newP;
    if (verbose) console.log(`round ${round}: maxDelta=${maxDelta.toFixed(4)} confident(0.99)=${confident}/${W * H}`);
    if (maxDelta < 1e-4) break;
  }
  return { ok: true, p };
}



// ---------------------------------------------------------------------------
// Verification: does a grid (UNKNOWN treated as empty) satisfy every clue?
// ---------------------------------------------------------------------------
function clueOfLine(get, n) {
  const out = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (get(i) === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}
function gridSolves(grid, width, height, rowClues, colClues) {
  const eq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < height; y++)
    if (!eq(clueOfLine((x) => grid[y * width + x], width), rowClues[y])) return false;
  for (let x = 0; x < width; x++)
    if (!eq(clueOfLine((y) => grid[y * width + x], height), colClues[x])) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function v1BudgetFor(area) {
  if (area <= 900) return 3000;
  if (area <= 2500) return 6000;
  return 1200; // large tier: stage 1 rarely finishes; keep it short, SAT is the tool
}
function satBudgetFor(area) {
  if (area <= 900) return 50000;
  if (area <= 2500) return 40000;  // 40-50 tier: solves in ~10-25k conflicts in tests
  return 3000;                     // large tier: only a token shot (measured need is >100x this)
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
  const puz = parsePuzzle(text);
  const { width, height, rows, cols } = puz;
  const area = width * height;
  const solver = new Solver(width, height, rows, cols);
  let grid = solver.solve(v1BudgetFor(area));
  if (!gridSolves(grid, width, height, rows, cols)) {
    // Stage 2: CDCL SAT with BP seeding.
    try {
      const enc = new Encoder(width, height);
      enc.encode(width, height, rows, cols);
      const sat = new SatSolver(enc);
      const bpRes = runBP(puz, area > 2500 ? 6 : 12, 0.5, false);
      if (bpRes.ok) sat.seedFromBP(bpRes.p, (idx) => enc.cellVar(idx % width, Math.floor(idx / width)));
      if (sat.solve(satBudgetFor(area))) {
        const g2 = new Uint8Array(width * height);
        for (let y = 0; y < height; y++)
          for (let x = 0; x < width; x++)
            g2[y * width + x] = sat.assign[enc.cellVar(x, y)] === 1 ? FILLED : EMPTY;
        if (gridSolves(g2, width, height, rows, cols)) grid = g2;
      }
    } catch (e) {
      // SAT stage failed (e.g. memory): keep the stage-1 grid.
    }
  }
  const out = [];
  for (let y = 0; y < height; y++) {
    let line = '';
    const base = y * width;
    for (let x = 0; x < width; x++) line += grid[base + x] === FILLED ? '#' : '.';
    out.push(line);
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), out.join('\n') + '\n');
}
