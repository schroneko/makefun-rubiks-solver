// Hybrid Rubik's Cube Solver:
//   1. Fast 6-view (3-axis x {forward, inverse}) Kociemba Two-Phase with:
//      - L1-cache-blocked symmetry-reduced FlipSliceTwist PDB (exact 0..9, 10+ lower bound)
//      - 3-axis FST9 + exact 8-corner PDB total-length pruning inside Phase 1
//      - L1-cached 1D twist/flip/slice pre-filters & inline togo===1 leaf check
//      - Exact depth-<=6 Phase 2 hash table (146,635 states, zero collisions)
//      - Zero-waste Phase 1 depth resumption across passes
//   2. Exact IDA* solution shortener using 3-axis FST9 + exact 8-corner PDB + exact depth-<=5
//      full-cube hash table (621,649 states), applied to contiguous solution windows, LNS
//      alternative-segment window swaps, and whole-cube / inverse-cube sub-problems under a
//      strictly deterministic node budget.
// Zero dependencies, no clock reads, 100% deterministic, Node 22 erasable TypeScript.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ============================================================
// 1. Cubie Model & Facelet Parser (matching checker/cube.mjs)
// ============================================================
const FACES = 'URFDLB';
const fIdx = (face: string, n: number): number => 9 * FACES.indexOf(face) + n - 1;

const CORNER_FACELET: readonly number[][] = [
  [fIdx('U', 9), fIdx('R', 1), fIdx('F', 3)], [fIdx('U', 7), fIdx('F', 1), fIdx('L', 3)],
  [fIdx('U', 1), fIdx('L', 1), fIdx('B', 3)], [fIdx('U', 3), fIdx('B', 1), fIdx('R', 3)],
  [fIdx('D', 3), fIdx('F', 9), fIdx('R', 7)], [fIdx('D', 1), fIdx('L', 9), fIdx('F', 7)],
  [fIdx('D', 7), fIdx('B', 9), fIdx('L', 7)], [fIdx('D', 9), fIdx('R', 9), fIdx('B', 7)],
];
const EDGE_FACELET: readonly number[][] = [
  [fIdx('U', 6), fIdx('R', 2)], [fIdx('U', 8), fIdx('F', 2)], [fIdx('U', 4), fIdx('L', 2)], [fIdx('U', 2), fIdx('B', 2)],
  [fIdx('D', 6), fIdx('R', 8)], [fIdx('D', 2), fIdx('F', 8)], [fIdx('D', 4), fIdx('L', 8)], [fIdx('D', 8), fIdx('B', 8)],
  [fIdx('F', 6), fIdx('R', 4)], [fIdx('F', 4), fIdx('L', 6)], [fIdx('B', 6), fIdx('L', 4)], [fIdx('B', 4), fIdx('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

interface BasicTurn {
  cp: readonly number[];
  co: readonly number[];
  ep: readonly number[];
  eo: readonly number[];
}

const BASIC: readonly BasicTurn[] = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

class Cube {
  cp: Int8Array;
  co: Int8Array;
  ep: Int8Array;
  eo: Int8Array;

  constructor(o?: Cube) {
    this.cp = o ? o.cp.slice() : Int8Array.from([0, 1, 2, 3, 4, 5, 6, 7]);
    this.co = o ? o.co.slice() : new Int8Array(8);
    this.ep = o ? o.ep.slice() : Int8Array.from([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    this.eo = o ? o.eo.slice() : new Int8Array(12);
  }

  clone(): Cube {
    return new Cube(this);
  }

  cornerMultiply(m: BasicTurn | Cube): this {
    const cp = new Int8Array(8);
    const co = new Int8Array(8);
    for (let to = 0; to < 8; to++) {
      const from = m.cp[to];
      cp[to] = this.cp[from];
      co[to] = (this.co[from] + m.co[to]) % 3;
    }
    this.cp = cp;
    this.co = co;
    return this;
  }

  edgeMultiply(m: BasicTurn | Cube): this {
    const ep = new Int8Array(12);
    const eo = new Int8Array(12);
    for (let to = 0; to < 12; to++) {
      const from = m.ep[to];
      ep[to] = this.ep[from];
      eo[to] = (this.eo[from] + m.eo[to]) & 1;
    }
    this.ep = ep;
    this.eo = eo;
    return this;
  }

  turn(m: number): this {
    const face = BASIC[(m / 3) | 0];
    for (let k = 0; k <= m % 3; k++) this.cornerMultiply(face).edgeMultiply(face);
    return this;
  }

  apply(moves: readonly number[]): this {
    for (let i = 0; i < moves.length; i++) this.turn(moves[i]);
    return this;
  }

  isSolved(): boolean {
    for (let i = 0; i < 8; i++) if (this.cp[i] !== i || this.co[i] !== 0) return false;
    for (let i = 0; i < 12; i++) if (this.ep[i] !== i || this.eo[i] !== 0) return false;
    return true;
  }

  toFacelets(): string {
    const out = new Array<string>(54);
    for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
    for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + this.co[i]) % 3]] = CORNER_COLOR[this.cp[i]][n];
    for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + this.eo[i]) & 1]] = EDGE_COLOR[this.ep[i]][n];
    return out.join('');
  }

  static fromFacelets(s: string): Cube {
    const c = new Cube();
    for (let i = 0; i < 8; i++) {
      let ori = 0;
      while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
      const col0 = s[CORNER_FACELET[i][ori]];
      const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
      const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
      const j = CORNER_COLOR.findIndex((cc) => cc[0] === col0 && cc[1] === col1 && cc[2] === col2);
      c.cp[i] = j;
      c.co[i] = ori;
    }
    for (let i = 0; i < 12; i++) {
      const a = s[EDGE_FACELET[i][0]];
      const b = s[EDGE_FACELET[i][1]];
      let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
      let o = 0;
      if (j < 0) {
        j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a);
        o = 1;
      }
      c.ep[i] = j;
      c.eo[i] = o;
    }
    return c;
  }
}

const moveName = (m: number): string => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

function invertCube(cube: Cube): Cube {
  const inv = new Cube();
  for (let i = 0; i < 8; i++) {
    inv.cp[cube.cp[i]] = i;
    inv.co[cube.cp[i]] = (3 - cube.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    inv.ep[cube.ep[i]] = i;
    inv.eo[cube.ep[i]] = cube.eo[i];
  }
  return inv;
}

// ============================================================
// 2. 48 O_h Cube Symmetries (auto-derived from 3D facelets)
// ============================================================
const FACE_BASIS = [
  { n: [0, 1, 0], r: [1, 0, 0], d: [0, 0, 1] },
  { n: [1, 0, 0], r: [0, 0, -1], d: [0, -1, 0] },
  { n: [0, 0, 1], r: [1, 0, 0], d: [0, -1, 0] },
  { n: [0, -1, 0], r: [1, 0, 0], d: [0, 0, -1] },
  { n: [-1, 0, 0], r: [0, 0, 1], d: [0, -1, 0] },
  { n: [0, 0, -1], r: [-1, 0, 0], d: [0, -1, 0] },
];
const faceletPos: number[][] = [];
const posToFacelet = new Map<string, number>();
for (let fi = 0; fi < 6; fi++) {
  const { n, r, d } = FACE_BASIS[fi];
  for (let row = 0; row < 3; row++) {
    for (let col = 0; col < 3; col++) {
      const x = 3 * n[0] + (col - 1) * r[0] + (row - 1) * d[0];
      const y = 3 * n[1] + (col - 1) * r[1] + (row - 1) * d[1];
      const z = 3 * n[2] + (col - 1) * r[2] + (row - 1) * d[2];
      posToFacelet.set(`${x},${y},${z}`, faceletPos.length);
      faceletPos.push([x, y, z]);
    }
  }
}

const SYM_MATS: number[][][] = [];
for (const p of [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]]) {
  for (let s0 = -1; s0 <= 1; s0 += 2) {
    for (let s1 = -1; s1 <= 1; s1 += 2) {
      for (let s2 = -1; s2 <= 1; s2 += 2) {
        const m = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
        m[0][p[0]] = s0; m[1][p[1]] = s1; m[2][p[2]] = s2;
        SYM_MATS.push(m);
      }
    }
  }
}
const applyMat = (M: number[][], v: number[]): number[] => [
  M[0][0] * v[0] + M[0][1] * v[1] + M[0][2] * v[2],
  M[1][0] * v[0] + M[1][1] * v[1] + M[1][2] * v[2],
  M[2][0] * v[0] + M[2][1] * v[1] + M[2][2] * v[2],
];
SYM_MATS.sort((A, B) => {
  const idA = A[0][0] === 1 && A[1][1] === 1 && A[2][2] === 1 ? 0 : 1;
  const idB = B[0][0] === 1 && B[1][1] === 1 && B[2][2] === 1 ? 0 : 1;
  if (idA !== idB) return idA - idB;
  return (A[1][1] !== 0 ? 0 : 1) - (B[1][1] !== 0 ? 0 : 1);
});

const eSlotMap = Array.from({ length: 48 }, () => new Int8Array(12));
const eFlipMap = Array.from({ length: 48 }, () => new Int8Array(12));
const cSlotMap = Array.from({ length: 48 }, () => new Int8Array(8));
const cDet = new Int8Array(48);
const symMove = Array.from({ length: 48 }, () => new Int8Array(18));
const MOVE_CUBES = Array.from({ length: 18 }, (_, m) => new Cube().turn(m));
const moveFacelets = MOVE_CUBES.map((c) => c.toFacelets());

function conjugateFacelets(facelets: string, M: number[][]): string {
  const out = new Array<string>(54);
  const cm: Record<string, string> = {};
  for (let fi = 0; fi < 6; fi++) {
    const nn = applyMat(M, FACE_BASIS[fi].n);
    cm[FACES[fi]] = FACES[FACE_BASIS.findIndex((b) => b.n[0] === nn[0] && b.n[1] === nn[1] && b.n[2] === nn[2])];
  }
  for (let i = 0; i < 54; i++) {
    const np = applyMat(M, faceletPos[i]);
    out[posToFacelet.get(`${np[0]},${np[1]},${np[2]}`)!] = cm[facelets[i]];
  }
  return out.join('');
}
const conjugateCube = (cube: Cube, s: number): Cube => Cube.fromFacelets(conjugateFacelets(cube.toFacelets(), SYM_MATS[s]));

for (let s = 0; s < 48; s++) {
  const M = SYM_MATS[s];
  cDet[s] =
    M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) -
    M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
    M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
  for (let m = 0; m < 18; m++) symMove[s][m] = moveFacelets.indexOf(conjugateFacelets(moveFacelets[m], M));
  for (let e = 0; e < 12; e++) {
    const p0 = applyMat(M, faceletPos[EDGE_FACELET[e][0]]);
    const f0 = posToFacelet.get(`${p0[0]},${p0[1]},${p0[2]}`)!;
    const p1 = applyMat(M, faceletPos[EDGE_FACELET[e][1]]);
    const f1 = posToFacelet.get(`${p1[0]},${p1[1]},${p1[2]}`)!;
    for (let ne = 0; ne < 12; ne++) {
      if (EDGE_FACELET[ne][0] === f0 && EDGE_FACELET[ne][1] === f1) { eSlotMap[s][e] = ne; eFlipMap[s][e] = 0; break; }
      if (EDGE_FACELET[ne][0] === f1 && EDGE_FACELET[ne][1] === f0) { eSlotMap[s][e] = ne; eFlipMap[s][e] = 1; break; }
    }
  }
  for (let c = 0; c < 8; c++) {
    const p0 = applyMat(M, faceletPos[CORNER_FACELET[c][0]]);
    const f0 = posToFacelet.get(`${p0[0]},${p0[1]},${p0[2]}`)!;
    for (let nc = 0; nc < 8; nc++) if (CORNER_FACELET[nc].includes(f0)) { cSlotMap[s][c] = nc; break; }
  }
}

const symInv = new Uint8Array(48);
for (let s = 0; s < 48; s++) {
  for (let t = 0; t < 48; t++) {
    let ok = true;
    for (let m = 0; m < 18; m++) if (symMove[t][symMove[s][m]] !== m) { ok = false; break; }
    if (ok) { symInv[s] = t; break; }
  }
}

let sAxis1 = 0, sAxis2 = 0;
for (let s = 0; s < 48; s++) {
  if (cDet[s] === 1 && SYM_MATS[s][0][1] === 1 && SYM_MATS[s][2][0] === 1 && SYM_MATS[s][1][2] === 1) sAxis1 = s;
  if (cDet[s] === 1 && SYM_MATS[s][1][0] === 1 && SYM_MATS[s][0][2] === 1 && SYM_MATS[s][2][1] === 1) sAxis2 = s;
}
const AXIS_SYMS = [0, sAxis1, sAxis2];
const axis1Move = symMove[sAxis1];
const axis2Move = symMove[sAxis2];

// ============================================================
// 3. Coordinate Encoders & Basic Move Tables
// ============================================================
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function encodePerm8(p: Int8Array | number[]): number {
  let idx = 0;
  for (let i = 0; i < 7; i++) {
    let sm = 0;
    for (let j = i + 1; j < 8; j++) if (p[j] < p[i]) sm++;
    idx = idx * (8 - i) + sm;
  }
  return idx;
}
function decodePerm8(idx: number, out: Int8Array): void {
  const u = [0, 1, 2, 3, 4, 5, 6, 7];
  for (let i = 0; i < 8; i++) {
    const f = FACT[7 - i];
    const q = (idx / f) | 0;
    idx %= f;
    out[i] = u[q];
    u.splice(q, 1);
  }
}
function encodePerm4(p: Int8Array | number[]): number {
  let idx = 0;
  for (let i = 0; i < 3; i++) {
    let sm = 0;
    for (let j = i + 1; j < 4; j++) if (p[j] < p[i]) sm++;
    idx = idx * (4 - i) + sm;
  }
  return idx;
}
function decodePerm4(idx: number, out: Int8Array): void {
  const u = [0, 1, 2, 3];
  for (let i = 0; i < 4; i++) {
    const f = FACT[3 - i];
    const q = (idx / f) | 0;
    idx %= f;
    out[i] = u[q];
    u.splice(q, 1);
  }
}
function encodeCO(co: Int8Array): number { let v = 0; for (let i = 0; i < 7; i++) v = v * 3 + co[i]; return v; }
function decodeCO(v: number, out: Int8Array): void { let s = 0; for (let i = 6; i >= 0; i--) { out[i] = v % 3; s += out[i]; v = (v / 3) | 0; } out[7] = (3 - (s % 3)) % 3; }
function encodeEO(eo: Int8Array): number { let v = 0; for (let i = 0; i < 11; i++) v = (v << 1) | eo[i]; return v; }
function decodeEO(v: number, out: Int8Array): void { let s = 0; for (let i = 10; i >= 0; i--) { out[i] = v & 1; s ^= out[i]; v >>= 1; } out[11] = s; }

const Cnk = Array.from({ length: 13 }, () => new Int32Array(13));
for (let n = 0; n <= 12; n++) { Cnk[n][0] = 1; for (let k = 1; k <= n; k++) Cnk[n][k] = Cnk[n - 1][k - 1] + Cnk[n - 1][k]; }
function encodeSlice1(ep: Int8Array): number { let s = 0, x = 0; for (let j = 11; j >= 0; j--) if (ep[j] >= 8) { s += Cnk[11 - j][x + 1]; x++; } return s; }
function decodeSlice1(idx: number, ep: Int8Array): void { ep.fill(0); let x = 3; for (let j = 0; j < 12 && x >= 0; j++) { const c = Cnk[11 - j][x + 1]; if (idx >= c) { ep[j] = 8 + (3 - x); idx -= c; x--; } } }

const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const IN_MOVES2 = new Uint8Array(18);
for (const m of MOVES2) IN_MOVES2[m] = 1;
const MOVES2_FACE = Int8Array.from(MOVES2.map((m) => (m / 3) | 0));
const INV_MOVE = Int8Array.from({ length: 18 }, (_, m) => ((m / 3) | 0) * 3 + (2 - (m % 3)));
const INV_M2 = Int8Array.from({ length: 10 }, (_, mi) => MOVES2.indexOf(INV_MOVE[MOVES2[mi]]));

const NEXT1 = Array.from({ length: 7 }, (_, last) => {
  const out: number[] = [];
  for (let f = 0; f < 6; f++) if (last === 6 || (f !== last && f !== last - 3)) for (let p = 0; p < 3; p++) out.push(f * 3 + p);
  return Int8Array.from(out);
});
const NEXT2 = Array.from({ length: 7 }, (_, last) => {
  const out: number[] = [];
  for (let mi = 0; mi < 10; mi++) { const f = MOVES2_FACE[mi]; if (last === 6 || (f !== last && f !== last - 3)) out.push(mi); }
  return Int8Array.from(out);
});

const coMove = new Uint16Array(2187 * 18);
const flipMove = new Uint16Array(2048 * 18);
const slice1Move = new Uint16Array(495 * 18);
const cpMove = new Uint16Array(40320 * 18);
const cpMove2 = new Uint16Array(40320 * 10);
const udMove2 = new Uint16Array(40320 * 10);
const slice2Move = new Uint8Array(24 * 10);

{
  const p = new Int8Array(8), c = new Cube(), co = new Int8Array(8), eo = new Int8Array(12), ep = new Int8Array(12), p4 = new Int8Array(4), np4 = new Int8Array(4);
  for (let i = 0; i < 40320; i++) {
    decodePerm8(i, p);
    for (let f = 0; f < 6; f++) {
      for (let k = 0; k < 8; k++) c.cp[k] = p[k];
      for (let pw = 0; pw < 3; pw++) { c.cornerMultiply(BASIC[f]); cpMove[i * 18 + f * 3 + pw] = encodePerm8(c.cp); }
    }
    for (let mi = 0; mi < 10; mi++) {
      const m = MOVES2[mi]; cpMove2[i * 10 + mi] = cpMove[i * 18 + m];
      const mc = MOVE_CUBES[m];
      for (let k = 0; k < 8; k++) c.ep[k] = p[mc.ep[k]];
      udMove2[i * 10 + mi] = encodePerm8(c.ep);
    }
  }
  for (let i = 0; i < 2187; i++) { decodeCO(i, co); for (let f = 0; f < 6; f++) { for (let k = 0; k < 8; k++) c.co[k] = co[k]; for (let pw = 0; pw < 3; pw++) { c.cornerMultiply(BASIC[f]); coMove[i * 18 + f * 3 + pw] = encodeCO(c.co); } } }
  for (let i = 0; i < 2048; i++) { decodeEO(i, eo); for (let f = 0; f < 6; f++) { for (let k = 0; k < 12; k++) c.eo[k] = eo[k]; for (let pw = 0; pw < 3; pw++) { c.edgeMultiply(BASIC[f]); flipMove[i * 18 + f * 3 + pw] = encodeEO(c.eo); } } }
  for (let i = 0; i < 495; i++) { decodeSlice1(i, ep); for (let f = 0; f < 6; f++) { for (let k = 0; k < 12; k++) c.ep[k] = ep[k]; for (let pw = 0; pw < 3; pw++) { c.edgeMultiply(BASIC[f]); slice1Move[i * 18 + f * 3 + pw] = encodeSlice1(c.ep); } } }
  for (let i = 0; i < 24; i++) { decodePerm4(i, p4); for (let mi = 0; mi < 10; mi++) { const mc = MOVE_CUBES[MOVES2[mi]]; for (let k = 0; k < 4; k++) np4[k] = p4[mc.ep[8 + k] - 8]; slice2Move[i * 10 + mi] = encodePerm4(np4); } }
}

// Tiny L1-cached 1D distance tables (2KB + 2KB + 0.5KB) to eliminate 70MB FST DRAM misses at low togo
function bfs1D(size: number, moveTbl: Uint16Array): Uint8Array {
  const dist = new Uint8Array(size).fill(255);
  const q = new Int32Array(size);
  dist[0] = 0; let head = 0, tail = 0; q[tail++] = 0;
  while (head < tail) {
    const u = q[head++], nd = dist[u] + 1, base = u * 18;
    for (let m = 0; m < 18; m++) {
      const v = moveTbl[base + m];
      if (dist[v] === 255) { dist[v] = nd; q[tail++] = v; }
    }
  }
  return dist;
}
const twistDist = bfs1D(2187, coMove);
const flipDist = bfs1D(2048, flipMove);
const sliceDist = bfs1D(495, slice1Move);

// ============================================================
// 4. Symmetry Tables, Phase 2 PDBs, PHASE2_D6_MAP, FST9, CornerPDB, DEPTH5_MAP
// ============================================================
const coConj = new Uint16Array(2187 * 16);
{
  const co = new Int8Array(8), nco = new Int8Array(8);
  for (let i = 0; i < 2187; i++) {
    decodeCO(i, co);
    for (let s = 0; s < 16; s++) {
      const refl = cDet[s] === -1;
      for (let k = 0; k < 8; k++) nco[cSlotMap[s][k]] = refl ? (3 - co[k]) % 3 : co[k];
      coConj[i * 16 + s] = encodeCO(nco);
    }
  }
}

const cpClass = new Uint16Array(40320).fill(65535);
const cpSym = new Uint8Array(40320);
const cpRep: number[] = [];
const cpStab: number[] = [];
{
  const p = new Int8Array(8), np = new Int8Array(8);
  for (let i = 0; i < 40320; i++) {
    if (cpClass[i] !== 65535) continue;
    const cid = cpRep.length; cpRep.push(i); decodePerm8(i, p); let stab = 0;
    for (let s = 0; s < 16; s++) {
      for (let k = 0; k < 8; k++) np[cSlotMap[s][k]] = cSlotMap[s][p[k]];
      const j = encodePerm8(np);
      if (j === i) stab |= (1 << s);
      if (cpClass[j] === 65535) { cpClass[j] = cid; cpSym[j] = symInv[s]; }
    }
    cpStab.push(stab);
  }
}

const udClass = new Uint16Array(40320).fill(65535);
const udSym = new Uint8Array(40320);
const udRep: number[] = [];
const udStab: number[] = [];
{
  const p = new Int8Array(8), np = new Int8Array(8);
  for (let i = 0; i < 40320; i++) {
    if (udClass[i] !== 65535) continue;
    const cid = udRep.length; udRep.push(i); decodePerm8(i, p); let stab = 0;
    for (let s = 0; s < 16; s++) {
      for (let k = 0; k < 8; k++) np[eSlotMap[s][k]] = eSlotMap[s][p[k]];
      const j = encodePerm8(np);
      if (j === i) stab |= (1 << s);
      if (udClass[j] === 65535) { udClass[j] = cid; udSym[j] = symInv[s]; }
    }
    udStab.push(stab);
  }
}

const slice2Conj = new Uint8Array(24 * 16);
{
  const p4 = new Int8Array(4), np4 = new Int8Array(4);
  for (let i = 0; i < 24; i++) {
    decodePerm4(i, p4);
    for (let s = 0; s < 16; s++) {
      for (let k = 0; k < 4; k++) np4[eSlotMap[s][8 + k] - 8] = eSlotMap[s][8 + p4[k]] - 8;
      slice2Conj[i * 16 + s] = encodePerm4(np4);
    }
  }
}

function buildPhase2Pdb(rep: number[], stabArr: number[], moveTbl: Uint16Array, cls: Uint16Array, sym: Uint8Array): Uint8Array {
  const pdb = new Uint8Array(rep.length * 24).fill(255);
  const q = new Int32Array(rep.length * 24);
  let head = 0, tail = 0;
  pdb[0] = 0; q[tail++] = 0;
  while (head < tail) {
    const u = q[head++], nd = pdb[u] + 1, cid = (u / 24) | 0, sl = u - cid * 24, cur = rep[cid];
    for (let mi = 0; mi < 10; mi++) {
      const nv = moveTbl[cur * 10 + mi], nsl = slice2Move[sl * 10 + mi];
      const ncid = cls[nv], nsl2 = slice2Conj[nsl * 16 + sym[nv]], v = ncid * 24 + nsl2;
      if (pdb[v] === 255) {
        pdb[v] = nd; q[tail++] = v;
        const stab = stabArr[ncid];
        if (stab !== 1) {
          for (let t = 1; t < 16; t++) if ((stab >> t) & 1) {
            const sv = ncid * 24 + slice2Conj[nsl2 * 16 + t];
            if (pdb[sv] === 255) { pdb[sv] = nd; q[tail++] = sv; }
          }
        }
      }
    }
  }
  return pdb;
}
const cpSlice2Pdb = buildPhase2Pdb(cpRep, cpStab, cpMove2, cpClass, cpSym);
const udSlice2Pdb = buildPhase2Pdb(udRep, udStab, udMove2, udClass, udSym);

// Exact Phase 2 hash table for all states at distance <= 6 (~146,635 states)
const P2_BITS = 19, P2_MASK = (1 << P2_BITS) - 1;
const p2Key = new Uint32Array(1 << P2_BITS);
const p2Val = new Uint32Array(1 << P2_BITS);
function p2Hash(key: number, sl2: number): number {
  const h = Math.imul(key ^ (sl2 * 2654435761), 0x85ebca6b);
  return ((h ^ (h >>> 15)) >>> 0) & P2_MASK;
}
function p2Insert(cp: number, ud: number, sl2: number, val: number): void {
  const key = (((cp << 16) | ud) + 1) >>> 0;
  let idx = p2Hash(key, sl2);
  while (p2Key[idx] !== 0) {
    if (p2Key[idx] === key && ((p2Val[idx] >>> 27) === sl2)) return;
    idx = (idx + 1) & P2_MASK;
  }
  p2Key[idx] = key;
  p2Val[idx] = ((sl2 << 27) | val) >>> 0;
}
{
  const dfsP2 = (depth: number, maxD: number, cp: number, ud: number, sl2: number, last: number, packed: number): void => {
    if (depth === maxD) { p2Insert(cp, ud, sl2, (packed << 3) | maxD); return; }
    const next = NEXT2[last], cpB = cp * 10, udB = ud * 10, slB = sl2 * 10;
    for (let i = 0; i < next.length; i++) {
      const mi = next[i];
      dfsP2(depth + 1, maxD, cpMove2[cpB + mi], udMove2[udB + mi], slice2Move[slB + mi], MOVES2_FACE[mi], (packed << 4) | INV_M2[mi]);
    }
  };
  for (let d = 0; d <= 6; d++) dfsP2(0, d, 0, 0, 0, 6, 0);
}

// L1-Cache-Blocked FlipSliceTwist PDB (exact 0..9, 10+ unvisited; 70.5 MB)
const ROW_BYTES = 1094;
const fsClass = new Uint16Array(2048 * 495).fill(65535);
const fsSym = new Uint8Array(2048 * 495);
const fsRep: number[] = [];
const fsStab: number[] = [];
{
  const slice1Conj = new Uint16Array(495 * 16), slice1FlipMask = new Uint16Array(495 * 16), flipPerm16 = new Uint16Array(2048 * 16);
  const eo = new Int8Array(12), neo = new Int8Array(12), ep = new Int8Array(12), nep = new Int8Array(12);
  for (let fl = 0; fl < 2048; fl++) { decodeEO(fl, eo); for (let s = 0; s < 16; s++) { for (let p = 0; p < 12; p++) neo[eSlotMap[s][p]] = eo[p]; flipPerm16[fl * 16 + s] = encodeEO(neo); } }
  for (let sl = 0; sl < 495; sl++) {
    decodeSlice1(sl, ep);
    for (let s = 0; s < 16; s++) {
      const efSlice = eFlipMap[s][8];
      for (let p = 0; p < 12; p++) { const np = eSlotMap[s][p]; nep[np] = ep[p] >= 8 ? 8 : 0; neo[np] = (ep[p] >= 8 ? efSlice : 0) ^ eFlipMap[s][p]; }
      slice1Conj[sl * 16 + s] = encodeSlice1(nep);
      slice1FlipMask[sl * 16 + s] = encodeEO(neo);
    }
  }
  for (let fl = 0; fl < 2048; fl++) {
    const flB = fl * 495, fpB = fl * 16;
    for (let sl = 0; sl < 495; sl++) {
      const idx = flB + sl; if (fsClass[idx] !== 65535) continue;
      const cid = fsRep.length; fsRep.push(idx);
      const slB = sl * 16; let stab = 0;
      for (let s = 0; s < 16; s++) {
        const nidx = (flipPerm16[fpB + s] ^ slice1FlipMask[slB + s]) * 495 + slice1Conj[slB + s];
        if (nidx === idx) stab |= (1 << s);
        if (fsClass[nidx] === 65535) { fsClass[nidx] = cid; fsSym[nidx] = symInv[s]; }
      }
      fsStab.push(stab);
    }
  }
}
const N_FS_CLASS = fsRep.length;
const fstPdb = new Uint8Array(N_FS_CLASS * ROW_BYTES).fill(0xAA);
{
  const coMoveSym = new Uint16Array(18 * 16 * 2187);
  for (let m = 0; m < 18; m++) for (let s = 0; s < 16; s++) {
    const base = (m * 16 + s) * 2187;
    for (let tw = 0; tw < 2187; tw++) coMoveSym[base + tw] = coConj[coMove[tw * 18 + m] * 16 + s];
  }
  const fsClassMove = new Uint16Array(N_FS_CLASS * 18), fsSymMove = new Uint8Array(N_FS_CLASS * 18);
  for (let cid = 0; cid < N_FS_CLASS; cid++) {
    const raw = fsRep[cid], fl = (raw / 495) | 0, sl = raw - fl * 495, flB = fl * 18, slB = sl * 18, outB = cid * 18;
    for (let m = 0; m < 18; m++) { const nraw = flipMove[flB + m] * 495 + slice1Move[slB + m]; fsClassMove[outB + m] = fsClass[nraw]; fsSymMove[outB + m] = fsSym[nraw]; }
  }
  fstPdb[0] = 0xA0;
  const twList = new Int16Array(2187);
  const hasDepth = new Uint8Array(N_FS_CLASS);
  const nextHasDepth = new Uint8Array(N_FS_CLASS);
  hasDepth[0] = 1;
  for (let d = 0; d <= 8; d++) {
    const nd = d + 1;
    nextHasDepth.fill(0);
    for (let cid = 0; cid < N_FS_CLASS; cid++) {
      if (!hasDepth[cid]) continue;
      const rowOff = cid * ROW_BYTES;
      let cnt = 0;
      for (let b = 0; b < 1093; b++) {
        const byte = fstPdb[rowOff + b];
        if ((byte & 15) === d) twList[cnt++] = b << 1;
        if ((byte >>> 4) === d) twList[cnt++] = (b << 1) | 1;
      }
      if ((fstPdb[rowOff + 1093] & 15) === d) twList[cnt++] = 2186;
      if (cnt === 0) continue;
      const mBase = cid * 18;
      for (let m = 0; m < 18; m++) {
        const ncid = fsClassMove[mBase + m], nsym = fsSymMove[mBase + m], nRowOff = ncid * ROW_BYTES, cmsBase = (m * 16 + nsym) * 2187, stab = fsStab[ncid];
        let touched = false;
        if (stab === 1) {
          for (let k = 0; k < cnt; k++) {
            const ntw = coMoveSym[cmsBase + twList[k]], bi = nRowOff + (ntw >> 1), byte = fstPdb[bi];
            if (ntw & 1) { if ((byte >>> 4) === 10) { fstPdb[bi] = (byte & 0x0F) | (nd << 4); touched = true; } }
            else { if ((byte & 15) === 10) { fstPdb[bi] = (byte & 0xF0) | nd; touched = true; } }
          }
        } else {
          for (let k = 0; k < cnt; k++) {
            const ntw = coMoveSym[cmsBase + twList[k]], bi = nRowOff + (ntw >> 1), byte = fstPdb[bi];
            if (((ntw & 1) ? (byte >>> 4) : (byte & 15)) === 10) {
              fstPdb[bi] = (ntw & 1) ? ((byte & 0x0F) | (nd << 4)) : ((byte & 0xF0) | nd);
              touched = true;
              for (let s = 1; s < 16; s++) if ((stab >> s) & 1) {
                const stw = coConj[ntw * 16 + s], sbi = nRowOff + (stw >> 1), sb = fstPdb[sbi];
                if (stw & 1) { if ((sb >>> 4) === 10) fstPdb[sbi] = (sb & 0x0F) | (nd << 4); }
                else { if ((sb & 15) === 10) fstPdb[sbi] = (sb & 0xF0) | nd; }
              }
            }
          }
        }
        if (touched) nextHasDepth[ncid] = 1;
      }
    }
    hasDepth.set(nextHasDepth);
  }
}

// Exact 8-Corner PDB (D4h sym-reduced, 6.05 MB, exact distances 0..11)
const N_CP_CLASS = cpRep.length;
const cornerPdb = new Uint8Array(N_CP_CLASS * 2187).fill(255);
{
  const cpClassMove = new Uint16Array(N_CP_CLASS * 18), cpSymMove = new Uint8Array(N_CP_CLASS * 18);
  for (let cid = 0; cid < N_CP_CLASS; cid++) {
    const cp = cpRep[cid];
    for (let m = 0; m < 18; m++) { const ncp = cpMove[cp * 18 + m]; cpClassMove[cid * 18 + m] = cpClass[ncp]; cpSymMove[cid * 18 + m] = cpSym[ncp]; }
  }
  const total = N_CP_CLASS * 2187;
  cornerPdb[0] = 0; let done = 1;
  for (let d = 0; done < total; d++) {
    const nd = d + 1;
    if (d < 8) {
      for (let cid = 0; cid < N_CP_CLASS; cid++) {
        const row = cid * 2187, mBase = cid * 18;
        for (let co = 0; co < 2187; co++) {
          if (cornerPdb[row + co] !== d) continue;
          const coBase = co * 18;
          for (let m = 0; m < 18; m++) {
            const ncid = cpClassMove[mBase + m], nco2 = coConj[coMove[coBase + m] * 16 + cpSymMove[mBase + m]], nidx = ncid * 2187 + nco2;
            if (cornerPdb[nidx] === 255) {
              cornerPdb[nidx] = nd; done++;
              const stab = cpStab[ncid];
              if (stab !== 1) for (let s = 1; s < 16; s++) if ((stab >> s) & 1) {
                const sidx = ncid * 2187 + coConj[nco2 * 16 + s];
                if (cornerPdb[sidx] === 255) { cornerPdb[sidx] = nd; done++; }
              }
            }
          }
        }
      }
    } else {
      for (let cid = 0; cid < N_CP_CLASS; cid++) {
        const row = cid * 2187, mBase = cid * 18;
        for (let co = 0; co < 2187; co++) {
          if (cornerPdb[row + co] !== 255) continue;
          const coBase = co * 18;
          for (let m = 0; m < 18; m++) {
            const ncid = cpClassMove[mBase + m], nco2 = coConj[coMove[coBase + m] * 16 + cpSymMove[mBase + m]];
            if (cornerPdb[ncid * 2187 + nco2] === d) { cornerPdb[row + co] = nd; done++; break; }
          }
        }
      }
    }
  }
}

// Exact full-cube hash table for all 621,649 states at distance <= 5
const e3Decode = new Uint8Array(1320 * 3);
const e3Encode = new Int16Array(12 * 12 * 12).fill(-1);
{
  let id = 0;
  for (let a = 0; a < 12; a++) for (let b = 0; b < 12; b++) if (b !== a) for (let c = 0; c < 12; c++) if (c !== a && c !== b) {
    e3Encode[(a * 12 + b) * 12 + c] = id; e3Decode[id * 3] = a; e3Decode[id * 3 + 1] = b; e3Decode[id * 3 + 2] = c; id++;
  }
}
const edgeSlotNext = Array.from({ length: 18 }, () => new Uint8Array(12));
const edgeFlipNext = Array.from({ length: 18 }, () => new Uint8Array(12));
for (let m = 0; m < 18; m++) { const c = MOVE_CUBES[m]; for (let to = 0; to < 12; to++) { edgeSlotNext[m][c.ep[to]] = to; edgeFlipNext[m][c.ep[to]] = c.eo[to]; } }
const e3Move = new Uint16Array(10560 * 18);
for (let pos = 0; pos < 1320; pos++) {
  const a = e3Decode[pos * 3], b = e3Decode[pos * 3 + 1], c = e3Decode[pos * 3 + 2];
  for (let m = 0; m < 18; m++) {
    const npos = e3Encode[(edgeSlotNext[m][a] * 12 + edgeSlotNext[m][b]) * 12 + edgeSlotNext[m][c]];
    const fm = (edgeFlipNext[m][a] << 2) | (edgeFlipNext[m][b] << 1) | edgeFlipNext[m][c];
    for (let ori = 0; ori < 8; ori++) e3Move[(pos * 8 + ori) * 18 + m] = (npos << 3) | (ori ^ fm);
  }
}
const getE3 = (cube: Cube, a: number, b: number, c: number): number => {
  const pa = cube.ep.indexOf(a), pb = cube.ep.indexOf(b), pc = cube.ep.indexOf(c);
  return (e3Encode[(pa * 12 + pb) * 12 + pc] << 3) | ((cube.eo[pa] << 2) | (cube.eo[pb] << 1) | cube.eo[pc]);
};

const D5_BITS = 21, D5_MASK = (1 << D5_BITS) - 1;
const d5K1 = new Uint32Array(1 << D5_BITS);
const d5K2 = new Uint32Array(1 << D5_BITS);
const d5Val = new Uint32Array(1 << D5_BITS);
function hashState1(cp: number, co: number, e0: number, e1: number, e2: number, e3: number): number {
  let h = (cp * 2654435761) ^ (co * 2246822519) ^ (e0 * 3266489917) ^ (e1 * 668265263) ^ (e2 * 374761393) ^ (e3 * 1274126177);
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return ((h ^ (h >>> 16)) >>> 0) || 1;
}
function hashState2(cp: number, co: number, e0: number, e1: number, e2: number, e3: number): number {
  let h = (cp * 374761393) ^ (co * 668265263) ^ (e0 * 1274126177) ^ (e1 * 2654435761) ^ (e2 * 2246822519) ^ (e3 * 3266489917);
  h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d);
  h = Math.imul(h ^ (h >>> 12), 0x297a2d39);
  return ((h ^ (h >>> 15)) >>> 0) || 1;
}
const SOLVED_C = new Cube();
const S_E0 = getE3(SOLVED_C, 0, 1, 2), S_E1 = getE3(SOLVED_C, 3, 4, 5), S_E2 = getE3(SOLVED_C, 6, 7, 8), S_E3 = getE3(SOLVED_C, 9, 10, 11);
function d5Insert(cp: number, co: number, e0: number, e1: number, e2: number, e3: number, val: number): void {
  const k1 = hashState1(cp, co, e0, e1, e2, e3), k2 = hashState2(cp, co, e0, e1, e2, e3);
  let idx = k1 & D5_MASK;
  while (d5K1[idx] !== 0) { if (d5K1[idx] === k1 && d5K2[idx] === k2) return; idx = (idx + 1) & D5_MASK; }
  d5K1[idx] = k1; d5K2[idx] = k2; d5Val[idx] = val;
}
{
  const dfsD5 = (depth: number, maxD: number, cp: number, co: number, e0: number, e1: number, e2: number, e3: number, last: number, packed: number): void => {
    if (depth === maxD) { d5Insert(cp, co, e0, e1, e2, e3, ((packed << 3) | maxD) >>> 0); return; }
    const next = NEXT1[last], cpB = cp * 18, coB = co * 18, e0B = e0 * 18, e1B = e1 * 18, e2B = e2 * 18, e3B = e3 * 18;
    for (let i = 0; i < next.length; i++) {
      const m = next[i];
      dfsD5(depth + 1, maxD, cpMove[cpB + m], coMove[coB + m], e3Move[e0B + m], e3Move[e1B + m], e3Move[e2B + m], e3Move[e3B + m], (m / 3) | 0, (packed << 5) | INV_MOVE[m]);
    }
  };
  for (let d = 0; d <= 5; d++) dfsD5(0, d, 0, 0, S_E0, S_E1, S_E2, S_E3, 6, 0);
}

// ============================================================
// 5. Move Simplification
// ============================================================
function simplifyMoves(moves: readonly number[]): number[] {
  let a = Array.from(moves);
  let changed = true;
  while (changed) {
    changed = false;
    for (let i = 0; i + 1 < a.length; i++) {
      if (((a[i] / 3) | 0) === ((a[i + 1] / 3) | 0) + 3) {
        const t = a[i]; a[i] = a[i + 1]; a[i + 1] = t; changed = true;
      }
    }
    const out: number[] = [];
    for (let i = 0; i < a.length; i++) {
      if (out.length > 0 && ((out[out.length - 1] / 3) | 0) === ((a[i] / 3) | 0)) {
        const f = (a[i] / 3) | 0;
        const p = ((out[out.length - 1] % 3) + 1 + (a[i] % 3) + 1) % 4;
        if (p === 0) out.pop(); else out[out.length - 1] = f * 3 + (p - 1);
        changed = true;
      } else {
        out.push(a[i]);
      }
    }
    a = out;
  }
  return a;
}

// ============================================================
// 6. Stage 1: 3-Axis-Pruned 6-View Two-Phase (FST9 + L1 filters + P2D6)
// ============================================================
interface TPView {
  sInv: number;
  inv: boolean;
  tw0: number; fl0: number; sl0: number; cp0: number;
  tw1: number; fl1: number; sl1: number;
  tw2: number; fl2: number; sl2: number;
  ep0: Int8Array;
  d1: number;
  rootIdx: number;
}

function buildViews(cube: Cube, invCube: Cube): TPView[] {
  const views: TPView[] = [];
  for (let ai = 0; ai < 3; ai++) {
    const s = AXIS_SYMS[ai], sInv = symInv[s];
    for (let inv = 0; inv < 2; inv++) {
      const c0 = conjugateCube(inv ? invCube : cube, s);
      const c1 = conjugateCube(c0, AXIS_SYMS[1]);
      const c2 = conjugateCube(c0, AXIS_SYMS[2]);
      views.push({
        sInv, inv: !!inv,
        tw0: encodeCO(c0.co), fl0: encodeEO(c0.eo), sl0: encodeSlice1(c0.ep), cp0: encodePerm8(c0.cp),
        tw1: encodeCO(c1.co), fl1: encodeEO(c1.eo), sl1: encodeSlice1(c1.ep),
        tw2: encodeCO(c2.co), fl2: encodeEO(c2.eo), sl2: encodeSlice1(c2.ep),
        ep0: c0.ep.slice(),
        d1: 0,
        rootIdx: 0,
      });
    }
  }
  return views;
}

function solveTwoPhase6(
  views: TPView[],
  nodeBudget: number,
  initialBest: number[] | null = null
): { moves: number[] | null; nodes: number } {
  let bestMoves: number[] | null = initialBest ? initialBest.slice() : null;
  let bestLen = initialBest ? initialBest.length : 23;
  let nodes = 0, curLimit = 0, p2FoundLen = -1;
  const path = new Int8Array(40);
  const epBuf = new Int8Array(12), epTmp = new Int8Array(12), slBuf = new Int8Array(4);

  function phase2(depth: number, togo: number, cp: number, ud: number, sl2: number, last: number): boolean {
    if (togo <= 6) {
      const key = (((cp << 16) | ud) + 1) >>> 0;
      let idx = p2Hash(key, sl2);
      while (p2Key[idx] !== 0) {
        if (p2Key[idx] === key && ((p2Val[idx] >>> 27) === sl2)) {
          const val = p2Val[idx], d = val & 7;
          if (d <= togo) {
            let pk = (val >>> 3) & 0xFFFFFF;
            for (let i = 0; i < d; i++) { path[depth + i] = MOVES2[pk & 15]; pk >>>= 4; }
            p2FoundLen = depth + d;
            return true;
          }
          return false;
        }
        idx = (idx + 1) & P2_MASK;
      }
      return false;
    }
    if (++nodes > curLimit) return false;
    const h = Math.max(
      cpSlice2Pdb[cpClass[cp] * 24 + slice2Conj[sl2 * 16 + cpSym[cp]]],
      udSlice2Pdb[udClass[ud] * 24 + slice2Conj[sl2 * 16 + udSym[ud]]]
    );
    if (h > togo) return false;
    const next = NEXT2[last], cpB = cp * 10, udB = ud * 10, slB = sl2 * 10, nt = togo - 1;
    for (let i = 0; i < next.length; i++) {
      const mi = next[i];
      path[depth] = MOVES2[mi];
      if (phase2(depth + 1, nt, cpMove2[cpB + mi], udMove2[udB + mi], slice2Move[slB + mi], MOVES2_FACE[mi])) return true;
      if (nodes > curLimit) return false;
    }
    return false;
  }

  function recordSol(v: TPView, len: number): void {
    const raw = new Array<number>(len);
    const map = symMove[v.sInv];
    if (!v.inv) for (let i = 0; i < len; i++) raw[i] = map[path[i]];
    else for (let i = 0; i < len; i++) raw[i] = INV_MOVE[map[path[len - 1 - i]]];
    const simp = simplifyMoves(raw);
    if (simp.length < bestLen) { bestMoves = simp; bestLen = simp.length; }
  }

  function startPhase2(v: TPView, d1: number, cp: number): void {
    for (let k = 0; k < 12; k++) epBuf[k] = v.ep0[k];
    for (let i = 0; i < d1; i++) {
      const mc = MOVE_CUBES[path[i]].ep;
      for (let k = 0; k < 12; k++) epTmp[k] = epBuf[mc[k]];
      for (let k = 0; k < 12; k++) epBuf[k] = epTmp[k];
    }
    const ud = encodePerm8(epBuf);
    for (let k = 0; k < 4; k++) slBuf[k] = epBuf[8 + k] - 8;
    const sl2 = encodePerm4(slBuf);
    const d2min = Math.max(
      cpSlice2Pdb[cpClass[cp] * 24 + slice2Conj[sl2 * 16 + cpSym[cp]]],
      udSlice2Pdb[udClass[ud] * 24 + slice2Conj[sl2 * 16 + udSym[ud]]]
    );
    const d2Limit = bestMoves === null ? 11 : (d1 <= 8 ? 11 : d1 === 9 ? 10 : d1 === 10 ? 9 : 8);
    const maxD2 = Math.min(bestLen - 1 - d1, d2Limit);
    if (d2min > maxD2) return;
    const last = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
    if (d2min <= 6) {
      if (phase2(d1, Math.min(6, maxD2), cp, ud, sl2, last)) { recordSol(v, p2FoundLen); return; }
    }
    for (let d2 = Math.max(d2min, 7); d2 <= maxD2; d2++) {
      if (phase2(d1, d2, cp, ud, sl2, last)) { recordSol(v, p2FoundLen); return; }
      if (nodes > curLimit) return;
    }
  }

  function phase1(
    v: TPView, depth: number, togo: number,
    tw0: number, fl0: number, sl0: number, cp0: number,
    tw1: number, fl1: number, sl1: number,
    tw2: number, fl2: number, sl2: number,
    last: number
  ): void {
    if (togo === 0) {
      if (tw0 === 0 && fl0 === 0 && sl0 === 0 && (depth === 0 || !IN_MOVES2[path[depth - 1]])) {
        startPhase2(v, depth, cp0);
      }
      return;
    }
    const next = NEXT1[last];
    const tw0B = tw0 * 18, fl0B = fl0 * 18, sl0B = sl0 * 18, cp0B = cp0 * 18;
    if (togo === 1) {
      for (let i = 0; i < next.length; i++) {
        const m = next[i];
        if (IN_MOVES2[m]) continue;
        if (coMove[tw0B + m] !== 0) continue;
        if (flipMove[fl0B + m] !== 0) continue;
        if (slice1Move[sl0B + m] !== 0) continue;
        path[depth] = m;
        startPhase2(v, depth + 1, cpMove[cp0B + m]);
        if (nodes > curLimit || depth + 1 >= bestLen) return;
      }
      return;
    }
    const nt = togo - 1;
    const rem = bestLen - 1 - (depth + 1);
    const tw1B = tw1 * 18, fl1B = fl1 * 18, sl1B = sl1 * 18;
    const tw2B = tw2 * 18, fl2B = fl2 * 18, sl2B = sl2 * 18;

    for (let i = 0; i < next.length; i++) {
      if (++nodes > curLimit) return;
      const m = next[i];
      // 1. Axis 0 (Phase 1 distance <= nt)
      const ntw0 = coMove[tw0B + m];
      if (nt < 6 && twistDist[ntw0] > nt) continue;
      const nfl0 = flipMove[fl0B + m];
      if (nt < 7 && flipDist[nfl0] > nt) continue;
      const nsl0 = slice1Move[sl0B + m];
      if (nt < 5 && sliceDist[nsl0] > nt) continue;
      if (nt < 10) {
        const fs0 = nfl0 * 495 + nsl0;
        const tw0c = coConj[ntw0 * 16 + fsSym[fs0]];
        const b0 = fstPdb[fsClass[fs0] * ROW_BYTES + (tw0c >> 1)];
        if (((tw0c & 1) ? (b0 >>> 4) : (b0 & 15)) > nt) continue;
      }

      // 2. Total-length pruning via Axis 1 & Axis 2 FST9 when rem < 10
      const m1 = axis1Move[m], m2 = axis2Move[m];
      const ntw1 = coMove[tw1B + m1], nfl1 = flipMove[fl1B + m1], nsl1 = slice1Move[sl1B + m1];
      if (rem < 10) {
        if (rem < 6 && twistDist[ntw1] > rem) continue;
        if (rem < 7 && flipDist[nfl1] > rem) continue;
        if (rem < 5 && sliceDist[nsl1] > rem) continue;
        const fs1 = nfl1 * 495 + nsl1;
        const tw1c = coConj[ntw1 * 16 + fsSym[fs1]];
        const b1 = fstPdb[fsClass[fs1] * ROW_BYTES + (tw1c >> 1)];
        if (((tw1c & 1) ? (b1 >>> 4) : (b1 & 15)) > rem) continue;
      }
      const ntw2 = coMove[tw2B + m2], nfl2 = flipMove[fl2B + m2], nsl2 = slice1Move[sl2B + m2];
      if (rem < 10) {
        if (rem < 6 && twistDist[ntw2] > rem) continue;
        if (rem < 7 && flipDist[nfl2] > rem) continue;
        if (rem < 5 && sliceDist[nsl2] > rem) continue;
        const fs2 = nfl2 * 495 + nsl2;
        const tw2c = coConj[ntw2 * 16 + fsSym[fs2]];
        const b2 = fstPdb[fsClass[fs2] * ROW_BYTES + (tw2c >> 1)];
        if (((tw2c & 1) ? (b2 >>> 4) : (b2 & 15)) > rem) continue;
      }

      // 3. CornerPDB total-length pruning when rem <= 10
      const ncp0 = cpMove[cp0B + m];
      if (rem <= 10 && cornerPdb[cpClass[ncp0] * 2187 + coConj[ntw0 * 16 + cpSym[ncp0]]] > rem) continue;

      path[depth] = m;
      phase1(v, depth + 1, nt, ntw0, nfl0, nsl0, ncp0, ntw1, nfl1, nsl1, ntw2, nfl2, nsl2, (m / 3) | 0);
      if (nodes > curLimit || depth + togo >= bestLen) return;
    }
  }

  const perView = Math.floor(nodeBudget / 6);
  const viewNodes = new Int32Array(6);

  // Interleave all 6 views by their current d1, resuming seamlessly at (v.d1, v.rootIdx) with ZERO repeated work!
  for (;;) {
    // Find minimum v.d1 among active views
    let minActiveD1 = 999;
    for (let vi = 0; vi < 6; vi++) {
      const v = views[vi];
      if (v.d1 < bestLen && (viewNodes[vi] < perView || bestMoves === null)) {
        if (v.d1 < minActiveD1) minActiveD1 = v.d1;
      }
    }
    if (minActiveD1 >= bestLen) break;

    let progressed = false;
    for (let vi = 0; vi < 6; vi++) {
      const v = views[vi];
      if (v.d1 !== minActiveD1 || v.d1 >= bestLen) continue;
      if (viewNodes[vi] >= perView && bestMoves !== null) continue;
      progressed = true;

      const d1 = v.d1;
      if (d1 < 10) {
        const fs = v.fl0 * 495 + v.sl0;
        const tw2 = coConj[v.tw0 * 16 + fsSym[fs]];
        const byte = fstPdb[fsClass[fs] * ROW_BYTES + (tw2 >> 1)];
        if (((tw2 & 1) ? (byte >>> 4) : (byte & 15)) > d1) {
          v.d1 = d1 + 1;
          v.rootIdx = 0;
          continue;
        }
      }

      const before = nodes;
      curLimit = bestMoves === null ? before + 500_000 : before + Math.max(0, perView - viewNodes[vi]);

      if (d1 === 0) {
        if (v.tw0 === 0 && v.fl0 === 0 && v.sl0 === 0) startPhase2(v, 0, v.cp0);
        v.d1 = 1;
        v.rootIdx = 0;
      } else {
        // Expand root moves starting from v.rootIdx!
        const next0 = NEXT1[6];
        const nt = d1 - 1;
        const tw0B = v.tw0 * 18, fl0B = v.fl0 * 18, sl0B = v.sl0 * 18, cp0B = v.cp0 * 18;
        const tw1B = v.tw1 * 18, fl1B = v.fl1 * 18, sl1B = v.sl1 * 18;
        const tw2B = v.tw2 * 18, fl2B = v.fl2 * 18, sl2B = v.sl2 * 18;
        let finishedAll = true;
        for (let ri = v.rootIdx; ri < next0.length; ri++) {
          if (d1 >= bestLen) { finishedAll = false; break; }
          if (nodes > curLimit) { finishedAll = false; break; }
          const m = next0[ri];
          if (d1 === 1) {
            if (!IN_MOVES2[m] && coMove[tw0B + m] === 0 && flipMove[fl0B + m] === 0 && slice1Move[sl0B + m] === 0) {
              path[0] = m;
              startPhase2(v, 1, cpMove[cp0B + m]);
            }
          } else {
            const ntw0 = coMove[tw0B + m], nfl0 = flipMove[fl0B + m], nsl0 = slice1Move[sl0B + m];
            let ok = true;
            if (nt < 6 && twistDist[ntw0] > nt) ok = false;
            else if (nt < 7 && flipDist[nfl0] > nt) ok = false;
            else if (nt < 5 && sliceDist[nsl0] > nt) ok = false;
            else if (nt < 10) {
              const fs0 = nfl0 * 495 + nsl0, tw0c = coConj[ntw0 * 16 + fsSym[fs0]];
              const b0 = fstPdb[fsClass[fs0] * ROW_BYTES + (tw0c >> 1)];
              if (((tw0c & 1) ? (b0 >>> 4) : (b0 & 15)) > nt) ok = false;
            }
            if (ok) {
              const m1 = axis1Move[m], m2 = axis2Move[m];
              const ncp0 = cpMove[cp0B + m];
              path[0] = m;
              phase1(
                v, 1, nt,
                ntw0, nfl0, nsl0, ncp0,
                coMove[tw1B + m1], flipMove[fl1B + m1], slice1Move[sl1B + m1],
                coMove[tw2B + m2], flipMove[fl2B + m2], slice1Move[sl2B + m2],
                (m / 3) | 0
              );
            }
          }
          if (nodes > curLimit) { finishedAll = false; break; }
          v.rootIdx = ri + 1;
        }
        if (finishedAll) {
          v.d1 = d1 + 1;
          v.rootIdx = 0;
        }
      }
      viewNodes[vi] += nodes - before;
    }
    if (!progressed) break;
  }
  return { moves: bestMoves, nodes };
}

// ============================================================
// 7. Stage 2: Exact IDA* (3-Axis FST9 + CornerPDB + L1 filters + DEPTH5_MAP)
// ============================================================
const idaPath = new Int8Array(32);
let idaNodes = 0, idaLimit = 0, idaFoundLen = -1;

function idaSearch(
  cube: Cube,
  maxDepth: number,
  nodeBudget: number,
  minDepth = 0,
  forbidFirstMove = -1
): { moves: number[] | null; nodes: number; exhausted: boolean } {
  const c0 = cube, c1 = conjugateCube(cube, AXIS_SYMS[1]), c2 = conjugateCube(cube, AXIS_SYMS[2]);
  const tw0 = encodeCO(c0.co), fl0 = encodeEO(c0.eo), sl0 = encodeSlice1(c0.ep), cp0 = encodePerm8(c0.cp);
  const tw1 = encodeCO(c1.co), fl1 = encodeEO(c1.eo), sl1 = encodeSlice1(c1.ep);
  const tw2 = encodeCO(c2.co), fl2 = encodeEO(c2.eo), sl2 = encodeSlice1(c2.ep);
  const e0_0 = getE3(c0, 0, 1, 2), e1_0 = getE3(c0, 3, 4, 5), e2_0 = getE3(c0, 6, 7, 8), e3_0 = getE3(c0, 9, 10, 11);

  const fstH = (tw: number, fl: number, sl: number): number => {
    const fs = fl * 495 + sl, tw2 = coConj[tw * 16 + fsSym[fs]];
    const byte = fstPdb[fsClass[fs] * ROW_BYTES + (tw2 >> 1)];
    return (tw2 & 1) ? (byte >>> 4) : (byte & 15);
  };
  const h0 = Math.max(
    fstH(tw0, fl0, sl0), fstH(tw1, fl1, sl1), fstH(tw2, fl2, sl2),
    cornerPdb[cpClass[cp0] * 2187 + coConj[tw0 * 16 + cpSym[cp0]]]
  );
  if (h0 > maxDepth) return { moves: null, nodes: 1, exhausted: true };

  if (forbidFirstMove < 0 && h0 <= 5) {
    const k1 = hashState1(cp0, tw0, e0_0, e1_0, e2_0, e3_0);
    const k2 = hashState2(cp0, tw0, e0_0, e1_0, e2_0, e3_0);
    let idx = k1 & D5_MASK;
    while (d5K1[idx] !== 0) {
      if (d5K1[idx] === k1 && d5K2[idx] === k2) {
        const val = d5Val[idx], d = val & 7;
        if (d <= maxDepth) {
          const out: number[] = []; let pk = val >>> 3;
          for (let i = 0; i < d; i++) { out.push(pk & 31); pk >>>= 5; }
          if (cube.clone().apply(out).isSolved()) return { moves: out, nodes: 1, exhausted: false };
        }
        break;
      }
      idx = (idx + 1) & D5_MASK;
    }
    if (maxDepth <= 5) return { moves: null, nodes: 1, exhausted: true };
  }

  idaNodes = 0; idaLimit = nodeBudget; idaFoundLen = -1;

  // Deterministic root move ordering: lowest child heuristic first
  const rootOrder = new Int8Array(18);
  {
    const scored: { m: number; h: number }[] = [];
    for (let m = 0; m < 18; m++) {
      const ntw0 = coMove[tw0 * 18 + m], nfl0 = flipMove[fl0 * 18 + m], nsl0 = slice1Move[sl0 * 18 + m], ncp0 = cpMove[cp0 * 18 + m];
      const m1 = axis1Move[m], m2 = axis2Move[m];
      const hc = cornerPdb[cpClass[ncp0] * 2187 + coConj[ntw0 * 16 + cpSym[ncp0]]];
      const hSum =
        fstH(ntw0, nfl0, nsl0) +
        fstH(coMove[tw1 * 18 + m1], flipMove[fl1 * 18 + m1], slice1Move[sl1 * 18 + m1]) +
        fstH(coMove[tw2 * 18 + m2], flipMove[fl2 * 18 + m2], slice1Move[sl2 * 18 + m2]) +
        hc;
      scored.push({ m, h: hSum * 32 + m });
    }
    scored.sort((a, b) => a.h - b.h);
    for (let i = 0; i < 18; i++) rootOrder[i] = scored[i].m;
  }

  function dfs(
    depth: number, togo: number,
    tw0: number, fl0: number, sl0: number, cp0: number,
    tw1: number, fl1: number, sl1: number,
    tw2: number, fl2: number, sl2: number,
    last: number
  ): boolean {
    if (togo === 5) {
      let e0 = e0_0, e1 = e1_0, e2 = e2_0, e3 = e3_0;
      for (let i = 0; i < depth; i++) {
        const pm = idaPath[i];
        e0 = e3Move[e0 * 18 + pm]; e1 = e3Move[e1 * 18 + pm];
        e2 = e3Move[e2 * 18 + pm]; e3 = e3Move[e3 * 18 + pm];
      }
      const k1 = hashState1(cp0, tw0, e0, e1, e2, e3);
      const k2 = hashState2(cp0, tw0, e0, e1, e2, e3);
      let idx = k1 & D5_MASK;
      while (d5K1[idx] !== 0) {
        if (d5K1[idx] === k1 && d5K2[idx] === k2) {
          const val = d5Val[idx], d = val & 7;
          let pk = val >>> 3;
          for (let i = 0; i < d; i++) { idaPath[depth + i] = pk & 31; pk >>>= 5; }
          idaFoundLen = depth + d;
          return true;
        }
        idx = (idx + 1) & D5_MASK;
      }
      return false;
    }

    const next = depth === 0 ? rootOrder : NEXT1[last];
    const nt = togo - 1;
    const tw0B = tw0 * 18, fl0B = fl0 * 18, sl0B = sl0 * 18, cp0B = cp0 * 18;
    const tw1B = tw1 * 18, fl1B = fl1 * 18, sl1B = sl1 * 18;
    const tw2B = tw2 * 18, fl2B = fl2 * 18, sl2B = sl2 * 18;

    if (nt >= 10) {
      for (let i = 0; i < next.length; i++) {
        const m = next[i];
        if (depth === 0 && m === forbidFirstMove) continue;
        if (++idaNodes > idaLimit) return false;
        const ntw0 = coMove[tw0B + m], ncp0 = cpMove[cp0B + m];
        if (nt === 10 && cornerPdb[cpClass[ncp0] * 2187 + coConj[ntw0 * 16 + cpSym[ncp0]]] > 10) continue;
        const m1 = axis1Move[m], m2 = axis2Move[m];
        idaPath[depth] = m;
        if (dfs(depth + 1, nt, ntw0, flipMove[fl0B + m], slice1Move[sl0B + m], ncp0,
          coMove[tw1B + m1], flipMove[fl1B + m1], slice1Move[sl1B + m1],
          coMove[tw2B + m2], flipMove[fl2B + m2], slice1Move[sl2B + m2], (m / 3) | 0)) return true;
        if (idaNodes > idaLimit) return false;
      }
      return false;
    }

    for (let i = 0; i < next.length; i++) {
      const m = next[i];
      if (depth === 0 && m === forbidFirstMove) continue;
      if (++idaNodes > idaLimit) return false;

      // 1. Axis 0 (L1 1D pre-filters + FST9)
      const ntw0 = coMove[tw0B + m];
      if (nt < 6 && twistDist[ntw0] > nt) continue;
      const nfl0 = flipMove[fl0B + m];
      if (nt < 7 && flipDist[nfl0] > nt) continue;
      const nsl0 = slice1Move[sl0B + m];
      if (nt < 5 && sliceDist[nsl0] > nt) continue;
      const fs0 = nfl0 * 495 + nsl0, tw0c = coConj[ntw0 * 16 + fsSym[fs0]];
      const b0 = fstPdb[fsClass[fs0] * ROW_BYTES + (tw0c >> 1)];
      if (((tw0c & 1) ? (b0 >>> 4) : (b0 & 15)) > nt) continue;

      // 2. Axis 1 (L1 1D pre-filters + FST9)
      const m1 = axis1Move[m];
      const ntw1 = coMove[tw1B + m1];
      if (nt < 6 && twistDist[ntw1] > nt) continue;
      const nfl1 = flipMove[fl1B + m1];
      if (nt < 7 && flipDist[nfl1] > nt) continue;
      const nsl1 = slice1Move[sl1B + m1];
      if (nt < 5 && sliceDist[nsl1] > nt) continue;
      const fs1 = nfl1 * 495 + nsl1, tw1c = coConj[ntw1 * 16 + fsSym[fs1]];
      const b1 = fstPdb[fsClass[fs1] * ROW_BYTES + (tw1c >> 1)];
      if (((tw1c & 1) ? (b1 >>> 4) : (b1 & 15)) > nt) continue;

      // 3. Axis 2 (L1 1D pre-filters + FST9)
      const m2 = axis2Move[m];
      const ntw2 = coMove[tw2B + m2];
      if (nt < 6 && twistDist[ntw2] > nt) continue;
      const nfl2 = flipMove[fl2B + m2];
      if (nt < 7 && flipDist[nfl2] > nt) continue;
      const nsl2 = slice1Move[sl2B + m2];
      if (nt < 5 && sliceDist[nsl2] > nt) continue;
      const fs2 = nfl2 * 495 + nsl2, tw2c = coConj[ntw2 * 16 + fsSym[fs2]];
      const b2 = fstPdb[fsClass[fs2] * ROW_BYTES + (tw2c >> 1)];
      if (((tw2c & 1) ? (b2 >>> 4) : (b2 & 15)) > nt) continue;

      // 4. Exact 8-Corner PDB
      const ncp0 = cpMove[cp0B + m];
      if (cornerPdb[cpClass[ncp0] * 2187 + coConj[ntw0 * 16 + cpSym[ncp0]]] > nt) continue;

      idaPath[depth] = m;
      if (dfs(depth + 1, nt, ntw0, nfl0, nsl0, ncp0, ntw1, nfl1, nsl1, ntw2, nfl2, nsl2, (m / 3) | 0)) return true;
      if (idaNodes > idaLimit) return false;
    }
    return false;
  }

  for (let bound = Math.max(6, h0, minDepth); bound <= maxDepth; bound++) {
    if (dfs(0, bound, tw0, fl0, sl0, cp0, tw1, fl1, sl1, tw2, fl2, sl2, 6)) {
      const sol = Array.from(idaPath.subarray(0, idaFoundLen));
      if (cube.clone().apply(sol).isSolved()) return { moves: sol, nodes: idaNodes, exhausted: false };
    }
    if (idaNodes > idaLimit) return { moves: null, nodes: idaNodes, exhausted: false };
  }
  return { moves: null, nodes: idaNodes, exhausted: true };
}

// Contiguous window shortener: re-solve solution windows with exact IDA* and splice shorter segments in
function shortenWindows(sol: number[], maxWin: number, perWinBudget: number, totalBudget: number): { moves: number[]; nodes: number } {
  let cur = simplifyMoves(sol);
  let spent = 0;
  let improved = true;
  while (improved && spent < totalBudget) {
    improved = false;
    const maxW = Math.min(maxWin, cur.length - 1);
    for (let w = 6; w <= maxW && spent < totalBudget; w++) {
      for (let i = 0; i + w <= cur.length && spent < totalBudget; i++) {
        const sub = new Cube();
        for (let k = i + w - 1; k >= i; k--) sub.turn(INV_MOVE[cur[k]]);
        const res = idaSearch(sub, w - 1, Math.min(perWinBudget, totalBudget - spent));
        spent += res.nodes;
        if (res.moves) {
          cur = simplifyMoves([...cur.slice(0, i), ...res.moves, ...cur.slice(i + w)]);
          improved = true;
          break;
        }
      }
      if (improved) break;
    }
  }
  return { moves: cur, nodes: spent };
}

// ============================================================
// 8. 3-Pass Fair Tiered Hybrid Driver (Deterministic, Zero Clock)
// ============================================================
interface EntryState {
  id: string;
  cube: Cube;
  invCube: Cube;
  views: TPView[];
  best: number[];
  provenNoDepth: number;
}

function solveSet(items: { id: string; cube: Cube }[]): Map<string, number[]> {
  const states: EntryState[] = [];

  // Pass 1: Fast 3-axis-pruned 6-view Two-Phase on every cube (3M nodes/cube -> ~3s total)
  for (const item of items) {
    const invCube = invertCube(item.cube);
    const views = buildViews(item.cube, invCube);
    if (item.cube.isSolved()) {
      states.push({ id: item.id, cube: item.cube, invCube, views, best: [], provenNoDepth: 0 });
      continue;
    }
    const tp = solveTwoPhase6(views, 3_000_000);
    states.push({
      id: item.id,
      cube: item.cube,
      invCube,
      views,
      best: tp.moves ?? [],
      provenNoDepth: 0,
    });
  }

  // Pass 2: Fast exact IDA* window shortening + exhaustive depth <= 15 whole-cube check on every cube
  for (const st of states) {
    if (st.best.length <= 5) continue;
    const ws = shortenWindows(st.best, 13, 100_000, 300_000);
    if (ws.moves.length < st.best.length) st.best = ws.moves;

    const target = Math.min(15, st.best.length - 1);
    if (target > st.provenNoDepth) {
      const res = idaSearch(st.cube, target, 2_200_000, st.provenNoDepth + 1);
      if (res.moves && res.moves.length < st.best.length) {
        st.best = simplifyMoves(res.moves);
        if (st.best.length > 1) {
          const res2 = idaSearch(st.cube, st.best.length - 1, 800_000, st.provenNoDepth + 1);
          if (res2.moves && res2.moves.length < st.best.length) st.best = simplifyMoves(res2.moves);
          else if (res2.exhausted) st.provenNoDepth = st.best.length - 1;
        }
      } else if (res.exhausted) {
        st.provenNoDepth = target;
      }
    }
  }

  // Pass 3: Strictly bounded fair tiered rescue pool (145M nodes max across all 10 cubes)
  // Thanks to per-view (d1, rootIdx) resumption, every Pass 3 call continues seamlessly with ZERO repeated work!
  let poolNodes = 145_000_000;

  const byWorst = (): EntryState[] =>
    states.slice().sort((a, b) => (b.best.length - a.best.length) || (a.id < b.id ? -1 : 1));

  const runTpStep = (st: EntryState, maxBgt: number): void => {
    const bgt = Math.min(maxBgt, poolNodes);
    if (bgt < 500_000) return;
    const tp = solveTwoPhase6(st.views, bgt, st.best);
    poolNodes -= tp.nodes;
    if (tp.moves && tp.moves.length < st.best.length) {
      st.best = tp.moves;
      const ws = shortenWindows(st.best, 13, 100_000, Math.min(300_000, Math.max(0, poolNodes)));
      poolNodes -= ws.nodes;
      if (ws.moves.length < st.best.length) st.best = ws.moves;
    }
  };

  // Tier A1: Rescue all >= 19 cubes first (8M TP6 each)
  for (const st of byWorst()) {
    if (poolNodes <= 0) break;
    if (st.best.length < 19 || st.provenNoDepth >= st.best.length - 1) continue;
    runTpStep(st, 8_000_000);
  }

  // Tier A2: Rescue all >= 18 cubes (8M TP6 each; any cube still at 19 gets another 8M!)
  for (const st of byWorst()) {
    if (poolNodes <= 0) break;
    if (st.best.length < 18 || st.provenNoDepth >= st.best.length - 1) continue;
    runTpStep(st, 8_000_000);
  }

  // Tier B: For any cube STILL at >= 19, run 14M TP6 + LNS window shortening + 10M Exact IDA* depth 16
  for (const st of byWorst()) {
    if (poolNodes <= 0) break;
    if (st.best.length < 19 || st.provenNoDepth >= st.best.length - 1) continue;
    runTpStep(st, 14_000_000);
    if (st.best.length >= 19 && poolNodes > 1_000_000) {
      const target = Math.min(16, st.best.length - 1);
      if (target > st.provenNoDepth) {
        const res = idaSearch(st.cube, target, Math.min(10_000_000, poolNodes), st.provenNoDepth + 1);
        poolNodes -= res.nodes;
        if (res.moves && res.moves.length < st.best.length) st.best = simplifyMoves(res.moves);
        else if (res.exhausted) st.provenNoDepth = target;
      }
    }
    if (st.best.length >= 18 && poolNodes > 500_000) {
      const lnsCap = Math.min(1_500_000, poolNodes);
      let lnsSpent = 0;
      for (const w of [9, 10, 11]) {
        if (w >= st.best.length || lnsSpent >= lnsCap) break;
        for (let i = 0; i + w <= st.best.length && lnsSpent < lnsCap; i += 2) {
          const sub = new Cube();
          for (let k = i + w - 1; k >= i; k--) sub.turn(INV_MOVE[st.best[k]]);
          const alt = idaSearch(sub, w, Math.min(150_000, lnsCap - lnsSpent), 6, st.best[i]);
          lnsSpent += alt.nodes;
          if (alt.moves) {
            const cand = simplifyMoves([...st.best.slice(0, i), ...alt.moves, ...st.best.slice(i + w)]);
            if (cand.length < st.best.length) {
              st.best = cand;
            } else if (cand.length === st.best.length && lnsSpent < lnsCap) {
              const ws = shortenWindows(cand, 13, 120_000, Math.min(300_000, lnsCap - lnsSpent));
              lnsSpent += ws.nodes;
              if (ws.moves.length < st.best.length) st.best = ws.moves;
            }
          }
        }
      }
      poolNodes -= lnsSpent;
    }
  }

  // Tier C: Spend remaining pool fairly across >= 18 cubes first, then >= 17 cubes!
  for (let round = 0; round < 4 && poolNodes > 1_000_000; round++) {
    let anyWork = false;
    const minLen = round === 0 ? 18 : 17;
    for (const st of byWorst()) {
      if (poolNodes <= 1_000_000) break;
      if (st.best.length < minLen || st.provenNoDepth >= st.best.length - 1) continue;
      anyWork = true;
      if (round <= 1) {
        runTpStep(st, round === 0 ? 12_000_000 : 10_000_000);
      } else if (round === 2) {
        const target = Math.min(16, st.best.length - 1);
        if (target > st.provenNoDepth) {
          const res = idaSearch(st.cube, target, Math.min(10_000_000, poolNodes), st.provenNoDepth + 1);
          poolNodes -= res.nodes;
          if (res.moves && res.moves.length < st.best.length) st.best = simplifyMoves(res.moves);
          else if (res.exhausted) st.provenNoDepth = target;
        }
      } else {
        const target = Math.min(16, st.best.length - 1);
        if (target > st.provenNoDepth) {
          const res = idaSearch(st.invCube, target, Math.min(10_000_000, poolNodes), st.provenNoDepth + 1);
          poolNodes -= res.nodes;
          if (res.moves && res.moves.length < st.best.length) {
            st.best = simplifyMoves(res.moves.slice().reverse().map((m) => INV_MOVE[m]));
          } else if (res.exhausted) {
            st.provenNoDepth = target;
          }
        }
      }
    }
    if (!anyWork && minLen === 17) break;
  }

  const out = new Map<string, number[]>();
  for (const st of states) {
    if (!st.cube.clone().apply(st.best).isSolved()) {
      const fb = solveTwoPhase6(st.views, 2_000_000);
      st.best = fb.moves ?? [];
    }
    out.set(st.id, st.best);
  }
  return out;
}

// ============================================================
// 9. Entrypoint (matching starter/main.ts contract)
// ============================================================
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const items = ids.map((id) => ({
  id,
  cube: Cube.fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim()),
}));

const solutions = solveSet(items);
for (const id of ids) {
  const moves = solutions.get(id) ?? [];
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
}
