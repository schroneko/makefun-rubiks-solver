// Deterministic Rubik's Cube solver. A six-view two-phase search supplies
// an initial solution. A two-ended search then matches short words in
// subgroup cosets and solves the intervening permutation in phase two.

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
const popcount = new Uint8Array(256);
for (let mask = 1; mask < 256; mask++) popcount[mask] = popcount[mask >> 1] + (mask & 1);
function encodePerm8(p: ArrayLike<number>): number {
  let available = 255, rank = 0;
  for (let i = 0; i < 7; i++) {
    const bit = 1 << p[i];
    rank = rank * (8 - i) + popcount[available & (bit - 1)];
    available ^= bit;
  }
  return rank;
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
// 4. Symmetry tables and pruning databases for both phases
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

// Flip-slice-twist distances through depth eight. Unvisited entries have lower bound nine.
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
const fstPdb = new Uint8Array(N_FS_CLASS * ROW_BYTES).fill(0x99);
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
  fstPdb[0] = 0x90;
  const twList = new Int16Array(2187);
  const hasDepth = new Uint8Array(N_FS_CLASS);
  const nextHasDepth = new Uint8Array(N_FS_CLASS);
  hasDepth[0] = 1;
  for (let d = 0; d <= 7; d++) {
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
            if (ntw & 1) { if ((byte >>> 4) === 9) { fstPdb[bi] = (byte & 0x0F) | (nd << 4); touched = true; } }
            else { if ((byte & 15) === 9) { fstPdb[bi] = (byte & 0xF0) | nd; touched = true; } }
          }
        } else {
          for (let k = 0; k < cnt; k++) {
            const ntw = coMoveSym[cmsBase + twList[k]], bi = nRowOff + (ntw >> 1), byte = fstPdb[bi];
            if (((ntw & 1) ? (byte >>> 4) : (byte & 15)) === 9) {
              fstPdb[bi] = (ntw & 1) ? ((byte & 0x0F) | (nd << 4)) : ((byte & 0xF0) | nd);
              touched = true;
              for (let s = 1; s < 16; s++) if ((stab >> s) & 1) {
                const stw = coConj[ntw * 16 + s], sbi = nRowOff + (stw >> 1), sb = fstPdb[sbi];
                if (stw & 1) { if ((sb >>> 4) === 9) fstPdb[sbi] = (sb & 0x0F) | (nd << 4); }
                else { if ((sb & 15) === 9) fstPdb[sbi] = (sb & 0xF0) | nd; }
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
// 6. Six-view two-phase search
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
  firstSolution = false
): number[] | null {
  let bestMoves: number[] | null = null;
  let bestLen = firstSolution ? 31 : 23;
  for (const v of views) { v.d1 = 0; v.rootIdx = 0; }
  let nodes = 0, curLimit = 0, p2FoundLen = -1;
  const path = new Int8Array(40);
  const epBuf = new Int8Array(12), epTmp = new Int8Array(12), slBuf = new Int8Array(4);

  function phase2(depth: number, togo: number, cp: number, ud: number, sl2: number, last: number): boolean {
    if (togo <= 6) {
      p2FoundLen = finishPhase2(cp, ud, sl2, togo, path, depth);
      return p2FoundLen >= 0;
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
    if (firstSolution && bestMoves !== null) curLimit = -1;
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
    const d2Limit = firstSolution ? 18 : bestMoves === null ? 11 : (d1 <= 8 ? 11 : d1 === 9 ? 10 : d1 === 10 ? 9 : 8);
    const maxD2 = Math.min(bestLen - 1 - d1, d2Limit);
    if (d2min > maxD2) return;
    const last = firstSolution || d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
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
      if (nt < 9) {
        const fs0 = nfl0 * 495 + nsl0;
        const tw0c = coConj[ntw0 * 16 + fsSym[fs0]];
        const b0 = fstPdb[fsClass[fs0] * ROW_BYTES + (tw0c >> 1)];
        if (((tw0c & 1) ? (b0 >>> 4) : (b0 & 15)) > nt) continue;
      }

      // Bound the full solution length in the other two axes.
      const m1 = axis1Move[m], m2 = axis2Move[m];
      const ntw1 = coMove[tw1B + m1], nfl1 = flipMove[fl1B + m1], nsl1 = slice1Move[sl1B + m1];
      if (rem < 9) {
        if (rem < 6 && twistDist[ntw1] > rem) continue;
        if (rem < 7 && flipDist[nfl1] > rem) continue;
        if (rem < 5 && sliceDist[nsl1] > rem) continue;
        const fs1 = nfl1 * 495 + nsl1;
        const tw1c = coConj[ntw1 * 16 + fsSym[fs1]];
        const b1 = fstPdb[fsClass[fs1] * ROW_BYTES + (tw1c >> 1)];
        if (((tw1c & 1) ? (b1 >>> 4) : (b1 & 15)) > rem) continue;
      }
      const ntw2 = coMove[tw2B + m2], nfl2 = flipMove[fl2B + m2], nsl2 = slice1Move[sl2B + m2];
      if (rem < 9) {
        if (rem < 6 && twistDist[ntw2] > rem) continue;
        if (rem < 7 && flipDist[nfl2] > rem) continue;
        if (rem < 5 && sliceDist[nsl2] > rem) continue;
        const fs2 = nfl2 * 495 + nsl2;
        const tw2c = coConj[ntw2 * 16 + fsSym[fs2]];
        const b2 = fstPdb[fsClass[fs2] * ROW_BYTES + (tw2c >> 1)];
        if (((tw2c & 1) ? (b2 >>> 4) : (b2 & 15)) > rem) continue;
      }

      const ncp0 = cpMove[cp0B + m];

      path[depth] = m;
      phase1(v, depth + 1, nt, ntw0, nfl0, nsl0, ncp0, ntw1, nfl1, nsl1, ntw2, nfl2, nsl2, (m / 3) | 0);
      if (nodes > curLimit || depth + togo >= bestLen) return;
    }
  }

  const perView = Math.floor(nodeBudget / 6);
  const viewNodes = new Int32Array(6);

  // Interleave the six views by their current phase-one depth.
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
      if (d1 < 9) {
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
      curLimit = firstSolution ? Infinity : bestMoves === null ? before + 500_000 : before + Math.max(0, perView - viewNodes[vi]);

      if (d1 === 0) {
        if (v.tw0 === 0 && v.fl0 === 0 && v.sl0 === 0) startPhase2(v, 0, v.cp0);
        v.d1 = 1;
        v.rootIdx = 0;
      } else {
        // Continue at the next root move for this view.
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
            else if (nt < 9) {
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
      if (firstSolution && bestMoves !== null) return bestMoves;
      if (bestMoves === null && nodes > curLimit) return null;
    }
    if (!progressed) break;
  }
  return bestMoves;
}

// The first-phase coordinates identify a left coset of H, the phase-two
// subgroup.  For words A and B, H A S = H B implies A S B^-1 belongs
// to H.  A solution of the input S is then B^-1, a path in H, and A.
function subgroupDistance(tw: number, fl: number, sl: number): number {
  const fs = fl * 495 + sl;
  const t = coConj[tw * 16 + fsSym[fs]];
  const value = fstPdb[fsClass[fs] * ROW_BYTES + (t >> 1)];
  return (value >> ((t & 1) * 4)) & 15;
}

// Right multiplication by S acts independently on twist, flip and slice.
// Tabulating those three small permutations makes each endpoint lookup O(1).
function bridgeTranslations(c: Cube) {
  const twist = new Uint16Array(2187), flip = new Uint16Array(2048), slice = new Uint16Array(495);
  const from = new Int8Array(12), to = new Int8Array(12);
  for (let i = 0; i < twist.length; i++) {
    decodeCO(i, from);
    for (let j = 0; j < 8; j++) to[j] = (from[c.cp[j]] + c.co[j]) % 3;
    twist[i] = encodeCO(to);
  }
  for (let i = 0; i < flip.length; i++) {
    decodeEO(i, from);
    for (let j = 0; j < 12; j++) to[j] = from[c.ep[j]] ^ c.eo[j];
    flip[i] = encodeEO(to);
  }
  for (let i = 0; i < slice.length; i++) {
    decodeSlice1(i, from);
    for (let j = 0; j < 12; j++) to[j] = from[c.ep[j]];
    slice[i] = encodeSlice1(to);
  }
  return { twist, flip, slice };
}

// Both ends share this index. Each bucket is one H coset and holds every
// canonical word up to the cutoff whose first move is outside H. Initial
// moves in H can be absorbed directly into the middle of the solution.
function buildBridgeIndex() {
  const radius = 5;
  const wordCount = 277_390; // 277,389 canonical words, including the empty word, plus a null link.
  const hashSize = 1 << 18;
  const keys = new Uint32Array(hashSize), slots = new Uint32Array(hashSize);
  const heads = new Uint32Array(hashSize), links = new Uint32Array(wordCount);
  const words = new Uint32Array(wordCount), lengths = new Uint8Array(wordCount);
  const cornerRows = new Uint32Array(wordCount), inverseCornerRows = new Uint32Array(wordCount);
  const edgePerm = new Uint8Array(wordCount * 12), inverseEdges = new Uint8Array(wordCount * 12);
  const end = [1];
  let buckets = 1, count = 0;
  slots[0] = 1;

  function slot(key: number): number {
    const mix = Math.imul(key ^ (key >>> 16), 0x85ebca6b);
    let pos = (mix ^ (mix >>> 13)) & (hashSize - 1);
    while (slots[pos] && keys[slots[pos] - 1] !== key) pos = (pos + 1) & (hashSize - 1);
    return pos;
  }

  const permutations = new Uint8Array(40320 * 8), invPerm = new Uint32Array(40320);
  const perm = new Int8Array(8), inv = new Int8Array(8);
  for (let cp = 0; cp < 40320; cp++) {
    decodePerm8(cp, perm);
    permutations.set(perm, cp * 8);
    for (let j = 0; j < 8; j++) inv[perm[j]] = j;
    invPerm[cp] = encodePerm8(inv) * 8;
  }
  const ep = Array.from({ length: radius + 1 }, () => new Uint8Array(12));
  for (let j = 0; j < 12; j++) ep[0][j] = j;
  function visit(tw: number, fl: number, sl: number, cp: number, last: number, word: number, d: number, goal: number): void {
    if (d < goal) {
      for (const m of NEXT1[last]) {
        if (d === 0 && IN_MOVES2[m]) continue;
        for (let j = 0; j < 12; j++) ep[d + 1][j] = ep[d][MOVE_CUBES[m].ep[j]];
        visit(coMove[tw * 18 + m], flipMove[fl * 18 + m], slice1Move[sl * 18 + m], cpMove[cp * 18 + m],
              (m / 3) | 0, word * 32 + m, d + 1, goal);
      }
      return;
    }
    const key = (tw * 2048 + fl) * 495 + sl, pos = slot(key);
    if (!slots[pos]) {
      keys[buckets] = key;
      slots[pos] = ++buckets;
    }
    const id = ++count, bucket = slots[pos] - 1;
    if (id >= wordCount) throw new Error('Bridge index capacity exceeded');
    words[id] = word; lengths[id] = d;
    links[id] = heads[bucket]; heads[bucket] = id;
    cornerRows[id] = cp * 8; inverseCornerRows[id] = invPerm[cp];
    edgePerm.set(ep[d], id * 12);
    for (let j = 0; j < 12; j++) inverseEdges[id * 12 + ep[d][j]] = j;
  }
  for (let depth = 0; depth <= radius; depth++) {
    visit(0, 0, 0, 0, 6, 0, 0, depth);
    if (depth) end.push(buckets);
  }
  function head(tw: number, fl: number, sl: number): number {
    const pos = slot((tw * 2048 + fl) * 495 + sl);
    return slots[pos] ? heads[slots[pos] - 1] : 0;
  }
  return { keys, heads, links, words, lengths, cornerRows, inverseCornerRows, edgePerm,
           inverseEdges, permutations, end, head, radius };
}

function bridgeSearch(cube: Cube, initial: number[], index: ReturnType<typeof buildBridgeIndex>, span: number): number[] {
  let best = initial;
  const middle = new Int8Array(20), prefix = new Int8Array(16);
  const corners = new Int8Array(8), edges = new Int8Array(12), slice = new Int8Array(4);
  const leftCorners = new Int8Array(8), leftEdges = new Int8Array(12);
  const cornerRow = new Int32Array(16);
  const edgeRow = Array.from({ length: 16 }, () => new Int8Array(12));
  const inverse = invertCube(cube);
  let middleLength = 0;
  function connect(cp: number, ud: number, sl: number, remaining: number, depth: number, last: number): boolean {
    if (remaining <= 6) {
      middleLength = finishPhase2(cp, ud, sl, remaining, middle, depth);
      return middleLength >= 0;
    }
    if (cpSlice2Pdb[cpClass[cp] * 24 + slice2Conj[sl * 16 + cpSym[cp]]] > remaining ||
        udSlice2Pdb[udClass[ud] * 24 + slice2Conj[sl * 16 + udSym[ud]]] > remaining) return false;
    for (const i of NEXT2[last]) {
      middle[depth] = MOVES2[i];
      if (connect(cpMove2[cp * 10 + i], udMove2[ud * 10 + i], slice2Move[sl * 10 + i],
                  remaining - 1, depth + 1, MOVES2_FACE[i])) return true;
    }
    return false;
  }

  for (const sym of AXIS_SYMS) for (const backwards of [false, true]) {
    const map = symMove[symInv[sym]];
    const c = conjugateCube(backwards ? inverse : cube, sym);
    const tr = bridgeTranslations(c);
    edgeRow[0].set(c.ep);
    cornerRow[0] = encodePerm8(c.cp);
    let work = 0, firstA = 0, depthA = 0, maxB = 0;
    const limit = 5_000_000;

    // For a prefix P and an indexed right endpoint R we have
    // A S P R^-1 in H. Only its corner and edge permutations are needed.
    function joinEnds(depth: number, firstR: number): void {
      const baseCP = cornerRow[depth] * 8, baseEP = edgeRow[depth];
      for (let a = firstA; a; a = index.links[a]) {
        const aLength = index.lengths[a];
        if (aLength > depthA + 1) continue;
        for (let j = 0; j < 8; j++) leftCorners[j] = index.permutations[index.cornerRows[a] + index.permutations[baseCP + j]];
        for (let j = 0; j < 12; j++) leftEdges[j] = index.edgePerm[a * 12 + baseEP[j]];
        for (let r = firstR; r; r = index.links[r]) {
          if (++work >= limit) return;
          const rLength = index.lengths[r], lengthB = depth + rLength;
          if (lengthB + aLength > span || lengthB < aLength || (backwards && lengthB === aLength)) continue;
          if (depth && rLength) {
            const prev = (prefix[depth - 1] / 3) | 0;
            const next = ((index.words[r] & 31) / 3) | 0;
            if (prev === next) continue;
          }
          const room = Math.min(11, best.length - 1 - aLength - lengthB);
          if (room < 0) continue;
          const rcp = index.inverseCornerRows[r], rep = r * 12;
          for (let j = 0; j < 8; j++) corners[j] = leftCorners[index.permutations[rcp + j]];
          const cp = encodePerm8(corners);
          for (let j = 0; j < 4; j++) slice[j] = leftEdges[index.inverseEdges[rep + 8 + j]] - 8;
          const sl = encodePerm4(slice);
          if (cpSlice2Pdb[cpClass[cp] * 24 + slice2Conj[sl * 16 + cpSym[cp]]] > room) continue;
          for (let j = 0; j < 8; j++) edges[j] = leftEdges[index.inverseEdges[rep + j]];
          if (!connect(cp, encodePerm8(edges), sl, room, 0, 6)) continue;
          const answer: number[] = [];
          for (let i = 0; i < depth; i++) answer.push(map[prefix[i]]);
          let word = index.words[r];
          for (let i = 0; i < rLength; i++, word >>>= 5) answer.push(map[INV_MOVE[word & 31]]);
          for (let i = 0; i < middleLength; i++) answer.push(map[middle[i]]);
          word = index.words[a];
          for (let i = aLength - 1; i >= 0; i--) answer.push(map[(word >>> (i * 5)) & 31]);
          const candidate = simplifyMoves(backwards ? answer.reverse().map(m => INV_MOVE[m]) : answer);
          if (candidate.length < best.length) best = candidate;
        }
      }
    }

    function visit(tw: number, fl: number, sl: number, depth: number, last: number): void {
      if (++work >= limit) return;
      const remaining = maxB - depth;
      if (remaining <= index.radius) {
        const r = index.head(tw, fl, sl);
        if (r) joinEnds(depth, r);
        return;
      }
      if (tw === 0 && fl === 0 && sl === 0 && depth && !IN_MOVES2[prefix[depth - 1]]) joinEnds(depth, 1);
      const next = NEXT1[last], cpBase = cornerRow[depth] * 18;
      const nt = remaining - 1;
      for (let k = 0; k < next.length; k++) {
        const m = next[k];
        const t = coMove[tw * 18 + m], f = flipMove[fl * 18 + m], s = slice1Move[sl * 18 + m];
        if (nt < 9 && subgroupDistance(t, f, s) > nt) continue;
        prefix[depth] = m;
        cornerRow[depth + 1] = cpMove[cpBase + m];
        for (let j = 0; j < 12; j++) edgeRow[depth + 1][j] = edgeRow[depth][MOVE_CUBES[m].ep[j]];
        visit(t, f, s, depth + 1, (m / 3) | 0);
        if (work >= limit) return;
      }
    }

    for (depthA = 0; depthA <= index.radius && work < limit; depthA++) {
      maxB = Math.min(13, span - depthA);
      for (let i = depthA ? index.end[depthA - 1] : 0; i < index.end[depthA]; i++) {
        const key = index.keys[i], sl = key % 495, rest = (key - sl) / 495;
        const t = tr.twist[rest >>> 11], f = tr.flip[rest & 2047], s = tr.slice[sl];
        if (maxB < 9 && subgroupDistance(t, f, s) > maxB) continue;
        firstA = index.heads[i];
        visit(t, f, s, 0, 6);
        if (work >= limit) break;
      }
    }
  }
  return best;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const items = ids.map((id) => ({
  id,
  cube: Cube.fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim()),
}));

const bridgeIndex = buildBridgeIndex();
for (const { id, cube } of items) {
  const views = buildViews(cube, invertCube(cube));
  const seed = cube.isSolved() ? [] : (solveTwoPhase6(views, 1_000_000) ?? solveTwoPhase6(views, 0, true));
  if (seed === null) throw new Error("No two-phase solution for " + id);
  let best = seed;
  if (best.length > 14) best = bridgeSearch(cube, best, bridgeIndex, 11);
  if (best.length >= 18) best = bridgeSearch(cube, best, bridgeIndex, 12);
  const moves = cube.clone().apply(best).isSolved() ? best : seed;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
}

// The phase-two table contains shortest completions. Both searches can
// copy the last six moves directly, regardless of how they reached H.
function finishPhase2(cp: number, ud: number, sl: number, remaining: number, path: Int8Array, depth: number): number {
  const key = (((cp << 16) | ud) + 1) >>> 0;
  let slot = p2Hash(key, sl);
  while (p2Key[slot] !== 0) {
    const value = p2Val[slot];
    if (p2Key[slot] === key && (value >>> 27) === sl) {
      const length = value & 7;
      if (length > remaining) return -1;
      let word = value >>> 3;
      for (let i = 0; i < length; i++) {
        path[depth + i] = MOVES2[word & 15];
        word >>>= 4;
      }
      return depth + length;
    }
    slot = (slot + 1) & P2_MASK;
  }
  return -1;
}
