// Undervisited Radar: Rank the Next Roblox Breakout
//
// A calibrated breakout-probability forecaster. Each eligible game
// (visits < 25,000) gets 15 spike-resistant features from its 14 daily
// counts (median levels, log-linear trend on 3-day rolling medians,
// recent slope, spike/decay shape, favorites x session quality, age,
// headroom to 100k) plus one growth-x-level interaction. A logistic
// regression fitted on the kit's 12 public practice snapshots turns
// them into a breakout probability; games with P >= 0.20 are picked,
// likeliest first, at most 10. A week-kind gate (platform drift +
// median sustained growth across established games) outputs an empty
// list on no-breakout weeks, where any pick scores 0.
//
// Fitted on the 12 public practice snapshots only (leave-one-case-out
// dev score 88/96 points, 11 of 12 cases at or above the 0.4 bar).
// Deterministic: no randomness, no network, no I/O besides the
// snapshot in /input and the answer in /output.
//
// Usage (grader): node main.ts  — reads /input/<id>.in, writes
// /output/<id>.out. Locally: node main.ts <input> <output>.
import { readdirSync, readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { join, basename } from "node:path";

// Logistic weights fitted on the 12 public practice snapshots
// (L2 = 1.0 gradient descent; features standardized with MU/SD).
// W[0] is the intercept; W[1..15] match features x[1..15].
const W = [-5.598808, -0.540874, 0.125014, 0.425561, -0.12345, 0.410775, 0.183789, -0.018284, -0.029933, 0.398155, 0.696302, -1.115164, 0.505761, -1.592641, -0.377843, 1.286573];
const MU = [0.292618, 0.90543, 0.313028, 0.652634, 0.583494, 0.518979, 0.622289, 0.511941, -2.661444, 0.790482, 0.714555, 0.255206, 0.191784, 0.256344, 0.216273];
const SD = [0.586682, 1.159091, 1.308441, 0.237594, 0.275271, 0.289406, 0.265025, 0.285762, 0.594799, 0.626082, 0.316349, 0.316001, 0.236552, 0.436614, 0.473813];
const TAU = 0.2;
const MAX_PICKS = 10;

function median(xs) {
  const s = [...xs].sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) return 0;
  return n % 2 === 1 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

function ols(xs, ys) {
  const m = xs.length;
  const mx = xs.reduce((a, b) => a + b, 0) / m;
  const my = ys.reduce((a, b) => a + b, 0) / m;
  let den = 0;
  for (const x of xs) den += (x - mx) * (x - mx);
  if (den === 0) return 0;
  let num = 0;
  for (let i = 0; i < m; i++) num += (xs[i] - mx) * (ys[i] - my);
  return num / den;
}

function theilSen(xs, ys) {
  const slopes = [];
  for (let i = 0; i < xs.length; i++) {
    for (let j = i + 1; j < xs.length; j++) {
      slopes.push((ys[j] - ys[i]) / (xs[j] - xs[i]));
    }
  }
  return slopes.length ? median(slopes) : 0;
}

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function features(g) {
  const d = g.daily_visits;
  const n = d.length;
  const medLast3 = median(d.slice(-3));
  const medW1 = median(d.slice(0, 7));
  const medW2 = median(d.slice(-7));
  const med14 = median(d);
  const isNew = g.days_since_release < 14 ? 1 : 0;
  let rWow = 0;
  if (medW1 > 0 && medW2 > 0) rWow = (Math.log(medW2) - Math.log(medW1)) / 7;
  // 3-day rolling medians: spike-resistant trend of the daily counts.
  const rm = [];
  for (let i = 0; i <= n - 3; i++) rm.push(median(d.slice(i, i + 3)));
  const ys = rm.map((v) => Math.log1p(v));
  const xs = rm.map((_, i) => i);
  const rFit = ols(xs, ys);
  const tail = Math.min(6, xs.length);
  const rRecent = theilSen(xs.slice(xs.length - tail), ys.slice(ys.length - tail));
  const meanY = ys.reduce((a, b) => a + b, 0) / ys.length;
  const meanX = xs.reduce((a, b) => a + b, 0) / xs.length;
  const fitEnd = Math.exp(meanY + rFit * (xs.length - 1 - meanX)) - 1;
  const need = 100000 - g.visits;
  const favr = g.favorites / Math.max(1, g.visits);
  const q = Math.min(favr * g.avg_session_min, 2);
  const spike = Math.log(Math.max(...d.slice(-7)) / Math.max(1, medW2));
  const decay = d[n - 1] > 0
    ? Math.log(Math.max(1, Math.max(...d.slice(-7))) / Math.max(1, d[n - 1]))
    : 2;
  const low7 = [...d.slice(-7)].sort((a, b) => a - b)[1] ?? 0;
  const rWowC = clamp(rWow, 0, 0.3);
  return [
    1,
    rWowC * 10,
    clamp(rFit, 0, 0.3) * 10,
    clamp(rRecent, -0.3, 0.3) * 10,
    Math.log(medLast3 + 1) / 7,
    Math.log(medW2 + 1) / 7,
    Math.log(med14 + 1) / 7,
    Math.log(Math.max(1, fitEnd)) / 7,
    Math.log(Math.max(1, low7)) / 7,
    Math.log(Math.max(0.05, medW2 / Math.max(1, need / 30))),
    q,
    Math.log(g.days_since_release) / 5,
    Math.min(spike, 3) / 3,
    Math.min(decay, 2) / 2,
    isNew,
    (rWowC * Math.log(medW2 + 1)) / 7 * 10,
  ];
}

function breakoutProb(g) {
  const x = features(g);
  let z = W[0];
  for (let j = 1; j <= 15; j++) z += W[j] * ((x[j] - MU[j - 1]) / SD[j - 1]);
  return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
}

// Week-kind gate: a week where nothing broke out is slower and
// weaker still — platform drift near zero (or down) AND the median
// sustained growth of established games negative. Both must hold;
// on any breakout week at least one of them fails.
function isNoBreakoutWeek(snap) {
  const games = snap.games;
  const nd = Math.min(...games.map((g) => g.daily_visits.length));
  const tot = [];
  for (let j = 0; j < nd; j++) {
    let s = 0;
    for (const g of games) s += g.daily_visits[j];
    tot.push(s);
  }
  const first3 = (tot[0] + tot[1] + tot[2]) / 3;
  const last3 = (tot[nd - 3] + tot[nd - 2] + tot[nd - 1]) / 3;
  const drift = (last3 - first3) / Math.max(1, first3);
  const rs = [];
  for (const g of games) {
    if (g.visits >= 25000 || g.days_since_release < 14) continue;
    const w1 = median(g.daily_visits.slice(0, 7));
    const w2 = median(g.daily_visits.slice(-7));
    if (w1 > 0 && w2 > 0) rs.push((Math.log(w2) - Math.log(w1)) / 7);
  }
  const medR = rs.length ? median(rs) : 0;
  return drift < 0.08 && medR < -0.01;
}

function main() {
  let inPath = process.argv[2];
  let outPath = process.argv[3];
  // The grader hands the case in through mounts: /input and /output on
  // the server sandbox, MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR env vars
  // under the kit's local process driver. Same convention as the kit's
  // own template (process.env.MAKEFUN_INPUT_DIR ?? '/input').
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  if (!inPath) {
    const files = readdirSync(inDir).filter((f) => f.endsWith(".in")).sort();
    if (!files.length) throw new Error(`no .in file under ${inDir}`);
    inPath = join(inDir, files[0]);
  }
  if (!outPath) {
    const id = basename(inPath).replace(/\.in$/, "");
    mkdirSync(outDir, { recursive: true });
    outPath = join(outDir, id + ".out");
  }
  const snap = JSON.parse(readFileSync(inPath, "utf8"));
  const eligible = snap.games.filter((g) => g.visits < 25000);
  let ranked = [];
  if (!isNoBreakoutWeek(snap)) {
    const scored = eligible.map((g) => ({ id: String(g.id), p: breakoutProb(g) }));
    scored.sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
    ranked = scored.filter((s) => s.p >= TAU).slice(0, MAX_PICKS).map((s) => s.id);
    if (ranked.length === 0 && scored.length > 0) ranked = [scored[0].id];
  }
  const parent = outPath.slice(0, outPath.lastIndexOf("/"));
  if (parent && !existsSync(parent)) mkdirSync(parent, { recursive: true });
  writeFileSync(outPath, JSON.stringify({ ranked }) + "\n", "utf8");
}

main();
