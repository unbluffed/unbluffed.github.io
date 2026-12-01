// Two "AI learns from AI" loops, deterministic (seeded), for the browser page and for node.
// Loop 1, no referee: a word-pair (bigram) text model is retrained on its own output, generation after generation.
// Loop 2, with a referee: a tic-tac-toe player learns only by playing itself; the game's rules say who won.

function rng(seed) { // mulberry32
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------- Loop 1: text model on its own text ----------
function tokenize(s) {
  return s.toLowerCase().replace(/[^a-z0-9.,' -]/g, ' ').replace(/([.,])/g, ' $1 ').split(/\s+/).filter(Boolean);
}

function fitBigram(tokens) {
  const next = new Map();
  for (let i = 0; i + 1 < tokens.length; i++) {
    const a = tokens[i], b = tokens[i + 1];
    if (!next.has(a)) next.set(a, []);
    next.get(a).push(b);
  }
  return next;
}

function sampleText(model, n, r, startTokens) {
  const out = [];
  let w = startTokens[Math.floor(r() * startTokens.length)];
  for (let i = 0; i < n; i++) {
    out.push(w);
    const opts = model.get(w);
    if (!opts || !opts.length) w = startTokens[Math.floor(r() * startTokens.length)];
    else w = opts[Math.floor(r() * opts.length)];
  }
  return out;
}

function words(tokens) { return tokens.filter(t => t !== '.' && t !== ','); }

function detok(tokens) { return tokens.join(' ').replace(/ ([.,])/g, '$1'); }

function firstSentence(tokens, from) { // a readable sample: from a start token to the next full stop
  let i = tokens.indexOf(from);
  if (i < 0) i = 0;
  const j = tokens.indexOf('.', i);
  return detok(tokens.slice(i, j < 0 ? i + 25 : Math.min(j + 1, i + 40)));
}

function textLoop(corpus, { generations = 20, seed = 8, keepReal = false } = {}) {
  const r = rng(seed);
  const real = tokenize(corpus);
  const realVocab = new Set(words(real));
  let data = real, written = real; // written: the text this round's model itself produced (round 0: the real text)
  const rows = [];
  for (let g = 0; g <= generations; g++) {
    // Always count only what the model wrote, so "keep the real text" cannot pass by counting the real text itself.
    const vocab = new Set(words(written));
    let survived = 0;
    for (const w of vocab) if (realVocab.has(w)) survived++;
    rows.push({ gen: g, distinctWords: vocab.size, ofOriginal: +(survived / realVocab.size * 100).toFixed(1),
                sample: firstSentence(written, 'the') });
    const model = fitBigram(data);
    const starts = data.filter((t, i) => i === 0 || data[i - 1] === '.');
    written = sampleText(model, real.length, r, starts.length ? starts : data);
    data = keepReal ? real.concat(written) : written; // keepReal: the real text stays in every round's training data
  }
  return { realWords: realVocab.size, rows };
}

// ---------- Loop 2: tic-tac-toe self-play with the rules as referee ----------
const LINES = [[0,1,2],[3,4,5],[6,7,8],[0,3,6],[1,4,7],[2,5,8],[0,4,8],[2,4,6]];
function winner(b) {
  for (const [a, c, d] of LINES) if (b[a] && b[a] === b[c] && b[a] === b[d]) return b[a];
  return b.includes(0) ? 0 : 3; // 3 = draw
}

const perfectMemo = new Map();
function perfectScore(b, p) { // minimax value for player p to move: 1 win, 0 draw, -1 loss
  const key = b.join('') + p;
  if (perfectMemo.has(key)) return perfectMemo.get(key);
  const w = winner(b);
  let v;
  if (w === 3) v = 0;
  else if (w) v = w === p ? 1 : -1;
  else {
    v = -2;
    for (let i = 0; i < 9; i++) if (!b[i]) { b[i] = p; v = Math.max(v, -perfectScore(b, 3 - p)); b[i] = 0; }
  }
  perfectMemo.set(key, v);
  return v;
}
function perfectMove(b, p) {
  let best = -2, mv = -1;
  for (let i = 0; i < 9; i++) if (!b[i]) { b[i] = p; const v = -perfectScore(b, 3 - p); b[i] = 0; if (v > best) { best = v; mv = i; } }
  return mv;
}

function selfPlayLoop({ games = 20000, every = 1000, test = 100, seed = 8, alpha = 0.3, eps = 0.1 } = {}) {
  const r = rng(seed);
  const V = new Map(); // value of a board for the player who just moved
  const val = k => (V.has(k) ? V.get(k) : 0.5);
  const choose = (b, p, explore) => {
    const moves = []; for (let i = 0; i < 9; i++) if (!b[i]) moves.push(i);
    if (explore && r() < eps) return moves[Math.floor(r() * moves.length)];
    let best = -1, bestMoves = [];
    for (const m of moves) { b[m] = p; const v = val(b.join('') + p); b[m] = 0;
      if (v > best + 1e-12) { best = v; bestMoves = [m]; } else if (Math.abs(v - best) <= 1e-12) bestMoves.push(m); }
    return bestMoves[Math.floor(r() * bestMoves.length)];
  };
  const evalVsPerfect = () => { // the referee counts the results against a player that never makes a mistake
    let losses = 0, draws = 0, wins = 0;
    for (let t = 0; t < test; t++) {
      const b = Array(9).fill(0); const me = t % 2 ? 2 : 1; let p = 1, w = 0;
      while (!(w = winner(b))) { const m = p === me ? choose(b, p, false) : perfectMove(b, p); b[m] = p; p = 3 - p; }
      if (w === 3) draws++; else if (w === me) wins++; else losses++;
    }
    return { losses, draws, wins };
  };
  const rows = [{ games: 0, ...evalVsPerfect() }];
  for (let g = 1; g <= games; g++) {
    const b = Array(9).fill(0); let p = 1, w = 0; const hist = { 1: [], 2: [] };
    while (!(w = winner(b))) { const m = choose(b, p, true); b[m] = p; hist[p].push(b.join('') + p); p = 3 - p; }
    for (const q of [1, 2]) { // the referee's verdict flows back through the player's own moves
      let target = w === 3 ? 0.5 : (w === q ? 1 : 0);
      for (let i = hist[q].length - 1; i >= 0; i--) { const k = hist[q][i]; const v = val(k) + alpha * (target - val(k)); V.set(k, v); target = v; }
    }
    if (g % every === 0) rows.push({ games: g, ...evalVsPerfect() });
  }
  return { rows };
}

if (typeof module !== 'undefined') module.exports = { textLoop, selfPlayLoop, rng };
