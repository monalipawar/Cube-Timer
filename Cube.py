"""CubeArena: speedcubing timer, games and AI coach. Run: streamlit run app.py"""
import datetime as dt
import heapq
import json
import math
import os
import random
import threading
import time
from collections import deque
from functools import lru_cache
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    import kociemba          # optional: two-phase 3x3 solver
except ImportError:
    kociemba = None

st.set_page_config(page_title="CubeArena", page_icon="🧊", layout="wide")

# ---------- cube engine ----------
FACES = "URFDLB"
COLORS = dict(zip(FACES, ["#f8f8f8", "#e03131", "#2f9e44", "#ffd43b", "#f76707", "#1c6dd0"]))
NORMALS = {"U": (0, 1, 0), "R": (1, 0, 0), "F": (0, 0, 1),
           "D": (0, -1, 0), "L": (-1, 0, 0), "B": (0, 0, -1)}


@lru_cache(None)
def stickers(n):
    """Sticker positions, ordered face by face, row by row (net view)."""
    m, out = n - 1, []
    for f in FACES:
        for r in range(n):
            for c in range(n):
                a, b = 2 * c - m, 2 * r - m
                p = {"U": (a, n, b), "D": (a, -n, -b), "F": (a, -b, n),
                     "B": (-a, -b, -n), "R": (n, -b, -a), "L": (-n, -b, a)}[f]
                out.append(p)
    return tuple(out)


def _turn(p, axis):
    """One clockwise quarter turn seen from the positive end of an axis."""
    x, y, z = p
    return [(x, z, -y), (-z, y, x), (y, -x, z)][axis]


@lru_cache(None)
def move_perm(n, move):
    """perm[i] = where the sticker at i goes."""
    turns = 2 if move.endswith("2") else 3 if move.endswith("'") else 1
    name = move.rstrip("2'")
    if name in ("x", "y", "z"):
        face, layers = {"x": "R", "y": "U", "z": "F"}[name], range(n)
    elif name in ("M", "E", "S"):
        face, layers = {"M": "L", "E": "D", "S": "F"}[name], range(1, n - 1)
    elif name.endswith("w") or name.islower():
        depth = int(name[0]) if name[0].isdigit() else 2
        face, layers = name.lstrip("0123456789")[0].upper(), range(depth)
    else:
        face, layers = name, range(1)
    normal = NORMALS[face]
    axis = next(i for i in range(3) if normal[i])
    sign = normal[axis]
    pos = stickers(n)
    index = {p: i for i, p in enumerate(pos)}
    perm = []
    for i, p in enumerate(pos):
        depth_value = p[axis] * sign
        layer = 0 if depth_value >= n - 1 else (n - 1 - depth_value) // 2
        if depth_value <= -(n - 1):
            layer = n - 1
        if layer in layers:
            q = p
            for _ in range(turns if sign > 0 else 4 - turns):
                q = _turn(q, axis)
            perm.append(index[q])
        else:
            perm.append(i)
    return tuple(perm)


def apply(n, alg, state=None):
    state = list(state or [f for f in FACES for _ in range(n * n)])
    for move in alg.split():
        new = state[:]
        for i, j in enumerate(move_perm(n, move)):
            new[j] = state[i]
        state = new
    return state


def inverse(alg):
    return " ".join(m if m.endswith("2") else m[:-1] if m.endswith("'") else m + "'"
                    for m in reversed(alg.split()))


def net_svg(n, state, width=300, colors=COLORS):
    cell = width / (4 * n)
    origin = {"U": (1, 0), "L": (0, 1), "F": (1, 1), "R": (2, 1), "B": (3, 1), "D": (1, 2)}
    rects = []
    for i, colour in enumerate(state):
        f, k = divmod(i, n * n)
        r, c = divmod(k, n)
        ox, oy = origin[FACES[f]]
        rects.append(f'<rect x="{(ox*n+c)*cell:.2f}" y="{(oy*n+r)*cell:.2f}" width="{cell:.2f}" '
                     f'height="{cell:.2f}" fill="{colors[colour]}" stroke="#111" stroke-width="1"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{cell*3*n:.0f}">'
            + "".join(rects) + "</svg>")


EVENTS = {"2x2": (2, 10), "3x3": (3, 21), "4x4": (4, 44), "5x5": (5, 60),
          "6x6": (6, 80), "7x7": (7, 100)}


def scramble(event, rng=random):
    """Random-move scramble (not WCA random-state)."""
    n, length = EVENTS[event]
    faces = "RUF" if n == 2 else FACES
    axis = {"U": 0, "D": 0, "R": 1, "L": 1, "F": 2, "B": 2}
    out, run = [], []          # run = moves already used on the current axis
    last_axis = None
    while len(out) < length:
        f = rng.choice(faces)
        depth = rng.randint(1, max(1, n // 2))
        if axis[f] == last_axis and (f, depth) in run:
            continue
        if axis[f] != last_axis:
            run, last_axis = [], axis[f]
        run.append((f, depth))
        base = f if depth == 1 else f + "w" if depth == 2 else f"{depth}{f}w"
        out.append(base + rng.choice(["", "'", "2"]))
    return " ".join(out)


# ---------- statistics ----------
def value(solve):
    """Effective time in seconds; DNF is infinity."""
    if solve["penalty"] == "DNF":
        return math.inf
    return solve["time"] + (2 if solve["penalty"] == "+2" else 0)


def average(times, size):
    """WCA-style trimmed average of the last `size` times (csTimer trims 5%)."""
    if len(times) < size:
        return None
    window = sorted(times[-size:])
    trim = math.ceil(size * 0.05)
    return sum(window[trim:-trim]) / (size - 2 * trim)


def best_average(times, size):
    results = [average(times[:i], size) for i in range(size, len(times) + 1)]
    return min(results) if results else None


def fmt(t):
    if t is None:
        return "-"
    if math.isinf(t):
        return "DNF"
    cs = int(round(t * 100))
    m, cs = divmod(cs, 6000)
    return f"{m}:{cs/100:05.2f}" if m else f"{cs/100:.2f}"


# ---------- cross solver ----------
MOVES = [f + s for f in FACES for s in ("", "'", "2")]


def _cross_start(face):
    """Sticker index of the face colour on each of the 4 edges of that face."""
    base = FACES.index(face) * 9
    return tuple(base + k for k in (1, 3, 5, 7))


@lru_cache(None)
def cross_table(face):
    """Breadth-first search over all 190,080 cross states."""
    perms = [move_perm(3, m) for m in MOVES]
    start = _cross_start(face)
    dist, queue = {start: 0}, deque([start])
    while queue:
        s = queue.popleft()
        d = dist[s] + 1
        for p in perms:
            t = (p[s[0]], p[s[1]], p[s[2]], p[s[3]])
            if t not in dist:
                dist[t] = d
                queue.append(t)
    return dist


def solve_cross(alg, face):
    """Shortest solution for one face's cross after the scramble `alg`."""
    dist, s = cross_table(face), _cross_start(face)
    for m in alg.split():
        p = move_perm(3, m)
        s = tuple(p[i] for i in s)
    out = []
    while dist[s]:
        for m in MOVES:
            p = move_perm(3, m)
            t = tuple(p[i] for i in s)
            if dist[t] == dist[s] - 1:
                out.append(m)
                s = t
                break
    return " ".join(out)


PLL = dict(line.split("|") for line in """Aa|x R' U R' D2 R U' R' D2 R2 x'
Ab|x R2 D2 R U R' D2 R U' R x'
E|x' R U' R' D R U R' D' R U R' D R U' R' D' x
F|R' U' F' R U R' U' R' F R2 U' R' U' R U R' U R
Ga|R2 U R' U R' U' R U' R2 U' D R' U R D'
Gb|R' U' R U D' R2 U R' U R U' R U' R2 D
Gc|R2 U' R U' R U R' U R2 U D' R U' R' D
Gd|R U R' U' D R2 U' R U' R' U R' U R2 D'
H|M2 U M2 U2 M2 U M2
Ja|x R2 F R F' R U2 r' U r U2 x'
Jb|R U R' F' R U R' U' R' F R2 U' R' U'
Na|R U R' U R U R' F' R U R' U' R' F R2 U' R' U2 R U' R'
Nb|R' U R U' R' F' U' F R U R' F R' F' R U' R
Ra|R U' R' U' R U R D R' U' R D' R' U2 R'
Rb|R2 F R U R U' R' F' R U2 R' U2 R
T|R U R' U' R' F R2 U' R' U' R U R' F'
Ua|R U' R U R U R U' R' U' R2
Ub|R2 U R U R' U' R' U' R' U R'
V|R' U R' U' y R' F' R2 U' R' U R' F R F y'
Y|F R U' R' U' R U R' F' R U R' U' R' F R F'
Z|M' U M2 U M2 U M' U2 M2""".splitlines())

OLL = {str(i): alg for i, alg in enumerate("""R U2 R2 F R F' U2 R' F R F'
F R U R' U' F' f R U R' U' f'
f R U R' U' f' U' F R U R' U' F'
f R U R' U' f' U F R U R' U' F'
r' U2 R U R' U r
r U2 R' U' R U' r'
r U R' U R U2 r'
r' U' R U' R' U2 r
R U R' U' R' F R2 U R' U' F'
R U R' U R' F R F' R U2 R'
r U R' U R' F R F' R U2 r'
M' R' U' R U' R' U2 R U' M
F U R U' R2 F' R U R U' R'
R' F R U R' F' R F U' F'
r' U' r R' U' R U r' U r
r U r' R U R' U' r U' r'
R U R' U R' F R F' U2 R' F R F'
r U R' U R U2 r2 U' R U' R' U2 r
r' R U R U R' U' r R2 F R F'
r U R' U' M2 U R U' R' U' M'
R U2 R' U' R U R' U' R U' R'
R U2 R2 U' R2 U' R2 U2 R
R2 D R' U2 R D' R' U2 R'
r U R' U' r' F R F'
F' r U R' U' r' F R
R U2 R' U' R U' R'
R U R' U R U2 R'
r U R' U' r' R U R U' R'
R U R' U' R U' R' F' U' F R U R'
F R' F R2 U' R' U' R U R' F2
R' U' F U R U' R' F' R
L U F' U' L' U L F L'
R U R' U' R' F R F'
R U R2 U' R' F R U R U' F'
R U2 R2 F R F' R U2 R'
L' U' L U' L' U L U L F' L' F
F R' F' R U R U' R'
R U R' U R U' R' U' R' F R F'
L F' L' U' L U F U' L'
R' F R U R' U' F' U R
R U R' U R U2 R' F R U R' U' F'
R' U' R U' R' U2 R F R U R' U' F'
F' U' L' U L F
f R U R' U' f'
F R U R' U' F'
R' U' R' F R F' U R
R' U' R' F R F' R' F R F' U R
F R U R' U' R U R' U' F'
r U' r2 U r2 U r2 U' r
r' U r2 U' r2 U' r2 U r'
F U R U' R' U R U' R' F'
R U R' U R U' B U' B' R'
r' U' R U' R' U R U' R' U2 r
r U R' U R U' R' U R U2 r'
R U2 R2 U' R U' R' U2 F R F'
r U r' U R U' R' U R U' R' r U' r'
R U R' U' M' U R U' r'""".splitlines(), 1)}


@lru_cache(None)
def f2l_algs():
    """All 41 F2L cases for the front-right slot, solved by search so none are mistyped."""
    blocks = ["U", "U'", "U2", "R U R'", "R U' R'", "R U2 R'", "F' U F", "F' U' F",
              "F' U2 F", "R' F R F'", "F R' F' R"]

    def move(state, alg):              # state = where the pair's two marker stickers are
        for m in alg.split():
            p = move_perm(3, m)
            state = (p[state[0]], p[state[1]])
        return state

    solved = (29, 23)
    best, queue = {solved: ""}, [(0, "", solved)]
    while queue:                       # cheapest-first search outwards from solved
        cost, alg, state = heapq.heappop(queue)
        if alg != best[state]:
            continue
        for block in blocks:
            new_state = move(state, inverse(block))
            new_alg = f"{block} {alg}".strip()
            old = best.get(new_state)
            if old is None or len(new_alg.split()) < len(old.split()):
                best[new_state] = new_alg
                heapq.heappush(queue, (len(new_alg.split()), new_alg, new_state))
    cases, seen = [], {solved}
    for state, alg in sorted(best.items(), key=lambda item: (len(item[1].split()), item[1])):
        if state not in seen:          # one entry per case, ignoring U-layer turns
            cases.append(alg)
            seen.update(move(state, auf) for auf in ("", "U", "U2", "U'"))
    return {str(i): alg for i, alg in enumerate(cases, 1)}


# ---------- random-state scrambles (2x2 and 3x3) ----------
_CORNERS = [(8, 9, 20), (6, 18, 38), (0, 36, 47), (2, 45, 11),
            (29, 26, 15), (27, 44, 24), (33, 53, 42), (35, 17, 51)]
_EDGES = [(5, 10), (7, 19), (3, 37), (1, 46), (32, 16), (28, 25),
          (30, 43), (34, 52), (23, 12), (21, 41), (50, 39), (48, 14)]


def _parity(perm):
    return sum(a > b for i, a in enumerate(perm) for b in perm[i + 1:]) % 2


def random_state(rng):
    """A uniformly random legal 3x3, as a 54-letter facelet string."""
    cp, ep = rng.sample(range(8), 8), rng.sample(range(12), 12)
    if _parity(cp) != _parity(ep):
        ep[0], ep[1] = ep[1], ep[0]
    co = [rng.randrange(3) for _ in range(7)]
    eo = [rng.randrange(2) for _ in range(11)]
    co.append(-sum(co) % 3)
    eo.append(-sum(eo) % 2)
    state = list(apply(3, ""))
    for slots, perm, twists in ((_CORNERS, cp, co), (_EDGES, ep, eo)):
        for slot, piece, twist in zip(slots, perm, twists):
            for k in range(len(slot)):
                state[slot[(k + twist) % len(slot)]] = FACES[slots[piece][k] // 9]
    return "".join(state)


_TWO_MOVES = [f + s for f in "RUF" for s in ("", "'", "2")]


def _search(start, depth):
    """Breadth-first search: state -> shortest move list from `start`."""
    perms = [(m, move_perm(2, m)) for m in _TWO_MOVES]
    seen, frontier = {start: ()}, [start]
    for _ in range(depth):
        following = []
        for s in frontier:
            for m, p in perms:
                new = [""] * 24
                for i, j in enumerate(p):
                    new[j] = s[i]
                t = "".join(new)
                if t not in seen:
                    seen[t] = seen[s] + (m,)
                    following.append(t)
        frontier = following
    return seen


@lru_cache(None)
def _from_solved():
    return _search("".join(apply(2, "")), 6)


def random_2x2(rng):
    """Uniform random 2x2 state (at least 4 moves from solved), optimal length."""
    solved = _from_solved()
    while True:
        # Permute and twist 7 corners; the down-back-left one stays put.
        fixed = next(i for i, c in enumerate(_CORNERS) if set(c) == {33, 53, 42})
        free = [i for i in range(8) if i != fixed]
        perm = rng.sample(free, 7)
        twist = [rng.randrange(3) for _ in range(6)]
        twist.append(-sum(twist) % 3)
        state = [f for f in FACES for _ in range(9)]
        for slot, piece, t in zip(free, perm, twist):
            for k in range(3):
                state[_CORNERS[slot][(k + t) % 3]] = FACES[_CORNERS[piece][k] // 9]
        target = "".join(state[f * 9 + k] for f in range(6) for k in (0, 2, 6, 8))
        # Meet in the middle: search out from the target until it hits the table.
        best = None
        for mid, path in _search(target, 5).items():
            if mid in solved:
                moves = list(path) + inverse(" ".join(solved[mid])).split()
                if best is None or len(moves) < len(best):
                    best = moves
        if len(best) >= 4:
            return inverse(" ".join(best))


def is_random_state(event):
    return event == "2x2" or (event == "3x3" and kociemba is not None)


def official_scramble(event, rng=random):
    """Random-state where supported, otherwise random-move."""
    if event == "2x2":
        return random_2x2(rng)
    if event == "3x3" and kociemba:
        while True:
            state = random_state(rng)
            if state == "".join(apply(3, "")):
                continue
            solution = kociemba.solve(state)
            if len(solution.split()) > 1:
                return inverse(solution)
    return scramble(event, rng)


# ---------- timer component ----------
_timer = st.components.v2.component(
    "speed_timer",
    html='<div id="pad" tabindex="0"><div id="clock">0.00</div><div id="hint"></div></div>',
    css="""
#pad{border:2px solid var(--st-border-color,#8884);border-radius:16px;padding:36px 8px;
 text-align:center;user-select:none;touch-action:none;cursor:pointer;outline:none;
 color:var(--st-text-color);font-family:var(--st-font,sans-serif)}
#clock{font:700 clamp(56px,13vw,112px)/1.1 monospace}
#hint{opacity:.7}
""",
    js="""
export default function ({ data, parentElement, setTriggerValue }) {
  parentElement.stopTimer?.();   // never stack listeners on re-render
  const pad = parentElement.querySelector('#pad');
  const clock = parentElement.querySelector('#clock');
  const hint = parentElement.querySelector('#hint');
  let state = 'idle', t0 = 0, inspect0 = 0, penalty = 'OK', raf = 0, hold = 0, wait = false;
  const say = (text) => { hint.textContent = text; };
  const idleHint = () => say(data.inspection
    ? 'Press space / tap to start inspection' : 'Hold space / finger, release to start');
  const colour = (c) => { clock.style.color = c || ''; };
  idleHint();

  function tick() {
    const now = performance.now();
    if (state === 'running') clock.textContent = ((now - t0) / 1000).toFixed(2);
    else if (inspect0) {
      const e = (now - inspect0) / 1000;
      penalty = e > 17 ? 'DNF' : e > 15 ? '+2' : 'OK';
      clock.textContent = penalty === 'OK' ? Math.ceil(15 - e) : penalty;
    }
    raf = requestAnimationFrame(tick);
  }
  function down() {
    if (state === 'running') {
      const time = (performance.now() - t0) / 1000;
      cancelAnimationFrame(raf);
      clock.textContent = time.toFixed(2);
      state = 'done'; wait = true; say('Saving...');
      setTriggerValue('solve', { time: Math.floor(time * 100) / 100, penalty, id: data.id });
      return;
    }
    if (state === 'done' || wait) return;
    if (data.inspection && !inspect0) {
      inspect0 = performance.now(); wait = true;
      say('Inspecting. Hold, then release to start'); tick(); return;
    }
    state = 'holding'; colour('#e03131');
    hold = setTimeout(() => { state = 'ready'; colour('#2f9e44'); }, 300);
  }
  function up() {
    wait = false;
    clearTimeout(hold);
    if (state === 'ready') {
      cancelAnimationFrame(raf);
      t0 = performance.now(); inspect0 = 0; state = 'running';
      colour(); say('Any key or tap to stop'); tick();
    } else if (state === 'holding') { state = 'idle'; colour(); }
  }
  // Only real text entry blocks the timer; a focused radio or closed dropdown doesn't.
  const typing = (e) => {
    const el = e.composedPath()[0];
    if (el.tagName === 'TEXTAREA' || el.isContentEditable) return true;
    if (el.tagName !== 'INPUT') return false;
    if (el.getAttribute('role') === 'combobox') return el.getAttribute('aria-expanded') === 'true';
    return ['text', 'number', 'search', 'password'].includes(el.type);
  };
  const keydown = (e) => {
    if (typing(e) || (e.code !== 'Space' && state !== 'running')) return;
    e.preventDefault(); e.stopPropagation();
    if (!e.repeat) down();
  };
  const keyup = (e) => {
    if (typing(e) || e.code !== 'Space') return;
    e.preventDefault(); up();
  };
  const pdown = (e) => { e.preventDefault(); pad.focus(); down(); };
  document.addEventListener('keydown', keydown, true);
  document.addEventListener('keyup', keyup, true);
  pad.addEventListener('pointerdown', pdown);
  pad.addEventListener('pointerup', up);
  const stop = () => {
    cancelAnimationFrame(raf); clearTimeout(hold);
    document.removeEventListener('keydown', keydown, true);
    document.removeEventListener('keyup', keyup, true);
    pad.removeEventListener('pointerdown', pdown);
    pad.removeEventListener('pointerup', up);
  };
  parentElement.stopTimer = stop;
  return stop;
}
""",
)


def speed_timer(key, solve_id, inspection, on_solve):
    # A new key per solve gives a fresh timer.
    full_key = f"{key}_{solve_id}"

    def fire():
        result = st.session_state[full_key].solve
        if result:
            on_solve(result)

    _timer(data={"id": solve_id, "inspection": inspection}, key=full_key, on_solve_change=fire)


# ---------- app ----------
DATA = Path(__file__).with_name("data.json")
BOTS = {"Rookie Rex": (45, 800), "Casual Cass": (30, 1000), "Sub-20 Sam": (19, 1300),
        "Speedy Sol": (13, 1600), "Legend Lux": (8, 2000)}



@st.cache_resource
def shared():
    """One object for every browser connected to this server."""
    return {"lock": threading.RLock(), "rooms": {}}


def new_player():
    return {"solves": [], "elo": 1000, "battles": []}


def load_all():
    if not DATA.exists():
        return {"players": {}}
    data = json.loads(DATA.read_text())
    if "players" not in data:          # file from the single-player version
        data = {"players": {"Player 1": {**new_player(), **data}}}
    return data


def change(edit):
    """Apply `edit` to the current player's latest data and save it safely."""
    with shared()["lock"]:
        data = load_all()
        mine_now = data["players"].setdefault(player, new_player())
        edit(mine_now)
        tmp = DATA.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(DATA)
    db.update(mine_now)


def clean_name(text):
    return "".join(c for c in text if c.isalnum() or c in " -_").strip()[:20]


ss = st.session_state
ss.setdefault("n", 0)

# ---------- player profiles ----------
player = ss.get("player") or clean_name(st.query_params.get("player", ""))
if not player:
    st.title("🧊 Who's cubing?")
    names = list(load_all()["players"])
    pick = st.selectbox("Existing player", names, index=None) if names else None
    typed = st.text_input("Or type a new name", max_chars=20)
    if st.button("Start", type="primary"):
        chosen = clean_name(typed) or pick
        if chosen:
            ss.player = st.query_params["player"] = chosen
            st.rerun()
        st.warning("Pick or type a name.")
    st.stop()
ss.player = st.query_params["player"] = player
db = load_all()["players"].get(player, new_player())


def record(result, event, scr, mode, session):
    solve = {"time": result["time"], "penalty": result["penalty"], "event": event,
             "scramble": scr, "mode": mode, "session": session, "ts": time.time()}
    previous = [value(s) for s in db["solves"] if s["event"] == event]
    change(lambda d: d["solves"].append(solve))
    if previous and value(solve) < min(previous):
        ss.party = f"New {event} personal best: {fmt(value(solve))}"
    ss.n += 1
    ss.pop("scr", None)


# ---------- game layer ----------
def xp_for(s):
    if s["penalty"] == "DNF":
        return 2
    return 10 + (20 if s["mode"] == "daily" else 0) + (5 if s["mode"] == "battle" else 0)


def streak():
    days = {dt.date.fromtimestamp(s["ts"]) for s in db["solves"]}
    day = dt.date.today()
    if day not in days:
        day -= dt.timedelta(1)
    count = 0
    while day in days:
        count, day = count + 1, day - dt.timedelta(1)
    return count


def achievements():
    solves = db["solves"]
    three = [value(s) for s in solves if s["event"] == "3x3"]
    return [
        ("🎉 First solve", len(solves) >= 1),
        ("🔥 3-day streak", streak() >= 3),
        ("💯 100 solves", len(solves) >= 100),
        ("⚡ Sub-30 3x3", any(t < 30 for t in three)),
        ("🚀 Sub-20 3x3", any(t < 20 for t in three)),
        ("👑 Sub-10 3x3", any(t < 10 for t in three)),
        ("📅 Daily challenger", any(s["mode"] == "daily" for s in solves)),
        ("🤖 Bot slayer", any(b["won"] for b in db["battles"])),
        ("🧩 Big cuber", any(s["event"] in ("5x5", "6x6", "7x7") for s in solves)),
    ]


with st.sidebar:
    st.title("🧊 CubeArena")
    st.write(f"Playing as **{player}**")
    if st.button("Switch player"):
        st.query_params.clear()
        ss.clear()
        st.rerun()
    page = st.radio("Mode", ["Timer", "Race", "Bot battle", "Daily challenge", "Trainers",
                             "Coach", "Stats", "Trophies & data"])
    event = st.selectbox("Event", list(EVENTS), index=1)
    session = st.number_input("Session", 1, 15, 1)
    inspection = st.toggle("15s inspection", value=False)
    xp = sum(map(xp_for, db["solves"]))
    level = int((xp / 50) ** 0.5) + 1
    low, high = 50 * (level - 1) ** 2, 50 * level ** 2
    st.progress((xp - low) / (high - low), text=f"Level {level} · {xp} XP")
    c1, c2 = st.columns(2)
    c1.metric("Streak", f"{streak()} 🔥")
    done = sum(s["mode"] != "import" for s in db["solves"])
    if done >= 25:
        c2.metric("Elo", db["elo"])
    else:
        c2.caption(f"Do 25 solves to see your Elo ({done}/25)")

if "party" in ss:
    st.balloons()
    st.success(ss.pop("party"))


def mine():
    return [s for s in db["solves"] if s["event"] == event and s["session"] == session]


def stat_row():
    times = [value(s) for s in mine()]
    finite = [t for t in times if not math.isinf(t)]
    mo3 = sum(times[-3:]) / 3 if len(times) >= 3 else None
    items = [("Solves", len(times)), ("Best", fmt(min(finite, default=None))), ("mo3", fmt(mo3)),
             ("ao5", fmt(average(times, 5))), ("ao12", fmt(average(times, 12))),
             ("ao100", fmt(average(times, 100)))]
    for col, (label, val) in zip(st.columns(len(items)), items):
        col.metric(label, val)


def show_scramble(ev, scr):
    n = EVENTS[ev][0]
    st.markdown(f"### `{scr}`")
    st.caption("Random-state scramble" if is_random_state(ev) else "Random-move scramble")
    with st.expander("Scramble preview (white top, green front)", expanded=True):
        st.image(net_svg(n, apply(n, scr)))


def set_penalty(solve, p):
    def edit(d):
        for s in d["solves"]:
            if s["ts"] == solve["ts"]:
                s["penalty"] = p
    change(edit)


def delete(solve):
    change(lambda d: d.update(solves=[s for s in d["solves"] if s["ts"] != solve["ts"]]))


COACH_RULES = (
    "You are a friendly speedcubing coach. Base claims about the solver on the data given. "
    "You only see times, penalties and scrambles, not the moves made, so never claim to know "
    "which step was slow; suggest how to find out. Use the computed averages as given. Be brief."
)


def solve_report():
    lines = [f"Selected event: {event}, session {session}."]
    times = [value(s) for s in mine()]
    lines.append(f"Solves: {len(times)}. Best: {fmt(min(times, default=None))}.")
    for size in (5, 12, 100):
        lines.append(f"Current ao{size}: {fmt(average(times, size))}. "
                     f"Best ao{size}: {fmt(best_average(times, size))}.")
    lines.append("Last 50 solves, oldest first (time | penalty | scramble):")
    lines += [f"{fmt(value(s))} | {s['penalty']} | {s['scramble']}" for s in mine()[-50:]]
    return "\n".join(lines)


def next_round(room):
    """Score the finished round and deal a new scramble. Call with the lock held."""
    finished = {p: t for p, t in room["times"].items() if not math.isinf(t)}
    if finished:
        fastest = min(finished.values())
        for p, t in finished.items():
            if t == fastest and p in room["wins"]:
                room["wins"][p] += 1
    room["last"] = dict(room["times"])
    room.update(times={}, round=room["round"] + 1, scr=official_scramble(room["event"]))


@st.fragment(run_every=2)
def scoreboard(code, seen_round):
    room = shared()["rooms"].get(code)
    if not room:
        return
    if room["round"] != seen_round:
        st.rerun(scope="app")          # new scramble: redraw the whole page
    with shared()["lock"]:
        rows = []
        everyone = all(p in room["times"] for p in room["wins"])
        for p, wins in sorted(room["wins"].items(), key=lambda item: -item[1]):
            done = p in room["times"]
            now = fmt(room["times"][p]) if done and everyone else "done ✅" if done else "solving..."
            last = fmt(room["last"][p]) if p in room["last"] else "-"
            rows.append({"player": p, "wins": wins, "this round": now, "last round": last})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    label = "Next round" if everyone else "End round now (missing players get no time)"
    if st.button(label, key="advance"):
        with shared()["lock"]:
            if room["round"] == seen_round:
                next_round(room)
        st.rerun(scope="app")


def race_page():
    rooms = shared()["rooms"]
    code = ss.get("room")
    if code not in rooms:
        st.header("Race friends")
        code = clean_name(st.text_input("Room name", max_chars=20)).lower()
        st.caption(f"A new room uses the event in the sidebar ({event}).")
        if st.button("Create or join", type="primary") and code:
            with shared()["lock"]:
                room = rooms.setdefault(code, {"event": event, "scr": official_scramble(event),
                                               "round": 1, "times": {}, "last": {}, "wins": {}})
                room["wins"].setdefault(player, 0)
            ss.room = code
            st.rerun()
        return
    room = rooms[code]
    with shared()["lock"]:
        room["wins"].setdefault(player, 0)
        number, scr, ev = room["round"], room["scr"], room["event"]
        submitted = player in room["times"]
    st.header(f"Room {code} · {ev} · round {number}")

    def submit(r):
        with shared()["lock"]:
            if room["round"] == number:
                room["times"].setdefault(player, value(r))
        record(r, ev, scr, "race", session)

    show_scramble(ev, scr)
    if submitted:
        st.success("Time sent. Waiting for the others.")
    else:
        speed_timer(f"race_{code}", number, inspection, submit)
    scoreboard(code, number)
    if st.button("Leave room"):
        with shared()["lock"]:
            room["wins"].pop(player, None)
            room["times"].pop(player, None)
            if not room["wins"]:
                rooms.pop(code, None)
        ss.pop("room")
        st.rerun()


# Trainers are shown with yellow on top, green in front (white cross on the bottom).
TRAIN_COLORS = {**COLORS, "U": COLORS["D"], "D": COLORS["U"], "R": COLORS["L"], "L": COLORS["R"]}


def case_label(step, case):
    return case if step == "PLL" else f"{step} {case}"


def trainer_page():
    st.header("Trainers")
    step = st.radio("Step", ["Cross", "F2L", "OLL", "PLL"], horizontal=True)
    st.caption("Hold your cube with yellow on top and green in front.")
    log = [t for t in db.get("training", []) if t["step"] == step]
    cases = {} if step == "Cross" else {"F2L": f2l_algs, "OLL": lambda: OLL, "PLL": lambda: PLL}[step]()
    if step in ("OLL", "PLL") and st.radio("Practice", ["Timed", "Recognition quiz"],
                                           horizontal=True) == "Recognition quiz":
        quiz(step, cases)
        return

    pool = list(cases)
    if cases:
        chosen = st.multiselect("Cases to practise (empty means all)", pool,
                                format_func=lambda c: case_label(step, c), key=f"pick_{step}")
        pool = chosen or pool
        if st.toggle("Focus on my 5 slowest", key=f"slow_{step}"):
            means = {}
            for t in log:
                if t["case"] in pool:
                    means.setdefault(t["case"], []).append(t["time"])
            slow = sorted(means, key=lambda c: -sum(means[c]) / len(means[c]))[:5]
            if slow:
                pool = slow
            else:
                st.info("Time a few cases first. Using all selected cases for now.")

    key = f"drill_{step}"
    if key not in ss or (cases and ss[key][0] not in pool):
        if cases:
            last = ss.get(f"last_{step}")
            case = random.choice([c for c in pool if c != last] or pool)
            auf = random.choice(["", " U", " U'", " U2"])
            ss[key] = (case, inverse(cases[case]) + auf)
        else:
            ss[key] = ("cross", official_scramble("3x3"))
        ss.n += 1
    case, setup = ss[key]

    st.markdown(f"**Set up from a solved cube:** `{setup}`")
    st.image(net_svg(3, apply(3, setup), colors=TRAIN_COLORS))
    st.write(f"Time only your **{step}**, then stop the timer.")

    def finished(r):
        attempt = {"step": step, "case": case, "time": r["time"], "ts": time.time()}
        change(lambda d: d.setdefault("training", []).append(attempt))
        ss[f"last_{step}"] = case
        ss.pop(key, None)
        ss.n += 1

    speed_timer(f"train_{step}", ss.n, False, finished)
    if st.button("Skip"):
        ss[f"last_{step}"] = case
        ss.pop(key)
        st.rerun()
    if st.toggle("Show solution", key=f"sol_{step}_{ss.n}"):
        if cases:
            st.write(f"{case_label(step, case)} (turn the top layer first if it doesn't line up)")
            st.code(cases[case])
        else:
            st.code(solve_cross(setup, "D") or "Already solved")

    if log:
        last = log[-1]
        name = "Cross" if step == "Cross" else case_label(step, last["case"])
        st.subheader(f"Last: {fmt(last['time'])} ({name})")
        st.button("Delete last time", on_click=lambda: change(lambda d: d.update(
            training=[t for t in d["training"] if t["ts"] != last["ts"]])))
        rows = {}
        for t in log:
            rows.setdefault(t["case"], []).append(t["time"])
        table = [{"case": "Cross" if step == "Cross" else case_label(step, c), "tries": len(v),
                  "best": min(v), "average": round(sum(v) / len(v), 2),
                  "last 5 average": round(sum(v[-5:]) / len(v[-5:]), 2)} for c, v in rows.items()]
        st.dataframe(pd.DataFrame(table).sort_values("average", ascending=False), hide_index=True)


def quiz(step, cases):
    key = f"quiz_{step}"

    def deal(previous=None):
        answer = random.choice([c for c in cases if c != previous])
        options = random.sample([c for c in cases if c != answer], 3) + [answer]
        random.shuffle(options)
        auf = random.choice(["", " U", " U'", " U2"])
        ss[key] = (answer, options, inverse(cases[answer]) + auf)

    if key not in ss:
        deal()
    answer, options, setup = ss[key]
    st.image(net_svg(3, apply(3, setup), 380, TRAIN_COLORS))
    score = ss.setdefault(f"score_{step}", [0, 0])

    def guess(choice):
        score[0] += choice == answer
        score[1] += 1
        ss[f"said_{step}"] = (choice == answer, f"That was {case_label(step, answer)}: {cases[answer]}")
        deal(answer)

    for col, option in zip(st.columns(4), options):
        col.button(case_label(step, option), on_click=guess, args=(option,), key=f"g{step}{option}")
    if f"said_{step}" in ss:
        ok, message = ss[f"said_{step}"]
        (st.success if ok else st.error)(("Correct! " if ok else "Not quite. ") + message)
    st.metric("Score", f"{score[0]} / {score[1]}")


if page == "Race":
    race_page()

elif page == "Timer":
    if ss.get("scr_event") != event or "scr" not in ss:
        ss.scr, ss.scr_event = official_scramble(event), event
        ss.n += 1
    scr = ss.scr
    show_scramble(event, scr)
    speed_timer("solo", ss.n, inspection,
                lambda r: record(r, event, scr, "solo", session))
    if st.button("Skip scramble"):
        ss.pop("scr")
        st.rerun()
    if mine():
        last = mine()[-1]
        st.write(f"Last solve: **{fmt(value(last))}** ({last['penalty']})")
        a, b, c, d = st.columns(4)
        a.button("OK", on_click=set_penalty, args=(last, "OK"))
        b.button("+2", on_click=set_penalty, args=(last, "+2"))
        c.button("DNF", on_click=set_penalty, args=(last, "DNF"))
        d.button("Delete", on_click=delete, args=(last,))
    stat_row()
    if event == "3x3":
        with st.expander("Cross solver (shortest solution, spoiler!)"):
            colour = st.selectbox("Cross colour", ["Yellow", "White", "Green", "Blue", "Red", "Orange"])
            face = {"White": "U", "Yellow": "D", "Green": "F", "Blue": "B",
                    "Red": "R", "Orange": "L"}[colour]
            if st.toggle("Show solution"):
                with st.spinner("Searching (first time takes a few seconds)"):
                    st.code(solve_cross(scr, face) or "Already solved")
                st.caption("Apply from the scramble orientation: white top, green front.")

elif page == "Bot battle":
    st.header("First to 3 wins")
    name = st.selectbox("Opponent", list(BOTS), format_func=lambda k: f"{k} (~{BOTS[k][0]}s on 3x3)")
    match = ss.get("match")
    if not match or match["bot"] != name:
        match = ss.match = {"bot": name, "you": 0, "them": 0, "log": [], "scr": official_scramble("3x3")}

    def battle(r):
        base, rating = BOTS[name]
        bot = max(base * 0.6, random.gauss(base, base * 0.12))
        you = value(r)
        won = you < bot
        match["you" if won else "them"] += 1
        match["log"].append(f"{'✅' if won else '❌'} You {fmt(you)} vs {name} {fmt(bot)}")
        record(r, "3x3", match["scr"], "battle", session)
        match["scr"] = official_scramble("3x3")
        if 3 in (match["you"], match["them"]):
            victory = match["you"] == 3
            expected = 1 / (1 + 10 ** ((rating - db["elo"]) / 400))
            def finish(d):
                d["elo"] = round(d["elo"] + 32 * (victory - expected))
                d["battles"].append({"bot": name, "won": victory, "ts": time.time()})
            change(finish)
            if victory:
                ss.party = f"You beat {name}!"

    st.subheader(f"You {match['you']} : {match['them']} {name}")
    if 3 in (match["you"], match["them"]):
        st.info("You won the match!" if match["you"] == 3 else "The bot took it. Rematch?")
        if st.button("New match"):
            ss.pop("match")
            st.rerun()
    else:
        show_scramble("3x3", match["scr"])
        speed_timer("battle", ss.n, inspection, battle)
    for line in reversed(match["log"]):
        st.write(line)

elif page == "Daily challenge":
    today = dt.date.today().isoformat()
    st.header(f"Daily 3x3 · {today}")
    scr = official_scramble("3x3", random.Random(today))
    done = [s for s in db["solves"] if s["mode"] == "daily" and s["scramble"] == scr]
    if done:
        st.success(f"Done for today: {fmt(value(done[0]))}. Come back tomorrow!")
    else:
        st.write("One attempt. +20 bonus XP.")
        show_scramble("3x3", scr)
        speed_timer("daily", ss.n, True, lambda r: record(r, "3x3", scr, "daily", session))

elif page == "Trainers":
    trainer_page()

elif page == "Coach":
    st.header("Solve coach")
    st.caption("Your times and scrambles are sent to Google's Gemini API when you ask a question.")
    try:
        saved_key = st.secrets.get("GEMINI_API_KEY", "")
    except FileNotFoundError:
        saved_key = ""
    saved_key = saved_key or os.environ.get("GEMINI_API_KEY", "")
    if st.context.ip_address not in (None, "127.0.0.1", "::1"):
        saved_key = ""                 # other devices must type their own key
    api_key = saved_key or st.text_input(
        "Gemini API key", type="password")
    model = st.text_input("Model", "gemini-3.8-flash")
    ss.setdefault("chat", [])
    if st.button("Clear chat"):
        ss.chat = []
    for role, text in ss.chat:
        st.chat_message(role).markdown(text)
    question = st.chat_input("Ask about your solves")
    if question and not api_key:
        st.warning("Add your Gemini API key first.")
    elif question:
        st.chat_message("user").markdown(question)
        history = "\n".join(f"{role}: {text}" for role, text in ss.chat[-8:])
        try:
            from google import genai
            with st.spinner("Thinking"), genai.Client(api_key=api_key) as client:
                answer = client.interactions.create(
                    model=model,
                    system_instruction=COACH_RULES,
                    input=f"{solve_report()}\n\nChat so far:\n{history}\n\nQuestion: {question}",
                    store=False,
                ).output_text
        except Exception as error:  # show bad key, quota or model errors in the page
            st.error(f"Gemini request failed: {error}")
        else:
            st.chat_message("assistant").markdown(answer)
            ss.chat += [("user", question), ("assistant", answer)]

elif page == "Stats":
    st.header(f"{event} · session {session}")
    stat_row()
    solves = mine()
    if not solves:
        st.info("No solves yet in this event and session.")
    else:
        times = [value(s) for s in solves]
        clean = lambda x: None if x is None or math.isinf(x) else round(x, 2)
        chart = pd.DataFrame({
            "single": [clean(t) for t in times],
            "ao5": [clean(average(times[:i], 5)) for i in range(1, len(times) + 1)],
            "ao12": [clean(average(times[:i], 12)) for i in range(1, len(times) + 1)],
        }, index=range(1, len(times) + 1))
        st.line_chart(chart.astype(float))
        st.write(f"Best ao5: **{fmt(best_average(times, 5))}** · "
                 f"Best ao12: **{fmt(best_average(times, 12))}**")
        table = pd.DataFrame([{"#": i, "time": fmt(value(s)), "penalty": s["penalty"],
                               "mode": s["mode"], "scramble": s["scramble"]}
                              for i, s in enumerate(solves, 1)])
        st.dataframe(table.iloc[::-1], hide_index=True)
        st.download_button("Download CSV", table.to_csv(index=False), "solves.csv")

else:
    st.header("Trophies")
    for i, (label, got) in enumerate(achievements()):
        if i % 3 == 0:
            cols = st.columns(3)
        (cols[i % 3].success if got else cols[i % 3].info)(label if got else f"🔒 {label}")

    st.header("csTimer import / export")
    st.caption("Imported solves are filed under the event chosen in the sidebar.")
    upload = st.file_uploader("csTimer export file", type=["txt", "json"])
    if upload and st.button("Import"):
        try:
            raw = json.loads(upload.getvalue().decode("utf-8-sig"))
            seen = {(s["ts"], s["scramble"], s["time"]) for s in db["solves"]}
            new = []
            for key, rows in raw.items():
                if not key.startswith("session") or not isinstance(rows, list):
                    continue
                number = int(key[7:])
                for row in rows:
                    (pen, ms), scr = row[0][:2], row[1]
                    ts = row[3] if len(row) > 3 else time.time()
                    item = {"time": ms / 1000, "scramble": scr.strip(), "ts": ts,
                            "penalty": "DNF" if pen == -1 else "+2" if pen else "OK",
                            "event": event, "mode": "import", "session": number}
                    if (ts, item["scramble"], item["time"]) not in seen:
                        new.append(item)
            change(lambda d: d.update(solves=sorted(d["solves"] + new, key=lambda s: s["ts"])))
            st.success(f"Imported {len(new)} solves.")
        except (ValueError, KeyError, TypeError, IndexError, AttributeError):
            st.error("That doesn't look like a csTimer export.")

    out = {}
    for s in db["solves"]:
        if s["event"] == event:
            pen = -1 if s["penalty"] == "DNF" else 2000 if s["penalty"] == "+2" else 0
            out.setdefault(f"session{s['session']}", []).append(
                [[pen, round(s["time"] * 1000)], s["scramble"], "", int(s["ts"])])
    st.download_button(f"Export {event} for csTimer", json.dumps(out), "cubearena_cstimer.txt")
