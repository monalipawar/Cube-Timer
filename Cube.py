"""CubeArena: speedcubing timer, games and AI coach. Run: streamlit run app.py"""
import datetime as dt
import hashlib
import heapq
import io
import json
import math
import os
import random
import secrets
import threading
import time
import urllib.request
from collections import deque
from functools import lru_cache
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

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


# ---------- timer component ----------
_timer = st.components.v2.component(
    "speed_timer",
    html='<div id="pad" tabindex="0"><div id="clock">0.00</div><div id="hint"></div><div id="ghost" hidden><div id="bar"></div></div><div id="gtext"></div></div>',
    css="""
#pad{border:2px solid var(--st-border-color,#8884);border-radius:16px;padding:36px 8px;
 text-align:center;user-select:none;touch-action:none;cursor:pointer;outline:none;
 color:var(--st-text-color);font-family:var(--st-font,sans-serif)}
#clock{font:700 clamp(56px,13vw,112px)/1.1 monospace}
#hint{opacity:.7}
#ghost{height:14px;margin:14px 8% 4px;border-radius:7px;background:#8883;overflow:hidden}
#ghost[hidden]{display:none}
#bar{height:100%;width:0;background:#7048e8}
""",
    js="""
export default function ({ data, parentElement, setTriggerValue }) {
  parentElement.stopTimer?.();   // never stack listeners on re-render
  const pad = parentElement.querySelector('#pad');
  const clock = parentElement.querySelector('#clock');
  const hint = parentElement.querySelector('#hint');
  let state = 'idle', t0 = 0, inspect0 = 0, penalty = 'OK', raf = 0, hold = 0, wait = false;
  const say = (text) => { hint.textContent = text; };
  const steps = data.steps || [];
  let marks = [];
  const bar = parentElement.querySelector('#bar');
  const gtext = parentElement.querySelector('#gtext');
  parentElement.querySelector('#ghost').hidden = !data.ghost;
  bar.style.width = '0';
  gtext.textContent = data.ghost ? 'Ghost to beat: ' + data.ghost.toFixed(2) : '';
  const stepHint = () => say(steps.length
    ? 'Tap when ' + steps[marks.length] + ' is done' : 'Any key or tap to stop');
  const idleHint = () => say(data.inspection
    ? 'Press space / tap to start inspection' : 'Hold space / finger, release to start');
  const colour = (c) => { clock.style.color = c || ''; };
  idleHint();

  function tick() {
    const now = performance.now();
    if (state === 'running') {
      const run = (now - t0) / 1000;
      clock.textContent = run.toFixed(2);
      if (data.ghost) {
        bar.style.width = Math.min(100, 100 * run / data.ghost) + '%';
        if (run > data.ghost) gtext.textContent = 'The ghost has finished!';
      }
    }
    else if (inspect0) {
      const e = (now - inspect0) / 1000;
      penalty = e > 17 ? 'DNF' : e > 15 ? '+2' : 'OK';
      clock.textContent = penalty === 'OK' ? Math.ceil(15 - e) : penalty;
    }
    raf = requestAnimationFrame(tick);
  }
  function down() {
    if (state === 'running') {
      const now = performance.now();
      if (marks.length < steps.length - 1) {
        if (now - (marks.length ? marks[marks.length - 1] : t0) > 150) marks.push(now);
        stepHint(); return;
      }
      const time = (now - t0) / 1000;
      const splits = steps.length
        ? [...marks, now].map((m, i, all) => Math.round((m - (i ? all[i - 1] : t0)) / 10) / 100) : [];
      cancelAnimationFrame(raf);
      clock.textContent = time.toFixed(2);
      state = 'done'; wait = true; say('Saving...');
      setTriggerValue('solve', { time: Math.floor(time * 100) / 100, penalty, splits, id: data.id });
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
      t0 = performance.now(); inspect0 = 0; state = 'running'; marks = [];
      colour(); stepHint(); tick();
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


def speed_timer(key, solve_id, inspection, on_solve, steps=(), ghost=None):
    # A new key per solve gives a fresh timer.
    full_key = f"{key}_{solve_id}"

    def fire():
        result = st.session_state[full_key].solve
        if result:
            on_solve(result)

    _timer(data={"id": solve_id, "inspection": inspection, "steps": list(steps), "ghost": ghost}, key=full_key, on_solve_change=fire)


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


def save_event(name, spec):
    """Add a custom event, or remove it when spec is None. Past solves are kept."""
    with shared()["lock"]:
        data = load_all()
        events = data.setdefault("events", {})
        if spec is None:
            events.pop(name, None)
        else:
            events[name] = spec
        tmp = DATA.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(DATA)


def clean_name(text):
    return "".join(c for c in text if c.isalnum() or c in " -_").strip()[:20]


# ---------- csTimer scramble engine (GPL-3.0, github.com/cs0x7f/cstimer) ----------
ENGINE_FILE = Path(__file__).with_name("cstimer_module.js")
ENGINE_URL = "https://cdn.jsdelivr.net/npm/cstimer_module@0.1.5/cstimer_module.js"
ENGINE_SHA256 = "07036d5af7ed4f418cde498f3e3157d21686c8ad7603c441341d58f9db543daa"


@st.cache_resource(show_spinner="Loading csTimer scrambles...")
def load_engine():
    from py_mini_racer import MiniRacer
    if ENGINE_FILE.exists():
        code = ENGINE_FILE.read_bytes()
    else:                              # downloaded once, on first run
        with urllib.request.urlopen(ENGINE_URL, timeout=20) as reply:
            code = reply.read()
    if hashlib.sha256(code.replace(b"\r\n", b"\n")).hexdigest() != ENGINE_SHA256:
        raise ValueError("cstimer_module.js is not the expected version")
    ENGINE_FILE.write_bytes(code)
    js = MiniRacer()
    # The library expects to run inside a web worker.
    js.eval("var self=globalThis; function WorkerGlobalScope(){};"
            "Object.defineProperty(WorkerGlobalScope, Symbol.hasInstance, {value: () => true});"
            "self.postMessage=()=>{}; var module={exports:{}}; var exports=module.exports;")
    js.eval(code.decode())
    js.eval(f"var cs=module.exports; cs.setSeed('{secrets.token_hex(16)}')")
    return js, threading.Lock()


def engine_call(expression, seed=None):
    """Run a csTimer function; None if the engine is unavailable or the call fails."""
    try:
        js, lock = load_engine()
        with lock:
            if seed:
                js.eval(f"cs.setSeed({json.dumps(seed)})")
            try:
                return js.eval(expression, timeout_sec=60)
            finally:
                if seed:
                    js.eval(f"cs.setSeed('{secrets.token_hex(16)}')")
    except Exception as error:
        print("csTimer engine:", error)
        return None


# Scramble types and default lengths from csTimer's menu: group -> (event, type, length)
BUILT_IN = {
    'WCA': [
        ('3x3', '333', 0), ('2x2', '222so', 0), ('4x4', '444wca', 40), ('5x5', '555wca', 60),
        ('6x6', '666wca', 80), ('7x7', '777wca', 100), ('3x3 BLD', '333ni', 0),
        ('3x3 FMC', '333fm', 0), ('3x3 OH', '333oh', 0), ('Clock', 'clkwca', 0),
        ('Megaminx', 'mgmp', 70), ('Pyraminx', 'pyrso', 10), ('Skewb', 'skbso', 0),
        ('FTO', 'ftoso', 0), ('Square-1', 'sqrs', 0), ('4x4 BLD', '444bld', 40),
        ('5x5 BLD', '555bld', 60), ('3x3 MBLD', 'r3ni', 5),
    ],
    '3x3x3': [
        ('3x3x3 · random state (WCA)', '333', 0), ('3x3x3 · random move', '333o', 25),
        ('3x3x3 · edges only', 'edges', 0), ('3x3x3 · corners only', 'corners', 0),
        ('3x3x3 · 3x3 ft', '333ft', 0), ('3x3x3 · Custom', '333custom', 0),
    ],
    '3x3x3 CFOP': [
        ('3x3x3 CFOP · PLL', 'pll', 0), ('3x3x3 CFOP · OLL', 'oll', 0),
        ('3x3x3 CFOP · last slot + last layer', 'lsll2', 0), ('3x3x3 CFOP · last layer', 'll', 0),
        ('3x3x3 CFOP · ZBLL', 'zbll', 0), ('3x3x3 CFOP · COLL', 'coll', 0),
        ('3x3x3 CFOP · CLL', 'cll', 0), ('3x3x3 CFOP · ELL', 'ell', 0),
        ('3x3x3 CFOP · 2GLL', '2gll', 0), ('3x3x3 CFOP · ZZLL', 'zzll', 0),
        ('3x3x3 CFOP · ZBLS', 'zbls', 0), ('3x3x3 CFOP · EOLS', 'eols', 0),
        ('3x3x3 CFOP · WVLS', 'wvls', 0), ('3x3x3 CFOP · VLS', 'vls', 0),
        ('3x3x3 CFOP · cross solved', 'f2l', 0), ('3x3x3 CFOP · EOLine', 'eoline', 0),
        ('3x3x3 CFOP · EO Cross', 'eocross', 0), ('3x3x3 CFOP · easy cross', 'easyc', 3),
        ('3x3x3 CFOP · easy xcross', 'easyxc', 4),
    ],
    '3x3x3 Roux': [
        ('3x3x3 Roux · 2nd Block', 'sbrx', 0), ('3x3x3 Roux · CMLL', 'cmll', 0),
        ('3x3x3 Roux · LSE', 'lse', 0), ('3x3x3 Roux · LSE &lt;M, U&gt;', 'lsemu', 0),
    ],
    '3x3x3 Mehta': [
        ('3x3x3 Mehta · 3QB', 'mt3qb', 0), ('3x3x3 Mehta · EOLE', 'mteole', 0),
        ('3x3x3 Mehta · TDR', 'mttdr', 0), ('3x3x3 Mehta · 6CP', 'mt6cp', 0),
        ('3x3x3 Mehta · CDRLL', 'mtcdrll', 0), ('3x3x3 Mehta · L5EP', 'mtl5ep', 0),
        ('3x3x3 Mehta · TTLL', 'ttll', 0),
    ],
    '2x2x2': [
        ('2x2x2 · random state (WCA)', '222so', 0), ('2x2x2 · optimal', '222o', 0),
        ('2x2x2 · 3-gen', '2223', 25), ('2x2x2 · EG', '222eg', 0), ('2x2x2 · CLL', '222eg0', 0),
        ('2x2x2 · EG1', '222eg1', 0), ('2x2x2 · EG2', '222eg2', 0), ('2x2x2 · TCLL+', '222tcp', 0),
        ('2x2x2 · TCLL-', '222tcn', 0), ('2x2x2 · TCLL', '222tc', 0), ('2x2x2 · LS', '222lsall', 0),
        ('2x2x2 · No Bar', '222nb', 0),
    ],
    '4x4x4': [
        ('4x4x4 · WCA', '444wca', 40), ('4x4x4 · random move', '444m', 40),
        ('4x4x4 · SiGN', '444', 40), ('4x4x4 · YJ', '444yj', 40),
        ('4x4x4 · 4x4x4 edges', '4edge', 0), ('4x4x4 · R,r,U,u', 'RrUu', 40),
        ('4x4x4 · Last layer', '444ll', 0), ('4x4x4 · ELL', '444ell', 0),
        ('4x4x4 · Edge only', '444edo', 0), ('4x4x4 · Center only', '444cto', 0),
    ],
    '4x4x4 Yau/Hoya': [
        ('4x4x4 Yau/Hoya · UD center solved', '444ctud', 0),
        ('4x4x4 Yau/Hoya · UD+3E solved', '444ud3c', 0),
        ('4x4x4 Yau/Hoya · Last 8 dedges', '444l8e', 0),
        ('4x4x4 Yau/Hoya · RL center solved', '444ctrl', 0),
        ('4x4x4 Yau/Hoya · RLDX center solved', '444rlda', 0),
        ('4x4x4 Yau/Hoya · RLDX cross solved', '444rlca', 0),
    ],
    '5x5x5': [
        ('5x5x5 · WCA', '555wca', 60), ('5x5x5 · SiGN', '555', 60),
        ('5x5x5 · 5x5x5 edges', '5edge', 8),
    ],
    '6x6x6': [
        ('6x6x6 · WCA', '666wca', 80), ('6x6x6 · SiGN', '666si', 80),
        ('6x6x6 · prefix', '666p', 80), ('6x6x6 · suffix', '666s', 80),
        ('6x6x6 · 6x6x6 edges', '6edge', 8),
    ],
    '7x7x7': [
        ('7x7x7 · WCA', '777wca', 100), ('7x7x7 · SiGN', '777si', 100),
        ('7x7x7 · prefix', '777p', 100), ('7x7x7 · suffix', '777s', 100),
        ('7x7x7 · 7x7x7 edges', '7edge', 8),
    ],
    'Clock': [
        ('Clock · WCA', 'clkwca', 0), ('Clock · wca (old)', 'clkwcab', 0),
        ('Clock · WCA w/o y2', 'clknf', 0), ('Clock · jaap', 'clk', 0),
        ('Clock · optimal', 'clko', 0), ('Clock · concise', 'clkc', 0),
        ('Clock · efficient pin order', 'clke', 0),
    ],
    'Megaminx': [
        ('Megaminx · WCA', 'mgmp', 70), ('Megaminx · Carrot', 'mgmc', 70),
        ('Megaminx · old style', 'mgmo', 70), ('Megaminx · 2-generator R,U', 'minx2g', 30),
        ('Megaminx · last slot + last layer', 'mlsll', 0), ('Megaminx · random state', 'mgmso', 0),
        ('Megaminx · PLL', 'mgmpll', 0), ('Megaminx · Last Layer', 'mgmll', 0),
    ],
    'Pyraminx': [
        ('Pyraminx · random state (WCA)', 'pyrso', 10), ('Pyraminx · optimal', 'pyro', 0),
        ('Pyraminx · random move', 'pyrm', 25), ('Pyraminx · L4E', 'pyrl4e', 0),
        ('Pyraminx · 4 tips', 'pyr4c', 0), ('Pyraminx · No bar', 'pyrnb', 0),
    ],
    'Skewb': [
        ('Skewb · random state (WCA)', 'skbso', 0), ('Skewb · optimal', 'skbo', 0),
        ('Skewb · random move', 'skb', 25), ('Skewb · No bar', 'skbnb', 0),
    ],
    'Square-1': [
        ('Square-1 · random state (WCA)', 'sqrs', 0), ('Square-1 · CSP', 'sqrcsp', 0),
        ('Square-1 · PLL', 'sq1pll', 0), ('Square-1 · face turn metric', 'sq1h', 40),
        ('Square-1 · twist metric', 'sq1t', 20),
    ],
    'FTO (Face-Turning Octahedron)': [
        ('FTO (Face-Turning Octahedron) · random state', 'ftoso', 0),
        ('FTO (Face-Turning Octahedron) · random move', 'fto', 30),
        ('FTO (Face-Turning Octahedron) · L3T', 'ftol3t', 0),
        ('FTO (Face-Turning Octahedron) · L3T+LBT', 'ftol4t', 0),
        ('FTO (Face-Turning Octahedron) · TCP', 'ftotcp', 0),
        ('FTO (Face-Turning Octahedron) · edges only', 'ftoedge', 0),
        ('FTO (Face-Turning Octahedron) · centers only', 'ftocent', 0),
        ('FTO (Face-Turning Octahedron) · corners only', 'ftocorn', 0),
        ('FTO (Face-Turning Octahedron) · Diamond random state', 'dmdso', 0),
    ],
    '15 puzzle': [
        ('15 puzzle · random state URLD', '15prp', 0),
        ('15 puzzle · random state ^<>v', '15prap', 0),
        ('15 puzzle · random state Blank', '15prmp', 0),
        ('15 puzzle · random move URLD', '15p', 80), ('15 puzzle · random move ^<>v', '15pat', 80),
        ('15 puzzle · random move Blank', '15pm', 80),
    ],
    '8 puzzle': [
        ('8 puzzle · random state URLD', '8prp', 0), ('8 puzzle · random state ^<>v', '8prap', 0),
        ('8 puzzle · random state Blank', '8prmp', 0),
    ],
    'LxMxN': [
        ('LxMxN · 1x3x3 (Floppy Cube)', '133', 0), ('LxMxN · 2x2x3 (Tower Cube)', '223', 0),
        ('LxMxN · 2x3x3 (Domino)', '233', 25), ('LxMxN · 3x3x4', '334', 40),
        ('LxMxN · 3x3x5', '335', 25), ('LxMxN · 3x3x6', '336', 40), ('LxMxN · 3x3x7', '337', 40),
        ('LxMxN · 8x8x8', '888', 120), ('LxMxN · 9x9x9', '999', 120),
        ('LxMxN · 10x10x10', '101010', 120), ('LxMxN · 11x11x11', '111111', 120),
        ('LxMxN · NxNxN', 'cubennn', 12), ('LxMxN · Mirror Blocks', 'mrbl', 0),
    ],
    'Gear Cube': [
        ('Gear Cube · random state', 'gearso', 0), ('Gear Cube · optimal', 'gearo', 0),
        ('Gear Cube · random move', 'gear', 10),
    ],
    'Kilominx': [
        ('Kilominx · random state', 'klmso', 0), ('Kilominx · Pochmann', 'klmp', 30),
    ],
    'Gigaminx': [
        ('Gigaminx · Pochmann', 'giga', 300),
    ],
    'Crazy Puzzle': [
        ('Crazy Puzzle · Crazy 3x3x3', 'crz3a', 30),
    ],
    'Cmetrick': [
        ('Cmetrick · Cmetrick', 'cm3', 25), ('Cmetrick · Cmetrick Mini', 'cm2', 25),
    ],
    'Helicopter Cube': [
        ('Helicopter Cube · Heli copter', 'heli', 40),
        ('Helicopter Cube · Curvy copter', 'helicv', 40),
        ('Helicopter Cube · 2x2 Heli random move', 'heli2x2', 70),
        ('Helicopter Cube · 2x2 Heli by group', 'heli2x2g', 5),
    ],
    'Redi Cube': [
        ('Redi Cube · random state', 'rediso', 0), ('Redi Cube · MoYu', 'redim', 8),
        ('Redi Cube · random move', 'redi', 20),
    ],
    'Dino Cube': [
        ('Dino Cube · random state', 'dinoso', 0), ('Dino Cube · optimal', 'dinoo', 0),
    ],
    'Ivy cube': [
        ('Ivy cube · random state', 'ivyso', 0), ('Ivy cube · optimal', 'ivyo', 0),
        ('Ivy cube · random move', 'ivy', 10),
    ],
    'Master Pyraminx': [
        ('Master Pyraminx · random state', 'mpyrso', 0),
        ('Master Pyraminx · random move', 'mpyr', 42),
    ],
    'Pyraminx Crystal': [
        ('Pyraminx Crystal · Pochmann', 'prcp', 70), ('Pyraminx Crystal · old style', 'prco', 70),
    ],
    'Siamese Cube': [
        ('Siamese Cube · 1x1x3 block', 'sia113', 25), ('Siamese Cube · 1x2x3 block', 'sia123', 25),
        ('Siamese Cube · 2x2x2 block', 'sia222', 25),
    ],
    'Square': [
        ('Square · Square-2', 'sq2', 20), ('Square · Super Square-1', 'ssq1t', 20),
    ],
    'Super Floppy': [
        ('Super Floppy ·  ', 'sfl', 25),
    ],
    'UFO': [
        ('UFO · Jaap style', 'ufo', 25),
    ],
    'Icosahedron': [
        ('Icosahedron · Icosamate random move', 'ctico', 60),
    ],
    '3x3x3 subsets': [
        ('3x3x3 subsets · 2-generator R,U', '2gen', 0),
        ('3x3x3 subsets · 2-generator L,U', '2genl', 0),
        ('3x3x3 subsets · Roux-generator M,U', 'roux', 0),
        ('3x3x3 subsets · 3-generator F,R,U', '3gen_F', 0),
        ('3x3x3 subsets · 3-generator R,U,L', '3gen_L', 0),
        ('3x3x3 subsets · 3-generator R,r,U', 'RrU', 0),
        ('3x3x3 subsets · Domino Subgroup', '333drud', 0),
        ('3x3x3 subsets · half turns only', 'half', 0),
        ('3x3x3 subsets · last slot + last layer (old)', 'lsll', 15),
    ],
    'Bandaged Cube': [
        ('Bandaged Cube · Bicube', 'bic', 30), ('Bandaged Cube · Square-1 /,(1,0)', 'bsq', 25),
    ],
    'Relays': [
        ('Relays · lots of 3x3x3s', 'r3', 5), ('Relays · 234 relay', 'r234', 0),
        ('Relays · 2345 relay', 'r2345', 0), ('Relays · 23456 relay', 'r23456', 0),
        ('Relays · 234567 relay', 'r234567', 0), ('Relays · 234 relay (WCA)', 'r234w', 0),
        ('Relays · 2345 relay (WCA)', 'r2345w', 0), ('Relays · 23456 relay (WCA)', 'r23456w', 0),
        ('Relays · 234567 relay (WCA)', 'r234567w', 0), ('Relays · Mini Guildford', 'rmngf', 0),
    ],
    '1x1x1': [
        ('1x1x1 · x y z', '111', 25),
    ],
    '-1x-1x-1': [
        ('-1x-1x-1 ·  ', '-1', 25),
    ],
    '1x1x2': [
        ('1x1x2 ·  ', '112', 25),
    ],
    'LOL': [
        ('LOL ·  ', 'lol', 25),
    ],
    'Derrick Eide': [
        ('Derrick Eide ·  ', 'eide', 25),
    ],
}
EVENT_INFO = {key: (kind, length) for group in BUILT_IN.values() for key, kind, length in group}


def custom_events():
    return load_all().get("events", {})


def scramble_spec(event):
    """-> (csTimer type, length, own move list)."""
    if event in EVENT_INFO:
        return (*EVENT_INFO[event], "")
    own = custom_events().get(event, {})
    return own.get("type"), own.get("length", 0), own.get("moves", "")


def new_scramble(event, seed=None):
    kind, length, moves = scramble_spec(event)
    if moves:
        choices, out = moves.split(), []
        for _ in range(length):
            out.append(random.choice([m for m in choices if not out or m != out[-1]] or choices))
        return " ".join(out)
    if not kind:
        return ""
    result = engine_call(f"String(cs.getScramble({json.dumps(kind)}, {int(length)}))", seed)
    if result:
        return result.strip()
    if event in EVENTS:                # offline fallback for the normal cubes
        return scramble(event, random.Random(seed) if seed else random)
    return ""


def picture(event, scr):
    """SVG of the scrambled puzzle, or None."""
    kind = scramble_spec(event)[0]
    if kind and scr:
        svg = engine_call(f"String(cs.getImage({json.dumps(scr)}, {json.dumps(kind)}) || '')")
        if svg and svg.lstrip().startswith("<svg"):
            return svg
    if event in EVENTS:
        n = EVENTS[event][0]
        return net_svg(n, apply(n, scr))
    return None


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


STEPS = ["Cross", "F2L", "OLL", "PLL"]


def record(result, event, scr, mode, session, ghost=None):
    solve = {"time": result["time"], "penalty": result["penalty"], "event": event,
             "scramble": scr, "mode": mode, "session": session, "ts": time.time()}
    if result.get("splits"):
        solve["splits"] = result["splits"]
    if ghost:
        gap = ghost - value(solve)
        solve["beat_ghost"] = gap > 0
        ss.ghost_msg = (gap > 0, "The ghost wins this one." if math.isinf(gap) else
                        f"You beat the ghost by {gap:.2f}s!" if gap > 0 else
                        f"The ghost won by {-gap:.2f}s.")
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


# name, goal, bonus XP
QUESTS = [("Do 50 solves", 50, 200), ("Solve on 4 different days", 4, 150),
          ("Time 20 trainer cases", 20, 100), ("Beat the ghost 3 times", 3, 100),
          ("Finish 3 daily challenges", 3, 150)]


def week_of(ts):
    return tuple(dt.date.fromtimestamp(ts).isocalendar()[:2])


def quest_weeks():
    """{(year, week): progress for each quest}, worked out from your history."""
    weeks = {}

    def bucket(ts):
        return weeks.setdefault(week_of(ts), {"solves": 0, "days": set(), "train": 0,
                                              "ghost": 0, "daily": 0})

    for s in db["solves"]:
        if s["mode"] == "import":
            continue
        week = bucket(s["ts"])
        week["solves"] += 1
        week["days"].add(dt.date.fromtimestamp(s["ts"]))
        week["ghost"] += bool(s.get("beat_ghost"))
        week["daily"] += s["mode"] == "daily"
    for t in db.get("training", []):
        bucket(t["ts"])["train"] += 1
    return {k: [w["solves"], len(w["days"]), w["train"], w["ghost"], w["daily"]]
            for k, w in weeks.items()}


def quest_xp():
    return sum(xp for progress in quest_weeks().values()
               for done, (_, goal, xp) in zip(progress, QUESTS) if done >= goal)


def this_week():
    return quest_weeks().get(week_of(time.time()), [0] * len(QUESTS))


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
                             "Coach", "Stats", "Mosaic", "Add events", "Trophies & data"])
    own = custom_events()
    groups = list(BUILT_IN) + (["My events"] if own else [])
    group = st.selectbox("Category", groups)
    names = list(own) if group == "My events" else [key for key, _, _ in BUILT_IN[group]]
    event = st.selectbox("Event", names, index=names.index("3x3") if "3x3" in names else 0,
                         key=f"event_{group}")
    session = st.number_input("Session", 1, 15, 1)
    inspection = st.toggle("15s inspection", value=False)
    xp = sum(map(xp_for, db["solves"])) + quest_xp()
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
    finished = sum(done >= goal for done, (_, goal, _) in zip(this_week(), QUESTS))
    st.caption(f"Weekly quests: {finished}/{len(QUESTS)} done")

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
    if not scr:
        if scramble_spec(ev)[0]:
            st.warning("Couldn't create a scramble. Check your internet for the first run, "
                       "and that mini-racer is installed.")
        else:
            st.caption("This event has no scramble.")
        return
    if "\n" in scr or len(scr) > 160:
        st.code(scr, language=None, wrap_lines=True)
    else:
        st.markdown(f"### `{scr}`")
    image = picture(ev, scr)
    if image:
        with st.expander("Scramble preview", expanded=True):
            st.image(image)


def set_penalty(solve, p):
    def edit(d):
        for s in d["solves"]:
            if s["ts"] == solve["ts"]:
                s["penalty"] = p
    change(edit)


def delete(solve):
    change(lambda d: d.update(solves=[s for s in d["solves"] if s["ts"] != solve["ts"]]))


def pick_ghost(event):
    """Let the player choose a time to race; returns seconds or None."""
    def times(solves):
        return [value(s) for s in solves if s["event"] == event]

    options = {"Off": None}
    own = times(db["solves"])
    if own and min(own) < math.inf:
        options["My best"] = min(own)
    recent = average(own, 5)
    if recent and recent < math.inf:
        options["My current ao5"] = recent
    for name, other in load_all()["players"].items():
        best = min(times(other["solves"]), default=math.inf)
        if name != player and best < math.inf:
            options[f"{name}'s best"] = best
    choice = st.selectbox("Ghost race", list(options), key="ghost_choice") if len(options) > 1 else "Off"
    return options.get(choice)


def split_averages():
    """Average seconds per step over solves that have splits."""
    rows = [s["splits"] for s in mine() if len(s.get("splits", [])) == 4 and s["penalty"] != "DNF"]
    return (len(rows), [sum(col) / len(rows) for col in zip(*rows)]) if rows else (0, [])


COACH_RULES = (
    "You are a friendly speedcubing coach. Base claims about the solver on the data given. "
    "You see times, penalties, scrambles and sometimes step splits, but not the moves made. "
    "Judge which step is slow only from split data; without it, suggest turning on Step splits. "
    "Use the computed averages as given. Be brief."
)


def solve_report():
    lines = [f"Selected event: {event}, session {session}."]
    times = [value(s) for s in mine()]
    lines.append(f"Solves: {len(times)}. Best: {fmt(min(times, default=None))}.")
    for size in (5, 12, 100):
        lines.append(f"Current ao{size}: {fmt(average(times, size))}. "
                     f"Best ao{size}: {fmt(best_average(times, size))}.")
    count, averages = split_averages()
    if count:
        lines.append(f"Step split averages over {count} solves: "
                     + ", ".join(f"{n} {a:.2f}s" for n, a in zip(STEPS, averages)))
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
    room.update(times={}, round=room["round"] + 1, scr=new_scramble(room["event"]))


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
                room = rooms.setdefault(code, {"event": event, "scr": new_scramble(event),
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


def case_weights(cases, log):
    """Higher weight for unseen, slow and not-recently-practised cases."""
    overall = sum(t["time"] for t in log) / len(log) if log else 1
    weights = []
    for case in cases:
        tries = [t for t in log if t["case"] == case]
        if not tries:
            weights.append(3.0)
            continue
        recent = [t["time"] for t in tries[-5:]]
        slowness = (sum(recent) / len(recent) / max(overall, 0.01)) ** 2
        days = (time.time() - tries[-1]["ts"]) / 86400
        weights.append(max(slowness * (1 + min(days, 14) / 7), 0.05))
    return weights


def mosaic_page():
    st.header("Mosaic builder")
    st.write("Turn a picture into a wall of cube faces.")
    upload = st.file_uploader("Picture", type=["png", "jpg", "jpeg", "webp"])
    wide = st.slider("Width in cubes", 5, 40, 15)
    dither = st.toggle("Smooth shading (dithering)", value=True)
    if not upload:
        return
    try:
        picture_in = ImageOps.exif_transpose(Image.open(upload)).convert("RGBA")
        flat = Image.new("RGB", picture_in.size, "white")
        flat.paste(picture_in, mask=picture_in.getchannel("A"))
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("Couldn't read that picture.")
        return
    tall = max(1, min(60, round(wide * flat.height / flat.width)))
    palette = Image.new("P", (1, 1))
    rgb = [int(c[i:i + 2], 16) for c in COLORS.values() for i in (1, 3, 5)]
    palette.putpalette(rgb + rgb[:3] * (256 - len(COLORS)))
    small = flat.resize((wide * 3, tall * 3), Image.Resampling.LANCZOS).quantize(
        palette=palette, dither=Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE
    ).convert("RGB")

    def draw(image, cell):
        out = image.resize((image.width * cell, image.height * cell), Image.Resampling.NEAREST)
        pen = ImageDraw.Draw(out)
        for i in range(image.width + 1):
            pen.line([(i * cell, 0), (i * cell, out.height)], fill="#222", width=3 if i % 3 == 0 else 1)
        for i in range(image.height + 1):
            pen.line([(0, i * cell), (out.width, i * cell)], fill="#222", width=3 if i % 3 == 0 else 1)
        return out

    result = draw(small, 10)
    st.image(result)
    st.write(f"**{wide} × {tall} cubes, {wide * tall} in total**")
    buffer = io.BytesIO()
    result.save(buffer, "PNG")
    st.download_button("Download plan (PNG)", buffer.getvalue(), "mosaic.png", "image/png")
    st.subheader("Build it cube by cube")
    left, right = st.columns(2)
    row = left.number_input("Row (from the top)", 1, tall, 1)
    column = right.number_input("Column (from the left)", 1, wide, 1)
    box = ((column - 1) * 3, (row - 1) * 3, column * 3, row * 3)
    st.image(draw(small.crop(box), 50))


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
        order = st.radio("Which cases come up", ["Smart", "Random", "My 5 slowest"],
                         horizontal=True, key=f"order_{step}",
                         help="Smart favours new, slow and long-unseen cases.")
        if order == "My 5 slowest":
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
            choices = [c for c in pool if c != last] or pool
            weights = case_weights(choices, log) if order == "Smart" else None
            case = random.choices(choices, weights)[0]
            auf = random.choice(["", " U", " U'", " U2"])
            ss[key] = (case, inverse(cases[case]) + auf)
        else:
            ss[key] = ("cross", new_scramble("3x3"))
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
        ss.scr, ss.scr_event = new_scramble(event), event
        ss.n += 1
    scr = ss.scr
    show_scramble(event, scr)
    steps = []
    if event in ("3x3", "3x3 OH") and st.toggle("Step splits (tap after Cross, F2L, OLL, PLL)"):
        steps = STEPS
    ghost = pick_ghost(event)
    speed_timer("solo", ss.n, inspection,
                lambda r: record(r, event, scr, "solo", session, ghost), steps, ghost)
    if "ghost_msg" in ss:
        won, message = ss.pop("ghost_msg")
        (st.success if won else st.info)(message)
    if st.button("Skip scramble"):
        ss.pop("scr")
        st.rerun()
    if mine():
        last = mine()[-1]
        st.write(f"Last solve: **{fmt(value(last))}** ({last['penalty']})")
        if last.get("splits"):
            for col, step, split in zip(st.columns(4), STEPS, last["splits"]):
                col.metric(step, f"{split:.2f}")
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
        match = ss.match = {"bot": name, "you": 0, "them": 0, "log": [], "scr": new_scramble("3x3")}

    def battle(r):
        base, rating = BOTS[name]
        bot = max(base * 0.6, random.gauss(base, base * 0.12))
        you = value(r)
        won = you < bot
        match["you" if won else "them"] += 1
        match["log"].append(f"{'✅' if won else '❌'} You {fmt(you)} vs {name} {fmt(bot)}")
        record(r, "3x3", match["scr"], "battle", session)
        match["scr"] = new_scramble("3x3")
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
    scr = new_scramble("3x3", seed=f"daily-{today}")
    done = [s for s in db["solves"] if s["mode"] == "daily"
            and dt.date.fromtimestamp(s["ts"]).isoformat() == today]
    if done:
        st.success(f"Done for today: {fmt(value(done[0]))}. Come back tomorrow!")
    else:
        st.write("One attempt. +20 bonus XP.")
        show_scramble("3x3", scr)
        speed_timer("daily", ss.n, True, lambda r: record(r, "3x3", scr, "daily", session))

elif page == "Trainers":
    trainer_page()

elif page == "Mosaic":
    mosaic_page()

elif page == "Add events":
    st.header("Add your own event")
    name = " ".join(st.text_input("Event name", max_chars=30).split())
    source = st.radio("Scrambles", ["Copy a built-in event", "My own moves", "No scramble"])
    spec = {}
    if source == "Copy a built-in event":
        base = st.selectbox("Built-in event", list(EVENT_INFO), index=list(EVENT_INFO).index("3x3"))
        spec = {"type": EVENT_INFO[base][0], "length": EVENT_INFO[base][1]}
    elif source == "My own moves":
        moves = st.text_input("Moves to choose from, separated by spaces", "R R' R2 U U' U2")
        length = st.number_input("Scramble length", 1, 200, 20)
        spec = {"moves": " ".join(moves.split()), "length": int(length)}
    if st.button("Add event", type="primary"):
        if not name:
            st.warning("Give the event a name.")
        elif name in EVENT_INFO or name in custom_events():
            st.warning("An event with that name already exists.")
        elif source == "My own moves" and not spec["moves"]:
            st.warning("Enter at least one move.")
        else:
            save_event(name, spec)
            st.rerun()
    st.subheader("My events")
    if not custom_events():
        st.caption("None yet. New events appear under the My events category in the sidebar.")
    for existing in custom_events():
        left, right = st.columns([4, 1])
        left.write(existing)
        right.button("Remove", key=f"del_{existing}", on_click=save_event, args=(existing, None))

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
        finite = [t for t in times if not math.isinf(t)]
        if len(finite) >= 5:
            st.subheader("How your times are spread")
            width = next((w for w in (0.5, 1, 2, 5, 10, 30, 60) if (max(finite) - min(finite)) / w <= 20), 300)
            bins = pd.Series([math.floor(t / width) * width for t in finite]).value_counts().sort_index()
            st.bar_chart(pd.DataFrame({"solves": bins.values}, index=bins.index), x_label="seconds")
        count, averages = split_averages()
        if count:
            st.subheader(f"Step splits ({count} solves)")
            st.dataframe(pd.DataFrame({"step": STEPS, "average": [round(a, 2) for a in averages],
                                       "share": [f"{a / sum(averages):.0%}" for a in averages]}),
                         hide_index=True)
        st.write(f"Best ao5: **{fmt(best_average(times, 5))}** · "
                 f"Best ao12: **{fmt(best_average(times, 12))}**")
        table = pd.DataFrame([{"#": i, "time": fmt(value(s)), "penalty": s["penalty"],
                               "mode": s["mode"], "scramble": s["scramble"]}
                              for i, s in enumerate(solves, 1)])
        st.dataframe(table.iloc[::-1], hide_index=True)
        st.download_button("Download CSV", table.to_csv(index=False), "solves.csv")

else:
    st.header("Weekly quests")
    st.caption("New week every Monday. Finished quests add bonus XP.")
    for done, (quest, goal, bonus) in zip(this_week(), QUESTS):
        st.progress(min(done / goal, 1.0),
                    text=f"{'✅ ' if done >= goal else ''}{quest}: {min(done, goal)}/{goal} · +{bonus} XP")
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
