"""CubeArena: speedcubing timer, games and AI coach. Run: streamlit run app.py"""
import datetime as dt
import hashlib
import heapq
import html
import io
import json
import math
import os
import random
import re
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
st.html("""<style>
.block-container {max-width: 920px; padding-top: 3rem;}
[data-testid="stAppDeployButton"] {display: none;}
.scramble {font: 600 clamp(17px, 2.6vw, 25px)/1.6 monospace; text-align: center; padding: 14px 16px;
           border: 1px solid rgba(128,128,128,.25); border-radius: 12px; overflow-wrap: anywhere;}
</style>""")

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
  let called = 0;
  const bar = parentElement.querySelector('#bar');
  const gtext = parentElement.querySelector('#gtext');
  parentElement.querySelector('#ghost').hidden = !data.ghost;
  bar.style.width = '0';
  gtext.textContent = data.ghost ? 'Ghost to beat: ' + data.ghost.toFixed(2) : '';
  const stepHint = () => say(steps.length
    ? 'Tap when ' + steps[marks.length] + ' is done' : 'Any key or tap to stop');
  if (data.theme) { pad.style.background = data.theme[0]; pad.style.color = data.theme[1]; }
  if (data.font) clock.style.fontFamily = data.font;
  const idleHint = () => say(data.inspection
    ? 'Press space / tap to start inspection' : 'Hold space / finger, release to start');
  const colour = (c) => { clock.style.color = c || ''; };
  idleHint();

  function tick() {
    const now = performance.now();
    if (state === 'running') {
      const run = (now - t0) / 1000;
      clock.textContent = data.hide ? 'solving' : run.toFixed(2);
      if (data.ghost) {
        bar.style.width = Math.min(100, 100 * run / data.ghost) + '%';
        if (run > data.ghost) gtext.textContent = 'The ghost has finished!';
      }
    }
    else if (inspect0) {
      const e = (now - inspect0) / 1000;
      if (data.voice && window.speechSynthesis) {
        for (const mark of [8, 12]) if (e >= mark && called < mark) {
          called = mark;
          speechSynthesis.speak(new SpeechSynthesisUtterance(mark + ' seconds'));
        }
      }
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
      inspect0 = performance.now(); wait = true; called = 0;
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

    _timer(data={"id": solve_id, "inspection": inspection, "steps": list(steps), "ghost": ghost,
                "theme": THEMES.get(load_equipped("theme")),
                "font": FONTS.get(load_equipped("font")),
                "hide": ss.get("opt_hide", False), "voice": ss.get("opt_voice", False)}, key=full_key, on_solve_change=fire)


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


def award(name, amount, why):
    """Give tokens to any player."""
    with shared()["lock"]:
        data = load_all()
        who = data["players"].get(name)
        if who is None:
            who = data["players"][name] = new_player()
        who["tokens"] = who.get("tokens", 0) + amount
        who["ledger"] = (who.get("ledger", []) + [[time.time(), amount, why]])[-30:]
        tmp = DATA.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(DATA)
    if name == ss.get("player"):
        db.update(who)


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
def hash_password(password, salt=None):
    """Only a salted hash is saved, never the password itself."""
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000)
    return f"{salt}:{digest.hex()}"


def password_ok(password, saved):
    return secrets.compare_digest(hash_password(password, saved.split(":")[0]), saved)


def sign_in(name):
    ss.player = st.query_params["player"] = name
    st.rerun()


player = ss.get("player")
if not player:
    everyone = load_all()["players"]
    linked = clean_name(st.query_params.get("player", ""))
    if linked and not everyone.get(linked, {}).get("pw"):
        player = linked                # no password set, so the link is enough
if not player:
    st.title("🧊 Who's cubing?")
    names = list(everyone)
    pick = st.selectbox("Existing player", names, key="pick",
                        index=names.index(linked) if linked in names else None) if names else None
    typed = st.text_input("Or type a new name", max_chars=20)
    password = st.text_input("Password (leave empty if you don't want one)", type="password")
    if st.button("Start", type="primary"):
        chosen = clean_name(typed) or pick
        if not chosen:
            st.warning("Pick or type a name.")
        elif chosen in everyone and everyone[chosen].get("pw"):
            if password_ok(password, everyone[chosen]["pw"]):
                sign_in(chosen)
            time.sleep(1)              # slows down guessing
            st.error("Wrong password, or that name is already taken.")
        else:
            if chosen not in everyone and password:
                with shared()["lock"]:
                    data = load_all()
                    data["players"].setdefault(chosen, {**new_player(), "pw": hash_password(password)})
                    tmp = DATA.with_suffix(".tmp")
                    tmp.write_text(json.dumps(data))
                    tmp.replace(DATA)
            sign_in(chosen)
    st.stop()
ss.player = st.query_params["player"] = player
db = load_all()["players"].get(player, new_player())


STEPS = ["Cross", "F2L", "OLL", "PLL"]


def record(result, event, scr, mode, session, ghost=None):
    solve = {"time": result["time"], "penalty": result["penalty"], "event": event,
             "scramble": scr, "mode": mode, "session": session, "ts": time.time()}
    if result.get("splits"):
        solve["splits"] = result["splits"]
        solve["steps"] = result.get("steps", STEPS)
    if ghost:
        gap = ghost - value(solve)
        solve["beat_ghost"] = gap > 0
        ss.ghost_msg = (gap > 0, "The ghost wins this one." if math.isinf(gap) else
                        f"You beat the ghost by {gap:.2f}s!" if gap > 0 else
                        f"The ghost won by {-gap:.2f}s.")
    previous = [value(s) for s in db["solves"] if s["event"] == event and timed(s)]
    old_ao5 = best_average(previous, 5)
    change(lambda d: d["solves"].append(solve))
    if mode == "manual":
        return
    earned = []
    if previous and value(solve) < min(previous):
        ss.party = f"New {event} personal best: {fmt(value(solve))}"
        earned.append((5, f"New {event} best single"))
    new_ao5 = best_average(previous + [value(solve)], 5)
    if old_ao5 is not None and new_ao5 < old_ao5:
        earned.append((10, f"New {event} best ao5"))
    today = dt.date.today().isoformat()
    if streak() >= 2 and db.get("streak_paid") != today:
        change(lambda d: d.update(streak_paid=today))
        earned.append((2 * min(streak(), 7), f"{streak()}-day streak"))
    if solve.get("beat_ghost") and ss.get("ghost_rival"):
        key = f"{today} {ss.ghost_rival}"
        if key not in db.get("ghosts_paid", []):
            change(lambda d: d.update(ghosts_paid=(d.get("ghosts_paid", []) + [key])[-50:]))
            earned.append((10, f"Beat {ss.ghost_rival}'s ghost"))
    for amount, why in earned:
        award(player, amount, why)
        st.toast(f"+{amount} tokens: {why}", icon="🪙")
    if earned:
        ss.cheer = True
    ss.n += 1
    ss.pop("scr", None)


# ---------- game layer ----------
def timed(s):
    """True for solves done on this app's timer (not typed in or imported)."""
    return s["mode"] not in ("manual", "import")


def xp_for(s):
    if s["mode"] == "manual":
        return 0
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
        if not timed(s):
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
        ("🏁 1,000 solves", len(solves) >= 1000),
        ("🌙 Night owl", any(dt.datetime.fromtimestamp(s["ts"]).hour < 5 for s in solves)),
        ("🌅 Early bird", any(5 <= dt.datetime.fromtimestamp(s["ts"]).hour < 7 for s in solves)),
        ("🎲 Explorer", len({s["event"] for s in solves}) >= 5),
        ("🔥 30-day streak", streak() >= 30),
        ("📚 100 drills", len(db.get("training", [])) >= 100),
        ("🏟️ Competitor", bool(db.get("comps"))),
        ("🧩 Big cuber", any(s["event"] in ("5x5", "6x6", "7x7") for s in solves)),
    ]


PET_FAMILIES = {
    "Cat family": ["🧶 Yarn", "🐱 Kitten", "🐈 Cat", "🐅 Tiger", "🦁 Lion"],
    "Space crew": ["🪨 Rock", "🛰️ Satellite", "🚀 Rocket", "🛸 Saucer", "🌌 Galaxy"],
    "Sea life": ["🐚 Shell", "🐠 Fish", "🐢 Turtle", "🐬 Dolphin", "🐋 Whale"]}

with st.sidebar:
    st.title("🧊 CubeArena")
    title = db.get("equipped", {}).get("title")
    avatar = db.get("equipped", {}).get("avatar", "")
    st.markdown(f"{avatar} **{player}** · 🪙 {db.get('tokens', 0)}" + (f"  \n*{title}*" if title else ""))
    menu = {
        "Play": ["Timer", "Race", "Virtual cube", "Competition", "Bot battle", "Daily challenge"],
        "Practise": ["Trainers", "Lessons", "Library", "Replay", "Drills", "TPS calculator", "Solvers", "Coach"],
        "Progress": ["Stats", "Sessions", "Profile", "Friends", "Goals", "Leaderboard", "Activity", "Trophies & data"],
        "Extras": ["Shop", "Patterns", "Mosaic", "Alg tools", "Add events"],
    }
    section = st.selectbox("Section", list(menu), label_visibility="collapsed")
    page = st.radio("Mode", menu[section], key=f"mode_{section}", label_visibility="collapsed")
    st.divider()
    own = custom_events()
    events_in = {g: [key for key, _, _ in items] for g, items in BUILT_IN.items()}
    if own:
        events_in["My events"] = list(own)

    # Each session remembers its own event, as in csTimer.
    session = st.number_input("Session", 1, 15, key="session")
    if str(session) in db.get("session_names", {}):
        st.caption(db["session_names"][str(session)])
    saved = db.get("session_events", {}).get(str(session))
    if ss.get("shown_session") != session:
        ss.shown_session = session
        used = [x["event"] for x in db["solves"] if x["session"] == session]
        wanted = saved or (used[-1] if used else "3x3")
        home = next((g for g in events_in if wanted in events_in[g]), "WCA")
        ss.group = home
        ss[f"event_{home}"] = wanted if wanted in events_in[home] else "3x3"
    if ss.get("group") not in events_in:
        ss.group = "WCA"
    group = st.selectbox("Category", list(events_in), key="group")
    ss.setdefault(f"event_{group}", events_in[group][0])
    if ss[f"event_{group}"] not in events_in[group]:
        ss[f"event_{group}"] = events_in[group][0]
    event = st.selectbox("Event", events_in[group], key=f"event_{group}")
    if event != saved:
        change(lambda d: d.setdefault("session_events", {}).update({str(session): event}))
    with st.expander("Timer settings"):
        inspection = st.toggle("15s inspection", value=False)
        st.toggle("Hide time while solving", key="opt_hide")
        st.toggle("Say 8 and 12 seconds in inspection", key="opt_voice")

    st.divider()
    xp = sum(map(xp_for, db["solves"])) + quest_xp()
    level = int((xp / 50) ** 0.5) + 1
    low, high = 50 * (level - 1) ** 2, 50 * level ** 2
    default_pet = ["🥚 Egg", "🐣 Hatchling", "🐥 Chick", "🦉 Owl", "🐉 Dragon"]
    pets = PET_FAMILIES.get(db.get("equipped", {}).get("pet"), default_pet)
    mood = "is fired up" if streak() >= 3 else "is happy" if streak() else "misses you"
    st.progress((xp - low) / (high - low), text=f"Level {level} · {xp} XP")
    st.caption(f"{pets[min((level - 1) // 3, 4)]} {mood}")
    done = sum(map(timed, db["solves"]))
    elo = f"Elo {db['elo']}" if done >= 25 else f"Do 25 solves to see your Elo ({done}/25)"
    finished = sum(value_ >= goal for value_, (_, goal, _) in zip(this_week(), QUESTS))
    st.caption(f"🔥 {streak()}-day streak · Quests {finished}/{len(QUESTS)}  \n{elo}")

    with st.expander("Account"):
        if st.button("Switch player"):
            st.query_params.clear()
            ss.clear()
            st.rerun()
        with st.form("password_form", clear_on_submit=True, border=False):
            st.markdown("**Change password**" if db.get("pw") else "**Set a password**")
            current = st.text_input("Current password", type="password") if db.get("pw") else ""
            fresh = st.text_input("New password", type="password")
            again = st.text_input("New password again", type="password")
            if st.form_submit_button("Save password"):
                if db.get("pw") and not password_ok(current, db["pw"]):
                    st.error("Current password is wrong.")
                elif len(fresh) < 4 or fresh != again:
                    st.error("Use at least 4 characters, typed the same twice.")
                else:
                    change(lambda d: d.update(pw=hash_password(fresh)))
                    st.success("Password saved.")

if "party" in ss:
    st.snow() if db.get("equipped", {}).get("party") == "Snowfall" else st.balloons()
    st.success(ss.pop("party"))


def parse_time(text):
    """'12.34' or '1:05.20' -> seconds; None if it isn't a sensible time."""
    match = re.fullmatch(r"(?:(\d{1,3}):(?=[0-5]\d(?:\D|$)))?(\d{1,4}(?:[.,]\d{1,3})?)", text.strip())
    if not match:
        return None
    seconds = int(match[1] or 0) * 60 + float(match[2].replace(",", "."))
    return round(seconds, 3) if seconds > 0 else None


def mine():
    return [s for s in db["solves"] if s["event"] == event and s["session"] == session]


def stat_row():
    times = [value(s) for s in mine()]
    finite = [t for t in times if not math.isinf(t)]
    mo3 = sum(times[-3:]) / 3 if len(times) >= 3 else None
    items = [("Solves", len(times)), ("Best", fmt(min(finite, default=None))), ("mo3", fmt(mo3)),
             ("ao5", fmt(average(times, 5))), ("ao12", fmt(average(times, 12))),
             ("ao100", fmt(average(times, 100)))]
    with st.container(horizontal=True):
        for label, val in items:
            st.metric(label, val, border=True)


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
        st.html(f"<div class='scramble'>{html.escape(scr)}</div>")
    image = picture(ev, scr)
    if image:
        with st.expander("Scramble preview"):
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
        best = min(times(list(filter(timed, other["solves"]))), default=math.inf)
        if name != player and best < math.inf:
            options[f"{name}'s best"] = best
    choice = st.selectbox("Ghost race", list(options), key="ghost_choice") if len(options) > 1 else "Off"
    ss.ghost_rival = choice[:-7] if choice.endswith("'s best") else None
    return options.get(choice)


def split_averages():
    """Average seconds per step over solves that have splits."""
    rows = [s["splits"] for s in mine() if len(s.get("splits", [])) == 4 and s.get("steps", STEPS) == STEPS and s["penalty"] != "DNF"]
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
    """Score the finished solve and deal a new scramble. Call with the lock held."""
    times = room["times"]
    contested = len(times) >= 2
    finished = {p: t for p, t in times.items() if not math.isinf(t)}
    if finished:
        fastest = min(finished.values())
        for p, t in finished.items():
            if t == fastest and p in room["wins"]:
                room["wins"][p] += 1
                if contested:
                    award(p, 5, "Won a race solve")
    room["last"] = dict(times)
    if room.get("rounds"):
        heat = room["heat"]
        length = max((len(v) for v in heat.values()), default=0)
        for p in room["wins"]:          # late joiners get DNFs for missed solves
            row = heat.setdefault(p, [math.inf] * length)
            row.append(times.get(p, math.inf))
        if length + 1 == 5:
            results = {p: average(heat[p], 5) for p in room["wins"]}
            for p, result in results.items():
                if not math.isinf(result):
                    beaten = sum(other > result for q, other in results.items() if q != p)
                    room["points"][p] = room["points"].get(p, 0) + beaten
            room["history"].append(results)
            room["heat"] = {}
            if len(room["history"]) == room["rounds"] and len(room["wins"]) >= 2:
                top = max(room["points"].values(), default=0)
                room["champions"] = [p for p, v in room["points"].items() if v == top and top > 0]
                for p in room["champions"]:
                    award(p, 50, "Won a tournament")
    room.update(times={}, round=room["round"] + 1, scr=new_scramble(room["event"]))


def tournament_table(room):
    done = len(room["history"])
    over = done >= room["rounds"]
    st.subheader("Final standings" if over else
                 f"Tournament: round {done + 1} of {room['rounds']}, solve "
                 f"{max((len(v) for v in room['heat'].values()), default=0) + 1} of 5")
    rows = []
    for p in sorted(room["wins"], key=lambda p: -room["points"].get(p, 0)):
        row = {"player": p, "points": room["points"].get(p, 0)}
        for i, results in enumerate(room["history"], 1):
            row[f"round {i} ao5"] = fmt(results[p]) if p in results else "-"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    if over:
        winners = " and ".join(room.get("champions", [])) or "Nobody"
        st.success(f"🏆 {winners} won the tournament!")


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
            rows.append({"player": p, "wins": wins, "this solve": now, "last solve": last})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    if room.get("rounds"):
        tournament_table(room)
        if len(room["history"]) >= room["rounds"]:
            if st.button("Start a new tournament"):
                with shared()["lock"]:
                    room.update(history=[], points={}, heat={}, champions=[], times={},
                                round=room["round"] + 1)
                st.rerun(scope="app")
            return
    label = "Next solve" if everyone else "End round now (missing players get no time)"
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
        style = st.radio("Format", ["Single solves", "Tournament (rounds of 5)"], horizontal=True)
        rounds = st.number_input("Rounds", 1, 5, 3) if style.startswith("Tournament") else 0
        if st.button("Create or join", type="primary") and code:
            with shared()["lock"]:
                room = rooms.setdefault(code, {"event": event, "scr": new_scramble(event),
                                               "round": 1, "times": {}, "last": {}, "wins": {},
                                               "rounds": int(rounds), "heat": {}, "points": {},
                                               "history": []})
                room["wins"].setdefault(player, 0)
            ss.room = code
            st.rerun()
        return
    room = rooms[code]
    with shared()["lock"]:
        room["wins"].setdefault(player, 0)
        number, scr, ev = room["round"], room["scr"], room["event"]
        submitted = player in room["times"]
    st.header(f"Room {code} · {ev} · solve {number}")

    def submit(r):
        with shared()["lock"]:
            if room["round"] == number:
                room["times"].setdefault(player, value(r))
        record(r, ev, scr, "race", session)

    if room.get("rounds") and len(room["history"]) >= room["rounds"]:
        scoreboard(code, number)
        if st.button("Leave room"):
            ss.pop("room")
            with shared()["lock"]:
                room["wins"].pop(player, None)
                if not room["wins"]:
                    rooms.pop(code, None)
            st.rerun()
        return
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
        presets = {"OLL": {"All cases": [], "2-look: corner step": [str(i) for i in range(21, 28)]},
                   "PLL": {"All cases": [], "2-look set": ["T", "Y", "Ua", "Ub", "H", "Z"]}}
        if step in presets:
            preset = st.selectbox("Beginner sets", list(presets[step]), key=f"preset_{step}")
            pool = presets[step][preset] or pool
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
            st.code(my_alg(step, case))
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


# ---------- shop, sounds and replay ----------
THEMES = {"Neon": ["#0b0b1a", "#39ff88"], "Ocean": ["#06324f", "#bfefff"],
          "Sunset": ["#4a1942", "#ffb36b"], "Gold": ["#1f1a0a", "#ffd700"],
          "Forest": ["#12261a", "#b7f0a8"], "Candy": ["#ffe3f1", "#a3135c"],
          "Lava": ["#2b0a05", "#ff7a3d"], "Ice": ["#e8f7ff", "#0b4f7a"],
          "Galaxy": ["#140b2e", "#d5b8ff"]}
SOUNDS = {"Chime": [660, 880], "Arcade": [330, 440, 550, 880], "Fanfare": [523, 523, 523, 784, 1047],
          "Level up": [392, 523, 659, 784, 1047], "Bell": [1319, 1047], "Power down": [784, 587, 392]}
FONTS = {"Serif": "Georgia, serif", "Rounded": "'Trebuchet MS', sans-serif",
         "Typewriter": "'Courier New', monospace", "Poster": "Impact, 'Arial Black', sans-serif"}
CUBES = {
    "Pastel cube": dict(zip("URFDLB", ["#ffffff", "#ff9aa2", "#b5ead7", "#fff1a8", "#ffc89a", "#a7c7ff"])),
    "Neon cube": dict(zip("URFDLB", ["#f5f5f5", "#ff1f5a", "#00f07c", "#f7ff00", "#ff8a00", "#00b3ff"])),
    "Purple cube": dict(zip("URFDLB", ["#f8f8f8", "#e03131", "#2f9e44", "#ffd43b", "#ae3ec9", "#1c6dd0"])),
}
AVATARS = {"🦊": 30, "🐼": 30, "🐯": 50, "🤖": 60, "👽": 60, "🧙": 80, "🦄": 100, "👑": 250}
TITLES = {"Speedster": 60, "Algorithm Wizard": 120, "Cube Legend": 300, "Cross Master": 80,
          "F2L Ninja": 90, "Night Cuber": 50, "Lucky Skipper": 70, "Grandmaster": 500}
CELEBRATIONS = {"Snowfall": 80}           # replaces balloons
PRICES = {"theme": {"Neon": 40, "Ocean": 40, "Sunset": 80, "Gold": 200, "Forest": 50, "Candy": 60,
                    "Lava": 90, "Ice": 70, "Galaxy": 150},
          "sound": {"Chime": 20, "Arcade": 60, "Fanfare": 100, "Level up": 80, "Bell": 30,
                    "Power down": 40},
          "font": {"Serif": 30, "Rounded": 30, "Typewriter": 40, "Poster": 60},
          "cube": {"Pastel cube": 70, "Neon cube": 90, "Purple cube": 50},
          "avatar": AVATARS, "pet": {"Cat family": 100, "Space crew": 120, "Sea life": 100},
          "party": CELEBRATIONS, "title": TITLES}

_sound = st.components.v2.component(
    "victory_sound", html="<span></span>",
    js="""
export default function ({ data, parentElement }) {
  if (parentElement.played === data.id) return;
  parentElement.played = data.id;
  const audio = new (window.AudioContext || window.webkitAudioContext)();
  audio.resume();
  data.notes.forEach((freq, i) => {
    const osc = audio.createOscillator(), gain = audio.createGain();
    const at = audio.currentTime + i * 0.13;
    osc.type = 'triangle'; osc.frequency.value = freq;
    gain.gain.setValueAtTime(0.15, at);
    gain.gain.exponentialRampToValueAtTime(0.001, at + 0.25);
    osc.connect(gain).connect(audio.destination);
    osc.start(at); osc.stop(at + 0.26);
  });
  setTimeout(() => audio.close(), 1500);
}
""")

_replay = st.components.v2.component(
    "replay",
    html='<div id="cube"></div><div id="moves"></div><div id="ctl">'
         '<button id="first">Start</button><button id="back">Back</button>'
         '<button id="play">Play</button><button id="next">Next</button>'
         '<label>Speed <input id="speed" type="range" min="1" max="8" value="3"></label></div>',
    css="""
#cube svg{max-width:100%;height:auto}
#moves,#ctl{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px;color:var(--st-text-color)}
#moves span{font:15px monospace;padding:2px 5px;border-radius:4px}
#moves span.on{background:#7048e8;color:white}
button{padding:6px 14px;cursor:pointer}
""",
    js="""
export default function ({ data, parentElement }) {
  const q = (id) => parentElement.querySelector('#' + id);
  let i = 0, timer = 0;
  q('moves').replaceChildren(...data.moves.map((m) => {
    const tag = document.createElement('span'); tag.textContent = m; return tag;
  }));
  const show = () => {
    q('cube').innerHTML = data.frames[i];
    [...q('moves').children].forEach((tag, k) => tag.classList.toggle('on', k === i - 1));
  };
  const stop = () => { clearInterval(timer); timer = 0; q('play').textContent = 'Play'; };
  const go = (k) => { i = Math.max(0, Math.min(data.moves.length, k)); show(); };
  q('first').onclick = () => { stop(); go(0); };
  q('back').onclick = () => { stop(); go(i - 1); };
  q('next').onclick = () => { stop(); go(i + 1); };
  q('play').onclick = () => {
    if (timer) return stop();
    if (i >= data.moves.length) go(0);
    q('play').textContent = 'Pause';
    timer = setInterval(() => { go(i + 1); if (i >= data.moves.length) stop(); },
                        1000 / Number(q('speed').value));
  };
  show();
  return stop;
}
""")


def load_equipped(kind):
    return db.get("equipped", {}).get(kind)


def play_sound(name):
    if name in SOUNDS:
        _sound(data={"notes": SOUNDS[name], "id": time.time()}, key="victory_sound")


def parse_alg(text):
    """Return a clean move string, or None if something isn't a cube move."""
    moves = []
    for token in text.replace("(", " ").replace(")", " ").replace("\u2019", "'").split():
        token = token.replace("2'", "2")
        if not re.fullmatch(r"([URFDLB]w?|[urfdlbMESxyz])(2|')?", token):
            return None
        moves.append(token)
    return " ".join(moves)


def solves_case(step, case, alg):
    """Does `alg` really solve this case (turning the top layer first is allowed)?"""
    standard = {"F2L": f2l_algs(), "OLL": OLL, "PLL": PLL}[step][case]
    solved = apply(3, "")
    lower = [i for i in range(54) if i // 9 == 3 or (i // 9 != 0 and i % 9 >= 3)]
    start = apply(3, inverse(standard))
    for before in ("", "U", "U2", "U'"):
        for after in ("", "y", "y'", "y2"):
            end = apply(3, f"{before} {alg} {after}", start)
            if step == "PLL":
                if any(apply(3, turn, end) == solved for turn in ("", "U", "U2", "U'")):
                    return True
            elif all(end[i] == solved[i] for i in lower) and (step == "F2L" or end[:9] == solved[:9]):
                return True
    return False


def my_alg(step, case):
    standard = {"F2L": f2l_algs, "OLL": lambda: OLL, "PLL": lambda: PLL}[step]()[case]
    return db.get("algs", {}).get(f"{step} {case}", standard)


def show_replay(n, setup, alg, colors, key):
    state = apply(n, setup)
    frames = [net_svg(n, state, 360, colors or COLORS)]
    for move in alg.split():
        state = apply(n, move, state)
        frames.append(net_svg(n, state, 360, colors or COLORS))
    _replay(data={"moves": alg.split(), "frames": frames}, key=key)


def replay_page():
    st.header("Solve replay")
    source = st.radio("Play", ["A scramble of mine", "A case solution", "Any moves"], horizontal=True)
    if source == "A scramble of mine":
        mine_cubes = [x for x in db["solves"] if x["event"] in EVENTS and x["scramble"]][-30:][::-1]
        if not mine_cubes:
            st.info("Do a cube solve first.")
            return
        pick = st.selectbox("Solve", range(len(mine_cubes)), format_func=lambda i:
                            f"{mine_cubes[i]['event']} · {fmt(value(mine_cubes[i]))}")
        solve = mine_cubes[pick]
        alg = parse_alg(solve["scramble"])
        if alg is None:
            st.warning("This scramble uses notation the replay can't play.")
            return
        st.caption("This plays the scramble. The app doesn't see the moves you made while solving.")
        show_replay(EVENTS[solve["event"]][0], "", alg, None, f"rp_{solve['ts']}")
    elif source == "A case solution":
        step = st.radio("Step", ["F2L", "OLL", "PLL"], horizontal=True)
        cases = {"F2L": f2l_algs, "OLL": lambda: OLL, "PLL": lambda: PLL}[step]()
        case = st.selectbox("Case", list(cases), format_func=lambda c: case_label(step, c))
        alg = my_alg(step, case)
        setup = inverse(alg)
        st.code(alg)
        show_replay(3, setup, alg, TRAIN_COLORS, f"rp_{step}_{case}_{alg}")
    else:
        alg = parse_alg(st.text_input("Moves", "R U R' U'"))
        if not alg:
            st.warning("Use moves like R U' F2 Rw M x.")
        else:
            show_replay(3, "", " ".join(alg.split()[:200]), TRAIN_COLORS, f"rp_{alg}")


def library_page():
    st.header("Algorithm library")
    step = st.radio("Set", ["OLL", "PLL", "F2L"], horizontal=True)
    cases = {"F2L": f2l_algs, "OLL": lambda: OLL, "PLL": lambda: PLL}[step]()
    status = db.get("status", {})
    learned = sum(status.get(f"{step} {c}") == "Learned" for c in cases)
    st.progress(learned / len(cases), text=f"{learned} of {len(cases)} learned")
    show = st.radio("Show", ["All", "New", "Learning", "Learned"], horizontal=True)
    listed = [c for c in cases if show == "All" or status.get(f"{step} {c}", "New") == show]
    if not listed:
        st.info("Nothing here yet.")
        return
    case = st.selectbox("Case", listed, format_func=lambda c: case_label(step, c))
    key = f"{step} {case}"
    alg = my_alg(step, case)
    st.image(net_svg(3, apply(3, inverse(cases[case])), 340, TRAIN_COLORS))
    st.code(alg)
    now = status.get(key, "New")
    choice = st.radio("Progress", ["New", "Learning", "Learned"], horizontal=True,
                      index=["New", "Learning", "Learned"].index(now), key=f"st_{key}")
    if choice != now:
        change(lambda d: d.setdefault("status", {}).update({key: choice}))
        st.rerun()
    typed = st.text_input("Use my own algorithm instead", key=f"alg_{key}")
    if st.button("Save my algorithm"):
        own = parse_alg(typed)
        if own and solves_case(step, case, own):
            change(lambda d: d.setdefault("algs", {}).update({key: own}))
            st.rerun()
        st.error("That doesn't solve this case. Check the moves.")
    if key in db.get("algs", {}) and st.button("Go back to the standard algorithm"):
        change(lambda d: d["algs"].pop(key, None))
        st.rerun()


# title, explanation, moves to show
LESSONS = [
    ("1. White cross", "Hold white on the bottom. First put the four white edges around the yellow "
     "centre (a 'daisy'). Then match each edge's side colour to its centre and turn that face twice.",
     "F2"),
    ("2. White corners", "Put a white corner above its slot, at front-right. Repeat these moves until "
     "it drops in with white facing down.", "R U R' U'"),
    ("3. Middle layer", "Find a top edge with no yellow. Match its front colour to the centre. If it "
     "belongs on the right, do these moves. For the left, use: U' L' U L U F U' F'",
     "U R U' R' U' F' U F"),
    ("4. Yellow cross", "Make a yellow cross on top. Hold a line flat, or an L in the back-left, and "
     "do these moves. With only a dot, do them, then look again.", "F R U R' U' F'"),
    ("5. Line up the yellow edges", "Turn the top until two edges match their centres. Hold them at "
     "the back and right (or front and back), then do these moves. Repeat if needed.",
     "R U R' U R U2 R' U"),
    ("6. Place the yellow corners", "Find a corner already in its right place and hold it at "
     "front-right-top. Do these moves until all four are in place. With none, do them once first.",
     "U R U' L' U R' U' L"),
    ("7. Twist the last corners", "With an unsolved corner at front-right-top, repeat these moves "
     "until yellow faces up. Turn only the TOP to bring the next one. The cube looks broken "
     "until the last corner is done.", "R' D' R D"),
]


def lessons_page():
    st.header("Learn to solve")
    st.caption("Beginner method. Yellow on top, white on the bottom, green in front to start.")
    number = st.selectbox("Lesson", range(len(LESSONS)), format_func=lambda i: LESSONS[i][0])
    title, text, alg = LESSONS[number]
    st.subheader(title)
    st.write(text)
    st.code(alg)
    st.caption("Watch what the moves do:")
    show_replay(3, "", alg, TRAIN_COLORS, f"lesson_{number}")


def goal_value(event, kind):
    times = [value(x) for x in db["solves"] if x["event"] == event and timed(x)]
    best = min(times, default=math.inf) if kind == "single" else best_average(times, int(kind[2:]))
    return None if best is None or math.isinf(best) else best


def goals_page():
    st.header("Goals")
    st.caption(f"Set a target for {event} (change the event in the sidebar). Reaching it pays 30 tokens.")
    a, b, c = st.columns(3)
    kind = a.selectbox("Measure", ["single", "ao5", "ao12"], index=1)
    current = goal_value(event, kind)
    target = b.number_input("Beat (seconds)", 0.5, 3600.0, 30.0)
    due = c.date_input("By", dt.date.today() + dt.timedelta(60), min_value=dt.date.today())
    if st.button("Add goal", type="primary"):
        if current is not None and current < target:
            st.warning(f"You've already done that: your best is {fmt(current)}.")
        else:
            goal = {"id": time.time(), "event": event, "kind": kind, "target": target,
                    "due": due.isoformat(), "start": current, "done": None}
            change(lambda d: d.setdefault("goals", []).append(goal))
    for goal in db.get("goals", []):
        best = goal_value(goal["event"], goal["kind"])
        late = dt.date.today().isoformat() > goal["due"]
        if not goal["done"] and not late and best is not None and best < goal["target"]:
            goal["done"] = dt.date.today().isoformat()
            change(lambda d: [g.update(done=goal["done"]) for g in d["goals"] if g["id"] == goal["id"]])
            award(player, 30, "Reached a goal")
            st.balloons()
        start = goal["start"] or best
        if goal["done"]:
            share, note = 1.0, f"done on {goal['done']}"
        else:
            share = 0.0
            if best is not None and start and start > goal["target"]:
                share = max(0.0, min(0.99, (start - best) / (start - goal["target"])))
            note = f"best so far {fmt(best)}" + (" · past the date" if late else f" · by {goal['due']}")
        left, right = st.columns([5, 1])
        left.progress(share, text=f"{goal['event']} {goal['kind']} under {fmt(goal['target'])}: {note}")
        right.button("Remove", key=f"goal_{goal['id']}", on_click=change, args=(
            lambda d, i=goal["id"]: d.update(goals=[g for g in d["goals"] if g["id"] != i]),))


def buy(kind, name, price):
    with shared()["lock"]:
        fresh = load_all()["players"].get(player, new_player())
        owned = fresh.get("owned", [])
        if f"{kind}:{name}" in owned or fresh.get("tokens", 0) < price:
            return
        award(player, -price, f"Bought {name}")
        change(lambda d: d.update(owned=owned + [f"{kind}:{name}"],
                                  equipped={**d.get("equipped", {}), kind: name}))


def equip(kind, name):
    change(lambda d: d.update(equipped={**d.get("equipped", {}), kind: name}))


def shop_page():
    st.header("Token shop")
    st.metric("Your tokens", f"{db.get('tokens', 0)} 🪙")
    st.caption("Earn tokens: win a race solve (5), win a tournament (50), beat a bot (10) or a "
               "friend's ghost (10, once a day each), new best single (5) or ao5 (10), reach a goal "
               "(30), and keep a streak of 2+ days (up to 14 a day).")
    headings = {"theme": "Timer themes", "font": "Timer fonts", "sound": "Victory sounds",
                "cube": "Virtual cube colours", "avatar": "Avatars", "pet": "Pet families",
                "party": "Celebrations", "title": "Titles"}
    for tab, (kind, heading) in zip(st.tabs(list(headings.values())), headings.items()):
        for name, price in PRICES[kind].items():
            left, middle, right = tab.columns([3, 2, 2])
            left.write(name)
            if kind == "font":
                left.markdown(f"<span style='font:700 24px {FONTS[name]}'>12.34</span>",
                              unsafe_allow_html=True)
            if kind == "cube":
                left.markdown("".join(f"<span style='display:inline-block;width:18px;height:18px;"
                                      f"border:1px solid #555;background:{c}'></span>"
                                      for c in CUBES[name].values()), unsafe_allow_html=True)
            if kind == "pet":
                left.write(" ".join(stage.split()[0] for stage in PET_FAMILIES[name]))
            if kind == "theme":
                bg, fg = THEMES[name]
                left.markdown(f"<div style='background:{bg};color:{fg};padding:4px 10px;border-radius:6px;"
                              f"width:90px;font-family:monospace'>12.34</div>", unsafe_allow_html=True)
            if kind == "sound" and middle.button("Listen", key=f"hear_{name}"):
                play_sound(name)
            if f"{kind}:{name}" not in db.get("owned", []):
                right.button(f"Buy · {price} 🪙", key=f"buy_{name}", on_click=buy,
                             args=(kind, name, price), disabled=db.get("tokens", 0) < price)
            elif load_equipped(kind) == name:
                right.button("Stop using", key=f"off_{name}", on_click=equip, args=(kind, None))
            else:
                right.button("Use", key=f"use_{name}", on_click=equip, args=(kind, name))
    if db.get("ledger"):
        st.subheader("Recent")
        for when, amount, why in reversed(db["ledger"][-10:]):
            st.write(f"{amount:+} 🪙 · {why} · {dt.date.fromtimestamp(when)}")


# ---------- competition, boards and extras ----------
def competition_page():
    st.header(f"Competition: {event}")
    st.caption("Five solves with 15s inspection. Best and worst are dropped. No retries.")
    comp = ss.get("comp")
    if not comp or comp["event"] != event:
        if st.button("Start a round", type="primary"):
            ss.comp = {"event": event, "times": [], "scr": new_scramble(event)}
            st.rerun()
    else:
        for i, t in enumerate(comp["times"], 1):
            st.write(f"Solve {i}: **{fmt(t)}**")
        if len(comp["times"]) < 5:
            st.subheader(f"Solve {len(comp['times']) + 1} of 5")
            show_scramble(event, comp["scr"])

            def submit(r):
                record(r, event, comp["scr"], "comp", session)
                comp["times"].append(value(r))
                comp["scr"] = new_scramble(comp["event"])
                if len(comp["times"]) == 5:
                    result = average(comp["times"], 5)
                    entry = {"event": comp["event"], "ts": time.time(), "best": min(comp["times"]),
                             "ao5": None if math.isinf(result) else result}
                    change(lambda d: d.setdefault("comps", []).append(entry))

            speed_timer("comp", ss.n, True, submit)
        else:
            st.success(f"Official average: {fmt(average(comp['times'], 5))}")
            if st.button("Done"):
                ss.pop("comp")
                st.rerun()
    past = [c for c in db.get("comps", []) if c["event"] == event]
    if past:
        st.subheader("Past rounds")
        st.dataframe(pd.DataFrame([{"date": dt.date.fromtimestamp(c["ts"]).isoformat(),
                                    "average": "DNF" if c["ao5"] is None else fmt(c["ao5"]),
                                    "best": fmt(c["best"])} for c in reversed(past)]), hide_index=True)


def leaderboard_page():
    st.header(f"Leaderboard: {event}")
    rows = []
    for name, data in load_all()["players"].items():
        times = [value(x) for x in data["solves"] if x["event"] == event and timed(x)]
        if times:
            single, five = min(times), best_average(times, 5)
            rows.append((single, {"player": name, "best single": fmt(single), "best ao5": fmt(five),
                                  "solves": len(times)}))
    if not rows:
        st.info("No times for this event yet.")
        return
    table = [{"rank": i, **row} for i, (_, row) in enumerate(sorted(rows, key=lambda r: r[0]), 1)]
    st.dataframe(pd.DataFrame(table), hide_index=True)


def activity_page():
    st.header("Activity")
    counts = {}
    for item in db["solves"] + db.get("training", []):
        if item.get("mode") != "import":
            day = dt.date.fromtimestamp(item["ts"])
            counts[day] = counts.get(day, 0) + 1
    today = dt.date.today()
    start = today - dt.timedelta(today.weekday() + 7 * 25)
    weeks = []
    for week in range(26):
        cells = ""
        for weekday in range(7):
            day = start + dt.timedelta(7 * week + weekday)
            number = counts.get(day, 0)
            shade = "#8882" if not number else f"rgba(47,158,68,{min(1, 0.3 + number / 30):.2f})"
            if day > today:
                shade = "transparent"
            cells += (f"<div title='{day}: {number}' style='width:13px;height:13px;margin:2px;"
                      f"border-radius:3px;background:{shade}'></div>")
        weeks.append(f"<div>{cells}</div>")
    st.markdown(f"<div style='display:flex;overflow-x:auto'>{''.join(weeks)}</div>",
                unsafe_allow_html=True)
    st.caption("Last 26 weeks. Each column is a week, Monday at the top. Darker means more.")
    a, b, c = st.columns(3)
    a.metric("Days active", len(counts))
    b.metric("Busiest day", max(counts.values(), default=0))
    c.metric("Solving time", f"{sum(x['time'] for x in db['solves']) / 60:.0f} min")


DARES = [("Do 10 solves today", "solves", 10), ("Time 8 trainer cases today", "train", 8),
         ("Do 3 solves of 2x2 today", "2x2", 3), ("Do 3 Pyraminx solves today", "Pyraminx", 3),
         ("Do 5 competition solves today", "comp", 5), ("Do 2 finger drills today", "drills", 2)]


def daily_dare():
    today = dt.date.today()
    text, kind, goal = DARES[today.toordinal() % len(DARES)]
    solves = [x for x in db["solves"] if timed(x)
              and dt.date.fromtimestamp(x["ts"]) == today]
    if kind == "solves":
        done = len(solves)
    elif kind in ("train", "drills"):
        key = "training" if kind == "train" else "drills"
        done = sum(dt.date.fromtimestamp(x["ts"]) == today for x in db.get(key, []))
    elif kind == "comp":
        done = sum(x["mode"] == "comp" for x in solves)
    else:
        done = sum(x["event"] == kind for x in solves)
    st.subheader("Today's dare")
    st.progress(min(done / goal, 1.0), text=f"{text}: {min(done, goal)}/{goal} · 15 tokens")
    if db.get("dare_paid") == today.isoformat():
        st.success("Claimed for today.")
    elif done >= goal and st.button("Claim 15 tokens", type="primary"):
        change(lambda d: d.update(dare_paid=today.isoformat()))
        award(player, 15, "Daily dare")
        st.rerun()


def drills_page():
    st.header("Drills")
    kind = st.radio("Drill", ["Finger speed", "Notation quiz", "Metronome"], horizontal=True)
    if kind == "Metronome":
        st.write("Make one turn on each beat, then slowly raise the speed.")
        _metronome(key="metronome")
        return
    if kind == "Notation quiz":
        if "note_quiz" not in ss:
            answer = random.choice(MOVES)
            options = random.sample([m for m in MOVES if m != answer], 3) + [answer]
            random.shuffle(options)
            ss.note_quiz = (answer, options)
        answer, options = ss.note_quiz
        st.write("Which single move was applied to a solved cube? Yellow is on top, green in front.")
        st.image(net_svg(3, apply(3, answer), 340, TRAIN_COLORS))
        score = ss.setdefault("note_score", [0, 0])

        def guess(choice):
            score[0] += choice == answer
            score[1] += 1
            ss.note_said = (choice == answer, f"It was {answer}.")
            ss.pop("note_quiz")

        for col, option in zip(st.columns(4), options):
            col.button(option, key=f"nq_{option}", on_click=guess, args=(option,))
        if "note_said" in ss:
            ok, message = ss.note_said
            (st.success if ok else st.error)(("Correct! " if ok else "Not quite. ") + message)
        st.metric("Score", f"{score[0]} / {score[1]}")
        return
    names = {"Sexy move": "R U R' U'", "Sledgehammer": "R' F R F'", "Sune": "R U R' U R U2 R'",
             "T perm": PLL["T"], "Ua perm": PLL["Ua"]}
    name = st.selectbox("Algorithm", list(names))
    repeats = st.number_input("Times in a row", 1, 20, 3)
    alg = names[name]
    st.code(alg)
    total = len(alg.split()) * int(repeats)
    st.caption(f"Time all {int(repeats)} repeats. That's {total} moves.")

    def finished(r):
        entry = {"name": name, "tps": total / max(r["time"], 0.01), "ts": time.time()}
        change(lambda d: d.setdefault("drills", []).append(entry))
        ss.n += 1

    speed_timer("finger", ss.n, False, finished)
    mine_drills = [x["tps"] for x in db.get("drills", []) if x["name"] == name]
    if mine_drills:
        a, b = st.columns(2)
        a.metric("Last (turns per second)", f"{mine_drills[-1]:.1f}")
        b.metric("Best", f"{max(mine_drills):.1f}")
        st.line_chart(pd.DataFrame({"turns per second": mine_drills}))


PATTERNS = {
    "Checkerboard": "M2 E2 S2",
    "Six dots": "U D' R L' F B' U D'",
    "Four spots": "F2 B2 U D' R2 L2 U D'",
    "Cube in a cube": "F L F U' R U F2 L2 U' L' B D' B' L2 U",
    "Superflip": "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2",
}


def patterns_page():
    st.header("Pattern gallery")
    name = st.selectbox("Pattern", list(PATTERNS))
    st.write("Start from a solved cube and do these moves:")
    st.code(PATTERNS[name])
    st.image(net_svg(3, apply(3, PATTERNS[name]), 340))
    st.caption("Watch it being made:")
    show_replay(3, "", PATTERNS[name], None, f"pattern_{name}")


def mirror(alg):
    """Left-right mirror image of an algorithm."""
    swap = {"R": "L", "L": "R", "r": "l", "l": "r"}
    out = []
    for move in alg.split():
        base = move.rstrip("2'")
        name = swap.get(base[0], base[0]) + base[1:]
        if move.endswith("2"):
            out.append(name + "2")
        elif base in ("M", "x"):          # these turn along the mirrored axis
            out.append(move)
        else:
            out.append(name if move.endswith("'") else name + "'")
    return " ".join(out)


def tools_page():
    st.header("Algorithm tools")
    alg = parse_alg(st.text_input("Algorithm", "R U R' U R U2 R'"))
    if not alg:
        st.warning("Use moves like R U' F2 Rw M x.")
        return
    st.write("**Inverse (undoes it)**")
    st.code(inverse(alg))
    st.write("**Mirror (for the other hand)**")
    st.code(mirror(alg))
    solved = apply(3, "")
    state, order = apply(3, alg), 1
    while state != solved and order < 2000:
        state, order = apply(3, alg, state), order + 1
    a, b = st.columns(2)
    a.metric("Moves", len(alg.split()))
    b.metric("Repeats to get back to solved", order)


def count_turns(alg):
    """Face, wide and slice turns. Whole-cube rotations (x, y, z) don't count."""
    return sum(move[0] not in "xyz" for move in alg.split())


def tps_page():
    st.header("TPS calculator")
    st.caption("TPS means turns per second: the number of moves divided by the time.")
    how = st.radio("Count the moves", ["I'll type the number", "Count them from my moves"],
                   horizontal=True)
    if how == "I'll type the number":
        moves = st.number_input("Moves", 1, 1000, 60)
    else:
        alg = parse_alg(st.text_area("Your solution or algorithm", "R U R' U' R' F R F'"))
        if alg is None:
            st.warning("Use moves like R U' F2 Rw M x, separated by spaces.")
            return
        moves = count_turns(alg)
        st.write(f"**{moves} turns** (rotations not counted)")
    recent = [value(x) for x in db["solves"] if x["event"] == event and not math.isinf(value(x))]
    seconds = st.number_input("Time in seconds", 0.01, 3600.0,
                              float(round(recent[-1], 2)) if recent else 20.0, step=0.5,
                              help="Starts at your last solve in the sidebar's event.")
    tps = moves / seconds
    st.metric("Turns per second", f"{tps:.2f}")
    st.subheader("What if?")
    target = st.slider("Turns per second", 1.0, 15.0, float(min(15, max(1, round(tps + 1, 1)))), 0.1)
    st.write(f"{moves} moves at {target:.1f} TPS takes **{fmt(moves / target)}**.")
    goal = st.number_input("Time you want (seconds)", 0.5, 3600.0, 15.0)
    st.write(f"To do {moves} moves in {fmt(goal)}, you need **{moves / goal:.2f} TPS**.")


def backup_section():
    st.header("Backup and restore")
    keep = {k: v for k, v in db.items() if k != "pw"}
    st.download_button("Download my backup", json.dumps(keep), f"cubearena-{player}.json")
    upload = st.file_uploader("Restore from a backup", type=["json"], key="restore")
    st.caption("Adds missing solves, practice times and goals. Tokens and passwords are not restored.")
    if upload and st.button("Restore"):
        try:
            old = json.loads(upload.getvalue().decode("utf-8"))
            merged = {}
            for key, stamp in (("solves", "ts"), ("training", "ts"), ("goals", "id")):
                items = {x[stamp]: x for x in old.get(key, [])}
                if key == "solves":
                    for x in items.values():       # reject damaged entries
                        value(x), x["event"], x["mode"], x["session"], x["scramble"]
                elif key == "training":
                    for x in items.values():
                        x["step"], x["case"], float(x["time"])
                else:
                    for x in items.values():
                        x["event"], x["kind"], x["target"], x["due"], x["done"], x["start"]
                items.update({x[stamp]: x for x in db.get(key, [])})
                merged[key] = sorted(items.values(), key=lambda x: x[stamp])
        except (ValueError, KeyError, TypeError, AttributeError):
            st.error("That file isn't a CubeArena backup.")
        else:
            change(lambda d: d.update(merged))
            st.success("Restored.")


# ---------- virtual cube ----------
_virtual = st.components.v2.component(
    "virtual_cube",
    html='<div id="pad" tabindex="0"><div id="clock">0.00</div><div id="view"></div>'
         '<div id="hint"></div><div id="keys"></div></div>',
    css="""
#pad{text-align:center;color:var(--st-text-color);outline:none;user-select:none}
#clock{font:700 56px monospace}
#view svg{width:min(360px,100%);height:auto}
#keys{display:flex;flex-wrap:wrap;gap:4px;justify-content:center;margin-top:8px}
#keys button{min-width:48px;padding:8px;cursor:pointer;touch-action:manipulation}
""",
    js="""
export default function ({ data, parentElement, setTriggerValue }) {
  parentElement.stop?.();
  const q = (id) => parentElement.querySelector('#' + id);
  const n = data.n;
  let state = data.state.split(''), t0 = 0, done = false, raf = 0, moves = [];
  const faceOf = (f) => state.slice(f * n * n, (f + 1) * n * n);
  const solved = () => [0,1,2,3,4,5].every((f) => faceOf(f).every((c, _, all) => c === all[0]));
  function draw() {
    const size = 60, cos = Math.cos(Math.PI / 6);
    const point = (x, y, z) => [(x - z) * cos * size, ((x + z) * 0.5 - y) * size];
    const at = {
      0: (r, c) => [[c,n,r],[c+1,n,r],[c+1,n,r+1],[c,n,r+1]],
      2: (r, c) => [[c,n-r,n],[c+1,n-r,n],[c+1,n-r-1,n],[c,n-r-1,n]],
      1: (r, c) => [[n,n-r,n-c],[n,n-r,n-c-1],[n,n-r-1,n-c-1],[n,n-r-1,n-c]],
    };
    let shapes = '';
    for (const f of [0, 2, 1])
      for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
        const pts = at[f](r, c).map((p) => point(...p).join(',')).join(' ');
        shapes += `<polygon points="${pts}" fill="${data.colors[state[f*n*n + r*n + c]]}" ` +
                  'stroke="#111" stroke-width="3" stroke-linejoin="round"/>';
      }
    const w = 2 * n * cos * size, h = 2 * n * size;
    q('view').innerHTML =
      `<svg viewBox="${-w/2-4} ${-n*size-4} ${w+8} ${h+8}">${shapes}</svg>`;
  }
  function tick() {
    q('clock').textContent = ((performance.now() - t0) / 1000).toFixed(2);
    raf = requestAnimationFrame(tick);
  }
  function turn(move) {
    if (done || !data.perms[move]) return;
    const next = [];
    data.perms[move].forEach((to, from) => { next[to] = state[from]; });
    state = next; moves.push(move); draw();
    const rotation = 'xyz'.includes(move[0]);
    if (!t0 && !rotation) { t0 = performance.now(); tick(); }
    if (t0 && solved()) {
      done = true; cancelAnimationFrame(raf);
      const time = Math.floor((performance.now() - t0) / 10) / 100;
      q('clock').textContent = time.toFixed(2);
      q('hint').textContent = 'Solved! Saving...';
      setTriggerValue('solve', { time, moves });
    }
  }
  const typing = (e) => {
    const el = e.composedPath()[0];
    return el.tagName === 'TEXTAREA' ||
      (el.tagName === 'INPUT' && ['text','number','password','search'].includes(el.type));
  };
  const keydown = (e) => {
    if (typing(e) || e.ctrlKey || e.metaKey || e.altKey) return;
    const move = data.keys[e.key.toLowerCase()];
    if (move) { e.preventDefault(); e.stopPropagation(); if (!e.repeat) turn(move); }
  };
  document.addEventListener('keydown', keydown, true);
  q('keys').replaceChildren(...Object.entries(data.keys).map(([key, move]) => {
    const b = document.createElement('button');
    b.textContent = `${move} (${key})`;
    b.onclick = () => turn(move);
    return b;
  }));
  q('hint').textContent = 'Press keys or tap the buttons. The clock starts on your first turn.';
  q('clock').textContent = '0.00';
  draw();
  const stop = () => { cancelAnimationFrame(raf); document.removeEventListener('keydown', keydown, true); };
  parentElement.stop = stop;
  return stop;
}
""")

# the same keys as csTimer's virtual cube
VIRTUAL_KEYS = {"i": "R", "k": "R'", "j": "U", "f": "U'", "h": "F", "g": "F'", "d": "L", "e": "L'",
                "s": "D", "l": "D'", "w": "B", "o": "B'", ";": "y", "a": "y'", "t": "x", "b": "x'",
                "p": "z", "q": "z'"}


def virtual_page():
    st.header("Virtual cube")
    n = 2 if st.radio("Size", ["3x3", "2x2"], horizontal=True) == "2x2" else 3
    name = f"Virtual {n}x{n}"
    if ss.get("v_size") != n or "v_scr" not in ss:
        ss.v_size, ss.v_scr, ss.v_id = n, new_scramble(f"{n}x{n}"), time.time()
    scr, key = ss.v_scr, f"virtual_{ss.v_id}"
    st.markdown(f"**Scramble (already applied):** `{scr}`")

    def finished():
        result = ss[key].solve
        if not result:
            return
        moves = [m for m in result["moves"] if m in VIRTUAL_KEYS.values()]
        end = apply(n, " ".join(moves), apply(n, scr))
        if all(len(set(end[i:i + n * n])) == 1 for i in range(0, 6 * n * n, n * n)):
            record({"time": result["time"], "penalty": "OK"}, name, scr, "virtual", session)
            turns = count_turns(" ".join(moves))
            ss.v_last = (result["time"], turns)
            ss.pop("v_scr", None)

    _virtual(data={"n": n, "state": "".join(apply(n, scr)), "colors": CUBES.get(load_equipped("cube"), COLORS), "keys": VIRTUAL_KEYS,
                   "perms": {m: move_perm(n, m) for m in VIRTUAL_KEYS.values()}},
             key=key, on_solve_change=finished)
    if st.button("New scramble"):
        ss.pop("v_scr", None)
        st.rerun()
    if "v_last" in ss:
        seconds, turns = ss.v_last
        st.success(f"Last: {fmt(seconds)}, {turns} turns, {turns / max(seconds, 0.01):.2f} TPS")
    times = [value(x) for x in db["solves"] if x["event"] == name]
    if times:
        st.write(f"Best {fmt(min(times))} · ao5 {fmt(average(times, 5))} · {len(times)} solves")


# ---------- metronome ----------
_metronome = st.components.v2.component(
    "metronome",
    html='<div><button id="go">Start</button> <input id="bpm" type="range" min="30" max="400" value="120">'
         ' <span id="label"></span></div>',
    css="div{color:var(--st-text-color)} button{padding:8px 20px;cursor:pointer}",
    js="""
export default function ({ parentElement }) {
  parentElement.stop?.();
  const q = (id) => parentElement.querySelector('#' + id);
  let audio = null, timer = 0;
  const label = () => {
    q('label').textContent = `${q('bpm').value} beats a minute (${(q('bpm').value / 60).toFixed(1)} TPS)`;
  };
  const beat = () => {
    const osc = audio.createOscillator(), gain = audio.createGain();
    osc.frequency.value = 1000;
    gain.gain.setValueAtTime(0.2, audio.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + 0.05);
    osc.connect(gain).connect(audio.destination);
    osc.start(); osc.stop(audio.currentTime + 0.06);
  };
  const stop = () => { clearInterval(timer); timer = 0; audio?.close(); audio = null; q('go').textContent = 'Start'; };
  const start = () => {
    audio = new (window.AudioContext || window.webkitAudioContext)();
    q('go').textContent = 'Stop';
    timer = setInterval(beat, 60000 / q('bpm').value);
  };
  q('go').onclick = () => (timer ? stop() : start());
  q('bpm').oninput = () => { label(); if (timer) { stop(); start(); } };
  label();
  parentElement.stop = stop;
  return stop;
}
""")


# ---------- EOLine and XCross solvers ----------
_EDGE_PAIRS = [(7, 19), (5, 10), (1, 46), (3, 37), (28, 25), (32, 16), (34, 52), (30, 43),
               (23, 12), (21, 41), (48, 14), (50, 39)]     # first sticker sets the orientation


@lru_cache(None)
def eoline_table():
    """Breadth-first search over edge orientation plus the DF and DB edges."""
    where = {sticker: (i, k) for i, pair in enumerate(_EDGE_PAIRS) for k, sticker in enumerate(pair)}
    perms = []
    for move in MOVES:
        perm = move_perm(3, move)
        perms.append((perm, [where[perm[a]] for a, _ in _EDGE_PAIRS]))

    def step(state, chosen):
        perm, targets = chosen
        bad, front, back = state
        new_bad = 0
        for i, (j, flip) in enumerate(targets):
            if ((bad >> i) & 1) ^ flip:
                new_bad |= 1 << j
        return new_bad, perm[front], perm[back]

    goal = (0, 28, 34)
    dist, queue = {goal: 0}, deque([goal])
    while queue:
        state = queue.popleft()
        for chosen in perms:
            new = step(state, chosen)
            if new not in dist:
                dist[new] = dist[state] + 1
                queue.append(new)
    return dist, step, perms, goal


def solve_eoline(alg):
    dist, step, perms, goal = eoline_table()
    by_name = dict(zip(MOVES, perms))
    state = goal
    for move in alg.split():
        state = step(state, by_name[move])
    out = []
    while dist[state]:
        for move in MOVES:
            new = step(state, by_name[move])
            if dist[new] == dist[state] - 1:
                out.append(move)
                state = new
                break
    return " ".join(out)


# corner sticker and edge sticker of each bottom-layer pair
XSLOTS = {"Front right": (29, 23), "Front left": (27, 21), "Back right": (35, 48), "Back left": (33, 50)}


def _next_moves(last):
    """Skip turning the same face twice, and only one order for opposite faces."""
    skip = {"D": "U", "L": "R", "B": "F"}
    return [m for m in MOVES if not last or (m[0] != last[0] and skip.get(m[0]) != last[0])]


@lru_cache(None)
def xcross_table(slot, depth=5):
    goal = _cross_start("D") + XSLOTS[slot]
    perms = [move_perm(3, m) for m in MOVES]
    dist, frontier = {goal: 0}, [goal]
    for d in range(1, depth + 1):
        following = []
        for s in frontier:
            for p in perms:
                t = (p[s[0]], p[s[1]], p[s[2]], p[s[3]], p[s[4]], p[s[5]])
                if t not in dist:
                    dist[t] = d
                    following.append(t)
        frontier = following
    return dist


def solve_xcross(alg, slot):
    """Cross on the bottom plus one pair. Meets a search from each end in the middle."""
    near, cross = xcross_table(slot), cross_table("D")
    start = _cross_start("D") + XSLOTS[slot]
    for move in alg.split():
        p = move_perm(3, move)
        start = tuple(p[i] for i in start)
    perms = {m: move_perm(3, m) for m in MOVES}

    def search(state, depth, last, path):
        if depth == 0:
            return path if state in near else None
        for move in _next_moves(last):
            p = perms[move]
            new = tuple(p[i] for i in state)
            if cross[new[:4]] <= depth - 1 + 5:
                found = search(new, depth - 1, move, path + [move])
                if found is not None:
                    return found
        return None

    path = None
    if start in near:
        path, state = [], start
    else:
        for depth in range(1, 7):
            path = search(start, depth, "", [])
            if path is not None:
                break
        if path is None:
            return None
        state = start
        for move in path:
            state = tuple(perms[move][i] for i in state)
    while near[state]:                     # walk the last part down to solved
        for move in MOVES:
            new = tuple(perms[move][i] for i in state)
            if near.get(new, 99) == near[state] - 1:
                path.append(move)
                state = new
                break
    return " ".join(path)


def solvers_page():
    st.header("EOLine and XCross solvers")
    st.caption("Apply the scramble with white on top and green in front, then follow the solution.")
    scr = st.text_input("3x3 scramble (face turns only)", new_default_scramble())
    moves = scr.split()
    if not moves or any(m not in MOVES for m in moves):
        st.warning("Use face turns only: U R F D L B, with ' or 2.")
        return
    kind = st.radio("Solve", ["EOLine", "XCross"], horizontal=True)
    if kind == "EOLine":
        st.write("Orients every edge and places the front and back bottom edges (used in ZZ).")
        if st.button("Show solution"):
            with st.spinner("Searching (first time takes a few seconds)"):
                st.code(solve_eoline(scr) or "Already solved")
    else:
        slot = st.selectbox("Pair to include", list(XSLOTS))
        st.write("Builds the yellow cross on the bottom together with one corner-edge pair.")
        if st.button("Show solution"):
            with st.spinner("Searching (can take up to a minute)"):
                answer = solve_xcross(scr, slot)
            if answer is None:
                st.warning("This one needs more moves than the search covers. Try another pair.")
            else:
                st.code(answer or "Already solved")


def new_default_scramble():
    if "solver_scr" not in ss:
        current = ss.get("scr", "")
        usable = current and all(m in MOVES for m in current.split())
        ss.solver_scr = current if usable else new_scramble("3x3")
    return ss.solver_scr


# ---------- sessions, profile, friends ----------
def session_label(number):
    return db.get("session_names", {}).get(str(number), f"Session {number}")


def move_session(source, target):
    def edit(d):
        for x in d["solves"]:
            if x["session"] == source:
                x["session"] = target
    change(edit)


def sessions_page():
    st.header("Sessions")
    used = sorted({x["session"] for x in db["solves"]} | {session})
    st.dataframe(pd.DataFrame([{"number": n, "name": session_label(n),
                                "event": db.get("session_events", {}).get(str(n), "-"),
                                "solves": sum(x["session"] == n for x in db["solves"])}
                               for n in used]), hide_index=True)
    st.caption("To switch session, change the Session number in the sidebar.")
    st.subheader(f"Rename session {session}")
    name = st.text_input("New name", db.get("session_names", {}).get(str(session), ""), max_chars=30,
                         key=f"rename_{session}")
    if st.button("Save name"):
        def edit(d):
            names = d.setdefault("session_names", {})
            names[str(session)] = name.strip()
            if not name.strip():
                names.pop(str(session))
        change(edit)
        st.rerun()
    st.subheader("Merge")
    others = [n for n in range(1, 16) if n != session]
    target = st.selectbox(f"Move every solve from session {session} into", others, format_func=session_label)
    if st.button("Merge sessions"):
        move_session(session, target)
        st.rerun()
    st.subheader("Delete")
    sure = st.checkbox(f"Yes, permanently delete every solve in session {session}", key=f"sure_{session}")
    if st.button("Delete session", disabled=not sure):
        change(lambda d: d.update(solves=[x for x in d["solves"] if x["session"] != session]))
        st.rerun()


def pb_history(solves, event):
    """Each time the best single improved: (timestamp, seconds)."""
    best, out = math.inf, []
    for x in sorted(solves, key=lambda x: x["ts"]):
        if x["event"] == event and timed(x) and value(x) < best:
            best = value(x)
            out.append((x["ts"], best))
    return out


def profile_page():
    st.header("Profile")
    everyone = load_all()["players"]
    names = list(everyone)
    name = st.selectbox("Player", names, index=names.index(player) if player in names else 0)
    data = everyone.get(name, new_player())
    solves = [x for x in data["solves"] if timed(x)]
    title = data.get("equipped", {}).get("title")
    st.subheader(name + (f" · {title}" if title else ""))
    if not solves:
        st.info("No timed solves yet.")
        return
    events = [x["event"] for x in solves]
    a, b, c, d = st.columns(4)
    a.metric("Solves", len(solves))
    b.metric("Favourite", max(set(events), key=events.count))
    c.metric("Elo", data["elo"] if len(solves) >= 25 else "-")
    d.metric("Since", dt.date.fromtimestamp(min(x["ts"] for x in solves)).strftime("%d %b %Y"))
    st.subheader("Personal bests")
    st.dataframe(pd.DataFrame([{"event": e, "single": fmt(min(value(x) for x in solves if x["event"] == e)),
                                "ao5": fmt(best_average([value(x) for x in solves if x["event"] == e], 5))}
                               for e in sorted(set(events))]), hide_index=True)
    st.subheader(f"Best single over time: {event}")
    history = pb_history(solves, event)
    if not history:
        st.caption("No times for this event. Change the event in the sidebar.")
        return
    if len(history) > 1:
        st.line_chart(pd.DataFrame({"seconds": [t for _, t in history]}))
    for when, seconds in reversed(history[-10:]):
        st.write(f"**{fmt(seconds)}** · {dt.date.fromtimestamp(when)}")


def friends_page():
    st.header("Friends")
    everyone = load_all()["players"]
    friends = [f for f in db.get("friends", []) if f in everyone]
    others = [n for n in everyone if n != player and n not in friends]
    if others:
        pick = st.selectbox("Add a player from this app", others)
        if st.button("Add friend", type="primary"):
            change(lambda d: d.update(friends=friends + [pick]))
            st.rerun()
    if not friends:
        st.info("No friends added yet. Friends need a profile in this copy of the app.")
        return
    st.subheader(f"{event}: you and your friends")
    rows = []
    for name in [player] + friends:
        times = [value(x) for x in everyone.get(name, db)["solves"] if x["event"] == event and timed(x)]
        rows.append({"player": name, "best single": fmt(min(times, default=None)),
                     "best ao5": fmt(best_average(times, 5)), "solves": len(times)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    for name in friends:
        left, right = st.columns([4, 1])
        left.write(name)
        right.button("Remove", key=f"unfriend_{name}", on_click=change,
                     args=(lambda d, n=name: d.update(friends=[f for f in d["friends"] if f != n]),))


if page == "Race":
    race_page()

elif page == "Timer":
    if ss.get("scr_event") != event or "scr" not in ss:
        ss.scr, ss.scr_event = new_scramble(event), event
        ss.n += 1
    scr = ss.scr
    show_scramble(event, scr)
    timer_area = st.container()
    result_area = st.container()
    stat_row()

    with st.expander("Solve options: splits, ghost, skip"):
        steps = []
        if st.toggle("Step splits (tap at the end of each step)"):
            cfop = event in ("3x3", "3x3 OH")
            count = int(st.number_input("Number of steps", 2, 8, 4 if cfop else 2, key=f"steps_{event}"))
            # Four steps on 3x3 keep their CFOP names, so Stats can compare them.
            steps = STEPS if cfop and count == 4 else [f"Step {i}" for i in range(1, count + 1)]
        ghost = pick_ghost(event)
        if st.button("Skip scramble"):
            ss.pop("scr")
            st.rerun()

    with timer_area:
        speed_timer("solo", ss.n, inspection,
                    lambda r: record({**r, "steps": steps}, event, scr, "solo", session, ghost),
                    steps, ghost)

    with result_area:
        if "ghost_msg" in ss:
            won, message = ss.pop("ghost_msg")
            (st.success if won else st.info)(message)
        if mine():
            last = mine()[-1]
            penalty_note = "" if last["penalty"] == "OK" else f" ({last['penalty']})"
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"Last: **{fmt(value(last))}**{penalty_note}", width="content")
                for label in ("OK", "+2", "DNF"):
                    st.button(label, on_click=set_penalty, args=(last, label))
                st.button("Delete", on_click=delete, args=(last,))
            if last.get("splits"):
                with st.container(horizontal=True):
                    for step, split in zip(last.get("steps", STEPS), last["splits"]):
                        st.metric(step, f"{split:.2f}")

    with st.expander("Enter a time manually"):
        with st.form("manual_entry", clear_on_submit=True, border=False):
            typed = st.text_input("Time", placeholder="12.34 or 1:05.20")
            penalty = st.radio("Penalty", ["OK", "+2", "DNF"], horizontal=True)
            st.caption("Saved with the scramble shown above. Typed times count in your stats, "
                       "but don't earn tokens or XP or appear on the leaderboard.")
            if st.form_submit_button("Save time"):
                seconds = parse_time(typed)
                if seconds is None:
                    st.error("Type a time like 12.34 or 1:05.20.")
                else:
                    record({"time": seconds, "penalty": penalty}, event, scr, "manual", session)
                    st.rerun()
    if mine():
        last = mine()[-1]
        with st.expander("Note on the last solve"):
            note_key = f"note_{last['ts']}"
            st.text_input("Note", last.get("note", ""), max_chars=200, key=note_key,
                          on_change=lambda: change(lambda data: [x.update(note=ss[note_key])
                                                   for x in data["solves"] if x["ts"] == last["ts"]]))
    if event == "3x3":
        with st.expander("Cross solver (spoiler)"):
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
                award(player, 10, f"Beat {name}")
                ss.cheer = True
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

elif page == "Competition":
    competition_page()

elif page == "Leaderboard":
    leaderboard_page()

elif page == "Activity":
    activity_page()

elif page == "Drills":
    drills_page()

elif page == "TPS calculator":
    tps_page()

elif page == "Virtual cube":
    virtual_page()

elif page == "Solvers":
    solvers_page()

elif page == "Sessions":
    sessions_page()

elif page == "Profile":
    profile_page()

elif page == "Friends":
    friends_page()

elif page == "Patterns":
    patterns_page()

elif page == "Alg tools":
    tools_page()

elif page == "Lessons":
    lessons_page()

elif page == "Library":
    library_page()

elif page == "Replay":
    replay_page()

elif page == "Goals":
    goals_page()

elif page == "Shop":
    shop_page()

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
                               "mode": s["mode"], "note": s.get("note", ""), "scramble": s["scramble"]}
                              for i, s in enumerate(solves, 1)])
        st.dataframe(table.iloc[::-1], hide_index=True)
        st.download_button("Download CSV", table.to_csv(index=False), "solves.csv")

else:
    daily_dare()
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

    backup_section()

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

if ss.pop("cheer", False):
    play_sound(load_equipped("sound"))
