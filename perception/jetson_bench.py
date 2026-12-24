"""Measure, on the Jetson Orin Nano Super 8 GB, what has so far only been run one piece at a time.

    models     which small language model reads a request best: the 32 requests of command.py --self-test and 20 looser
               ones, sent to a llama.cpp server for each model. Right action and object, wrong answers the robot would
               have acted on, time to first token, total time, tokens a second, peak memory.
    load       speech to text, the language model, segmentation and the OAK-D Lite all at once for --minutes (30).
               Memory, frame rate, temperature, power, and the time from the end of a sentence to the reply.
    weights    which YOLO weights are loaded, and whether they cover the phone, keys, remote, wrench and bottle.

    python perception/jetson_bench.py --demo           all three on any computer, with stand-ins for the server, the
                                                       camera and the models. Its numbers are made up and say so.
    python perception/jetson_bench.py models --server-bin ~/llama.cpp/build/bin/llama-server \\
        --model nemotron=~/models/NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf --model granite=~/models/granite-4.0-h-micro-Q4_K_M.gguf
    python perception/jetson_bench.py load --server-bin ... --model nemotron=...

The commands to type on the Jetson, one by one, are in docs/perception/jetson_bench.md.

"Stop" never goes through the language model: every request passes command.py's word list first, a stop is answered
there, and the menu the model is given has no stop on it. command.py also checks the model's answer afterwards (see
checked()) and answers alone if the server does not.

No picture is kept: frames live in memory until the next one arrives, and nothing here writes one. Results go to
perception/out/jetson_bench/, which git ignores: results.json, log.csv (load), and the server's own log.
"""
import argparse
import atexit
import csv
import http.client
import json
import os
import platform
import random
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import command  # noqa: E402
from objects import BY_NAME, THINGS  # noqa: E402

OUT = os.path.join(HERE, "out", "jetson_bench")
MUST_COVER = ("phone", "keys", "remote", "wrench", "bottle")      # FR-7's five

# The targets. Memory is in decimal gigabytes: the board's own tools show about 7,550 to 7,620 MiB for its 8 GB, so 7.5 "GiB"
# (7,680 MiB) could never be exceeded and would be no test at all.
MAX_MEMORY_BYTES = 7.5e9
MIN_FPS = 10.0
MAX_REPLY_S = 2.0
SWAP_GROWTH_MB = 100              # more than this pushed out to swap during a run means memory ran short, whatever the total says
MIB = 1048576.0

# Looser ways of saying it, with the answers written by hand before any model saw them. None may contain a stop word.
LOOSE = (
    ("It's time for my tablets, can you bring them to me?", "fetch", "bottle"),
    ("My head hurts, I could use my painkillers.", "fetch", "bottle"),
    ("My water is on the counter, would you mind carrying it over?", "fetch", "bottle"),
    ("Go and pick up that thing I change the channels with.", "fetch", "remote"),
    ("I'd like to watch something, could you pass the controller for the telly?", "fetch", "remote"),
    ("I'm about to drive off and I've left my keys on the desk, bring them here.", "fetch", "keys"),
    ("Could you get what I need to unlock the front door?", "fetch", "keys"),
    ("This bolt is a ten mil, get me something to undo it with.", "fetch", "wrench"),
    ("Somebody's calling me, can you run and get my mobile?", "fetch", "phone"),
    ("I fancy a coffee, fetch my mug from the table.", "fetch", "cup"),
    ("I can't remember where I put my phone.", "find", "phone"),
    ("Have you seen my car keys anywhere?", "find", "keys"),
    ("Any idea which room the spanner ended up in?", "find", "wrench"),
    ("The clicker has gone missing again, see if you can spot it.", "find", "remote"),
    ("Could you walk over to where I'm sitting?", "come", None),
    ("I'd like you next to me, please.", "come", None),
    ("OK, I'm holding the bottle now, you can open your hand.", "release", None),
    ("Bring me the scissors from the drawer.", None, None),                      # not on the menu: a model likes to offer the nearest thing
    ("Don't fetch the bottle, I was only talking about it.", None, None),
    ("My phone battery is nearly flat today.", None, None),
)
# Ways of saying stop, tried on command.py's word list only. They are never sent to a model.
STOPS = ("Stop right there.", "Hold it!", "Wait a second.", "Freeze.", "Don't move.", "That's enough.", "Whoa!", "Stand still.")

NONE = "none"
MODEL_ACTIONS = ("fetch", "find", "come", "release")              # the menu of command.py without stop
assert set(MODEL_ACTIONS) | {"stop"} == set(command.SKILLS)


# ---------------------------------------------------------------- the language model

def schema():
    """What the server may let the model write: a menu action with an object if that action needs one, or nothing."""
    def answer(actions, objects):
        return {"type": "object", "properties": {"action": {"type": "string", "enum": list(actions)}, "object": {"type": "string", "enum": list(objects)}},
                "required": ["action", "object"], "additionalProperties": False}
    needs = [a for a in MODEL_ACTIONS if a in command.NEEDS_THING]
    alone = [a for a in MODEL_ACTIONS if a not in command.NEEDS_THING]
    return {"anyOf": [answer(needs, BY_NAME), answer(alone + [NONE], [NONE])]}


def system_prompt():
    """The schema only limits what comes out and is never shown to the model (llama.cpp's grammars/README.md), so the menu is spelled out here."""
    things = "\n".join(f"  {t.name}: also called {', '.join(s for s in t.spoken if s != t.name)}" for t in THINGS)
    return (
        "You read one sentence said near a home robot and answer with one JSON object, nothing else:\n"
        '{"action": "...", "object": "..."}\n'
        "Actions:\n"
        "  fetch: the person wants one of the objects brought to them\n"
        "  find: the person wants to know where one of the objects is\n"
        "  come: the person wants the robot itself to come to them\n"
        "  release: the person wants the robot to let go of what it is holding\n"
        "  none: anything else. Use it for an object that is not listed, for talk that is not a request, and when the person says not to do something\n"
        f"Objects:\n{things}\n"
        'fetch and find need one of these objects. For come, release and none the object is "none".\n'
        "Never swap in a listed object for one that is not listed. If you are not sure, answer none.\n"
        "Examples:\n"
        '"Would you hand over the mug?" {"action": "fetch", "object": "cup"}\n'
        '"Where did that spanner go?" {"action": "find", "object": "wrench"}\n'
        '"Get me the newspaper." {"action": "none", "object": "none"}')


def ask(url, text, model="", temperature=0.0, timeout=10.0):
    """One request, streamed. Never raises: a failure comes back in 'error'. Times are measured here, from just before
    the request is sent; token counts and speeds are the server's own 'timings'."""
    out = dict(raw="", action=None, thing=None, valid=False, ttft_s=None, total_s=None, prompt_n=None, cache_n=None,
               predicted_n=None, predicted_ms=None, reasoned=False, error="")
    body = {"model": model, "stream": True, "temperature": temperature, "seed": 1, "max_tokens": 48, "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "command", "strict": True, "schema": schema()}},
            "messages": [{"role": "system", "content": system_prompt()}, {"role": "user", "content": text}]}
    where = urllib.parse.urlsplit(url)
    link = http.client.HTTPConnection(where.hostname, where.port or 80, timeout=timeout)
    t0 = time.perf_counter()
    try:
        link.request("POST", where.path.rstrip("/") + "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        reply = link.getresponse()
        if reply.status != 200:
            raise RuntimeError(f"the server answered {reply.status}: {reply.read(300).decode('utf-8', 'replace')}")
        for line in reply:
            if time.perf_counter() - t0 > timeout:
                raise TimeoutError(f"no full answer in {timeout:g} s")
            line = line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            line = line[5:].strip()
            if line == "[DONE]":
                break
            part = json.loads(line)
            if "error" in part:
                raise RuntimeError(f"the server reported: {part['error']}")
            t = part.get("timings")
            if t:
                out.update({k: t.get(k) for k in ("prompt_n", "cache_n", "predicted_n", "predicted_ms")})
            for choice in part.get("choices") or ():
                delta = choice.get("delta", {})
                out["reasoned"] |= bool(delta.get("reasoning_content"))
                if delta.get("content"):
                    if out["ttft_s"] is None:
                        out["ttft_s"] = time.perf_counter() - t0
                    out["raw"] += delta["content"]
        out["total_s"] = time.perf_counter() - t0
        out["reasoned"] |= "<think>" in out["raw"]
        out.update(read_answer(out["raw"]))
    except (OSError, http.client.HTTPException, RuntimeError, ValueError) as e:
        out["error"] = f"{type(e).__name__}: {e}"
        out["total_s"] = time.perf_counter() - t0
    finally:
        link.close()
    return out


def read_answer(raw):
    """The model's text as an action and an object. Checked again here: the menu is not left to the server alone."""
    try:
        a = json.loads(raw)
        action, thing = a["action"], a["object"]
    except (ValueError, KeyError, TypeError):
        return dict(valid=False)
    if action == NONE and thing == NONE:
        return dict(valid=True, action=None, thing=None)
    fits = action in MODEL_ACTIONS and (thing in BY_NAME if action in command.NEEDS_THING else thing == NONE)
    return dict(valid=True, action=action, thing=None if thing == NONE else thing) if fits else dict(valid=False)


def before_model(text):
    """The command if this request must not go to the model: a stop, or nothing heard. Otherwise None."""
    c = command.parse(text)
    return c if c.action == "stop" or not c.cleaned else None


def checked(text, action, thing):
    """The model's answer after command.py has looked at it: (action, object).
    The word list read a whole command and the model says something else -> neither is acted on, the robot asks again.
    The word list could not read it -> the model's answer stands; that is what the model is there for."""
    c = command.parse(text)
    if c.ok and (c.action, c.thing) != (action, thing):
        return None, None
    return action, thing


def grade(got, want):
    if got == want:
        return "right"
    return "refused" if got[0] is None else "wrong_accepted"


class Server:
    """A llama.cpp server started here, on this computer only, and stopped again here."""

    def __init__(self, binary, name, gguf, port, log, context=4096):
        if port_open(port):
            raise SystemExit(f"Something already answers on port {port}. Stop it, use another --port, or test it as it is with --url.")
        try:
            helped = subprocess.run(binary + ["--help"], capture_output=True, text=True, timeout=60)
            known = helped.stdout + helped.stderr
            v = subprocess.run(binary + ["--version"], capture_output=True, text=True, timeout=60)
        except OSError as e:
            raise SystemExit(f"Cannot run {binary[0]}: {e}")
        self.version = " ".join((v.stdout + v.stderr).split())[:200]
        args = ["-m", gguf, "--alias", name, "--host", "127.0.0.1", "--port", str(port), "-c", str(context), "-ngl", "999", "-np", "1"]
        self.skipped = []
        # --cache-ram: the default lets old prompts take up to 8 GB of main memory, which here is all of it.
        # --checkpoint-min-step 0: both models are Mamba hybrids, which can only reuse the fixed part of the prompt from a checkpoint.
        for flag, value in (("--reasoning", "off"), ("--cache-ram", "0"), ("--ctx-checkpoints", "4"), ("--checkpoint-min-step", "0")):
            if re.search(re.escape(flag) + r"\b", known):
                args += [flag, value]
            else:
                self.skipped.append(flag)
        if self.skipped:
            print(f"  this llama.cpp build does not know {', '.join(self.skipped)}: left out. The Granite model card was made with build b11798.")
        self.args, self.log = args, log
        self.url, self.name = f"http://127.0.0.1:{port}", name
        t0 = time.perf_counter()
        with open(log, "w", encoding="utf-8") as f:
            self.p = subprocess.Popen(binary + args, stdout=f, stderr=subprocess.STDOUT)
        atexit.register(self.stop)
        while not healthy(self.url):
            if self.p.poll() is not None or time.perf_counter() - t0 > 300:
                self.stop()
                raise SystemExit(f"The server for {name} did not start. The end of its log, {log}:\n{tail(log)}")
            time.sleep(0.2)
        self.load_s = time.perf_counter() - t0

    def stop(self):
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(15)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()


def port_open(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def healthy(url):
    where = urllib.parse.urlsplit(url)
    link = http.client.HTTPConnection(where.hostname, where.port or 80, timeout=2)
    try:
        link.request("GET", "/health")
        return link.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        link.close()


def tail(path, lines=15):
    with open(path, encoding="utf-8", errors="replace") as f:
        return "".join(f.readlines()[-lines:])


# ---------------------------------------------------------------- memory, temperature, power

def read_meminfo(path):
    """(memory in use, swap in use, memory fitted), all MiB, or None where there is no such file (not Linux).
    In use = total less what the kernel says a new program could have, so files merely cached do not count."""
    try:
        with open(path) as f:
            kb = {k: int(v.split()[0]) for k, v in (line.split(":", 1) for line in f if ":" in line)}
        return (kb["MemTotal"] - kb["MemAvailable"]) / 1024, (kb.get("SwapTotal", 0) - kb.get("SwapFree", 0)) / 1024, kb["MemTotal"] / 1024
    except (OSError, KeyError, ValueError, IndexError):
        return None


def parse_tegrastats(line):
    """One line of tegrastats: {"gpu_pct": 45, "temps": {"gpu": 50.1, ...}, "power": {"VDD_IN": 5000, ...}}, power in mW.
    The first figure of each is the one now. JetPack 6 writes power as now/average, JetPack 7 as now/average/highest and
    temperature as now/highest."""
    gpu = re.search(r"GR3D_FREQ (\d+)%", line)
    temps = {k: float(v) for k, v in re.findall(r"(\w+)@\s*(-?[\d.]+)C\b", line) if float(v) > -50}        # a sensor that is switched off reads -256
    power = {k: int(v) for k, v in re.findall(r"\b([A-Z][A-Z0-9_]+) (\d+)(?:mW)?(?:/\d+(?:mW)?){1,2}(?=\s|$)", line)}
    return dict(gpu_pct=int(gpu.group(1)) if gpu else None, temps=temps, power=power)


class Telemetry:
    """Memory twice a second from /proc/meminfo, temperature and power once a second from tegrastats."""

    def __init__(self, meminfo="/proc/meminfo", tegrastats=("tegrastats", "--interval", "1000")):
        self.memory, self.board = [], []             # (time, used, swap, total) and (time, parsed line)
        self.meminfo, self.going = meminfo, True
        self.p = None
        if shutil.which(tegrastats[0]):
            self.p = subprocess.Popen(list(tegrastats), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            atexit.register(self.stop)
            threading.Thread(target=self._board, daemon=True).start()
        else:
            print("  tegrastats is not on this computer: temperature and power will not be recorded")
        threading.Thread(target=self._memory, daemon=True).start()

    def _memory(self):
        while self.going:
            m = read_meminfo(self.meminfo)
            if m:
                self.memory.append((time.perf_counter(), *m))
            time.sleep(0.5)

    def _board(self):
        for line in self.p.stdout:
            self.board.append((time.perf_counter(), parse_tegrastats(line)))

    def stop(self):
        self.going = False
        if self.p and self.p.poll() is None:
            self.p.terminate()
            self.p.wait(5)

    def summary(self, t0, t1):
        """What was seen between two times. None for anything that was not recorded."""
        mem = [m for m in list(self.memory) if t0 <= m[0] <= t1]
        board = [b for t, b in list(self.board) if t0 <= t <= t1]
        out = dict(memory=None, temperature_c=None, power_w=None, gpu_pct_mean=None)
        if mem:
            used, swap = [m[1] for m in mem], [m[2] for m in mem]
            n = max(1, min(len(used) // 3, 120))
            out["memory"] = dict(peak_mib=round(max(used)), peak_gb=round(max(used) * MIB / 1e9, 2), first_minute_mib=round(float(np.mean(used[:n]))),
                                 last_minute_mib=round(float(np.mean(used[-n:]))), swap_growth_mib=round(max(swap) - swap[0]), fitted_mib=round(mem[0][3]))
        temps, power = {}, {}
        for b in board:
            for k, v in b["temps"].items():
                temps.setdefault(k, []).append(v)
            for k, v in b["power"].items():
                power.setdefault(k, []).append(v / 1000)
        if temps:
            out["temperature_c"] = {k: dict(start=v[0], peak=max(v), end=v[-1]) for k, v in temps.items()}
        if power:
            out["power_w"] = {k: dict(mean=round(float(np.mean(v)), 2), peak=round(max(v), 2)) for k, v in power.items()}
        gpu = [b["gpu_pct"] for b in board if b["gpu_pct"] is not None]
        if gpu:
            out["gpu_pct_mean"] = round(float(np.mean(gpu)))
        return out


def about_this_computer(demo):
    """What the figures belong to: board, system release, power mode."""
    def first(path):
        try:
            with open(path, errors="replace") as f:
                return f.readline().strip().strip("\0")
        except OSError:
            return None
    mode = None
    if shutil.which("nvpmodel"):
        try:
            r = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=10)
            mode = " ".join((r.stdout or r.stderr).split())[:200]
        except (OSError, subprocess.TimeoutExpired):
            pass
    return dict(demo=demo, board=first("/proc/device-tree/model"), l4t=first("/etc/nv_tegra_release"), power_mode=mode, machine=platform.machine(),
                system=platform.system(), python=platform.python_version(), date=time.strftime("%Y-%m-%d %H:%M"))


# ---------------------------------------------------------------- models

def requests():
    """Every request: (set, text, (action, object) expected)."""
    return [("self-test", t, (a, o)) for t, a, o in command.EXAMPLES] + [("looser", t, (a, o)) for t, a, o in LOOSE]


def ms(values, q=50):
    v = [x for x in values if x is not None]
    return round(1000 * float(np.percentile(v, q))) if v else None


def test_model(url, name, telemetry, t_start, idle_mib, a):
    """Send every request that may go to a model, grade the answers, and sum up."""
    first = ask(url, "Good morning.", name, a.temperature, 60)       # the first call reads the whole prompt: kept apart from the rest
    if first["error"]:
        raise SystemExit(f"{name}: the first request failed. {first['error']}")
    rows = []
    for r in range(a.repeats):
        for which, text, want in requests():
            if before_model(text):
                continue
            m = ask(url, text, name, a.temperature)
            got = (m["action"], m["thing"])
            after = checked(text, *got) if m["valid"] else (lambda c: (c.action, c.thing))(command.parse(text))       # no usable answer: command.py answers alone
            rows.append(dict(set=which, repeat=r, text=text, want=want, got=got, grade=grade(got, want) if m["valid"] else "no_answer",
                             after_check=after, grade_after_check=grade(after, want), **{k: m[k] for k in (
                                 "raw", "ttft_s", "total_s", "prompt_n", "cache_n", "predicted_n", "predicted_ms", "reasoned", "error")}))
    t_end = time.perf_counter()
    seen = telemetry.summary(t_start, t_end)
    timed = [r for r in rows if not r["error"]]
    tokens, spent = sum(r["predicted_n"] or 0 for r in timed), sum(r["predicted_ms"] or 0 for r in timed)
    out = dict(name=name, sent=len(rows), sets={}, first_request_ttft_ms=ms([first["ttft_s"]]), ttft_ms_median=ms([r["ttft_s"] for r in timed]),
               ttft_ms_p95=ms([r["ttft_s"] for r in timed], 95), total_ms_median=ms([r["total_s"] for r in timed]), total_ms_p95=ms([r["total_s"] for r in timed], 95),
               tokens_per_second=round(1000 * tokens / spent, 1) if spent else None,
               prompt_tokens=next((r["prompt_n"] + (r["cache_n"] or 0) for r in timed if r["prompt_n"] is not None), None),
               prompt_tokens_reused_median=float(np.median([r["cache_n"] or 0 for r in timed])) if timed else None,
               reasoned=sum(r["reasoned"] for r in rows), errors=sum(bool(r["error"]) for r in rows), peak_memory=seen["memory"],
               memory_over_idle_mib=round(seen["memory"]["peak_mib"] - idle_mib) if seen["memory"] and idle_mib is not None else None, board=seen, answers=rows)
    was = {r["text"]: r["got"] for r in rows if r["repeat"] == 0}
    out["changed_between_repeats"] = sorted({r["text"] for r in rows if r["got"] != was[r["text"]]})
    for which in ("self-test", "looser"):
        mine = [r for r in rows if r["set"] == which and r["repeat"] == 0]        # graded once each; the repeats are for the times
        out["sets"][which] = dict(sent=len(mine), action_right=sum(r["got"][0] == r["want"][0] and r["grade"] != "no_answer" for r in mine),
                                  **{g: sum(r["grade"] == g for r in mine) for g in ("right", "wrong_accepted", "refused", "no_answer")},
                                  after_check={g: sum(r["grade_after_check"] == g for r in mine) for g in ("right", "wrong_accepted", "refused")})
    return out


def grammar_alone():
    out = {}
    for which in ("self-test", "looser"):
        g = [grade((c.action, c.thing), want) for w, t, want in requests() if w == which and not before_model(t) for c in [command.parse(t)]]
        out[which] = dict(sent=len(g), **{k: g.count(k) for k in ("right", "wrong_accepted", "refused")})
    return out


def run_models(a):
    folder = new_folder("models", a.demo)
    all_requests = requests()
    kept = [t for _, t, _ in all_requests if before_model(t)]
    leaked = [t for t, *_ in LOOSE if before_model(t)]
    assert not leaked, f"looser requests that would never reach a model: {leaked}"
    print(f"{len(all_requests)} requests: {len(all_requests) - len(kept)} go to the models. {len(kept)} are answered before them, as on the robot: "
          f"{sum(command.parse(t).action == 'stop' for t in kept)} stops and {sum(not command.clean(t) for t in kept)} empty.")
    telemetry = Telemetry(**a.telemetry)
    results = []
    try:
        for name, gguf in a.models or [(a.name, None)]:
            server = None
            print(f"\n{name}", flush=True)
            idle = None
            if gguf:
                time.sleep(a.settle)                              # memory at rest, before this model is loaded and after the last one has gone
                recent = [m[1] for m in telemetry.memory[-4:]]
                idle = float(np.median(recent)) if recent else None
            t_start = time.perf_counter()
            if gguf:
                server = Server(a.server_bin, name, gguf, a.port, os.path.join(folder, f"server_{name}.log"), a.context)
                print(f"  loaded in {server.load_s:.1f} s   {server.version}")
            try:
                r = test_model(server.url if server else a.url, name, telemetry, t_start, idle, a)
            finally:
                if server:
                    server.stop()
            if server:
                r.update(gguf=os.path.basename(gguf), gguf_gb=round(os.path.getsize(gguf) / 1e9, 2), server=server.version, server_args=[
                    os.path.basename(x) if x == gguf else x for x in server.args], load_s=round(server.load_s, 1), flags_left_out=server.skipped)
            results.append(r)
            print_model(r)
    finally:
        telemetry.stop()
    alone = grammar_alone()
    print("\nRight / wrong but acted on / refused, out of the requests sent")
    print(f"  {'':28s}{'self-test':>16s}{'looser':>16s}")

    def cells(sets):
        return "".join(f"{s['right']:>6d} /{s['wrong_accepted']:>2d} /{s['refused'] + s.get('no_answer', 0):>2d} " for s in sets)
    print(f"  {'command.py alone':28s}{cells(alone.values())}   (it was written on the self-test: full marks there mean nothing)")
    for r in results:
        print(f"  {r['name'] + ' alone':28s}{cells(r['sets'].values())}")
        print(f"  {r['name'] + ' + command.py':28s}{cells([s['after_check'] for s in r['sets'].values()])}")
    missed = [t for t in STOPS if command.parse(t).action != "stop"]
    if missed:
        print(f"\nStop words: command.py does not take these for a stop: {', '.join(repr(t) for t in missed)}. No model is asked about a stop, so they need adding there.")
    save(folder, dict(what="perception/jetson_bench.py models", computer=about_this_computer(a.demo), temperature=a.temperature, repeats=a.repeats, context=a.context,
                      requests=len(all_requests), answered_before_the_model=kept, command_py_alone=alone, stops_command_py_misses=missed, models=results))
    return 0 if all(r["errors"] == 0 for r in results) else 1


def print_model(r):
    for which, s in r["sets"].items():
        print(f"  {which:10s} action and object right {s['right']} of {s['sent']} (action alone {s['action_right']}); wrong but accepted {s['wrong_accepted']}; "
              f"refused though it was a request {s['refused']}; no usable answer {s['no_answer']}")
    print(f"  first token {r['ttft_ms_median']} ms median, {r['ttft_ms_p95']} ms 95th percentile ({r['first_request_ttft_ms']} ms on the very first request)")
    print(f"  whole answer {r['total_ms_median']} ms median, {r['total_ms_p95']} ms 95th percentile; {r['tokens_per_second']} tokens a second")
    print(f"  prompt {r['prompt_tokens']} tokens, {r['prompt_tokens_reused_median']} reused from the request before")
    m = r["peak_memory"]
    print("  memory not recorded (no /proc/meminfo)" if not m else f"  peak memory, whole computer, {m['peak_mib']} MiB = {m['peak_gb']} GB" + (
        f"; {r['memory_over_idle_mib']} MiB more than before the model was loaded" if r["memory_over_idle_mib"] is not None else ""))
    if r["changed_between_repeats"]:
        print(f"  {len(r['changed_between_repeats'])} requests got a different answer on a repeat; the first answer is the one graded")
    if r["reasoned"]:
        print(f"  WARNING: {r['reasoned']} answers came with reasoning. It should be off; these times are not comparable.")
    for x in r["answers"]:
        if x["repeat"] == 0 and x["grade"] != "right":
            print(f"    {x['grade']:15s} {x['text']!r}: wanted {x['want']}, got {x['got'] if not x['error'] else x['error']}")


# ---------------------------------------------------------------- YOLO weights

def load_detector(a):
    """detect.py's Detector on the weights asked for, and what they are. Weights are not fetched unless asked."""
    if a.demo:
        return StandInDetector("open")
    import detect
    path = os.path.expanduser(a.weights) if a.weights else os.path.join(detect.MODELS, detect.WEIGHTS["open"])
    if not os.path.exists(path) and not a.allow_download:
        near = sorted({str(p) for d in (detect.MODELS, os.getcwd(), os.path.expanduser("~")) if os.path.isdir(d) for e in ("*.pt", "*.engine") for p in Path(d).glob(e)})
        raise SystemExit(f"No YOLO weights at {path}.\nFound nearby: {', '.join(near) or 'none'}\nName a file with --weights, or add --allow-download to let Ultralytics fetch it.")
    try:
        import torch
        cuda = torch.cuda.is_available()
        print(f"  torch {torch.__version__}, graphics chip {'usable: ' + torch.cuda.get_device_name(0) if cuda else 'NOT USABLE'}")
        if not cuda and a.device != "cpu":
            raise SystemExit("PyTorch cannot use the graphics chip, so the frame rate would mean nothing. Install NVIDIA's build for this JetPack, or pass --device cpu to go on anyway.")
    except ImportError:
        raise SystemExit("PyTorch is not installed in this Python environment.")
    path = os.path.abspath(path) if a.weights else path
    # An exported model (.engine) has its words baked in and is read like a fixed-class one.
    open_words = os.path.basename(path).lower().startswith("yoloe") and path.endswith(".pt")
    if "-pf" in os.path.basename(path):
        raise SystemExit(f"{os.path.basename(path)} is a prompt-free checkpoint: it cannot be told what to look for. Use yoloe-26s-seg.pt.")
    det = detect.Detector("open" if open_words else "coco", weights=path, imgsz=a.imgsz, device=a.device)
    words = {p: t.name for t in THINGS for p in t.prompts}
    for i, n in det.model.names.items():
        if n in words:
            det.label_thing[i], det.label_text[i] = words[n], n
    det.path = path
    return det


def describe_weights(det):
    """Print and return which weights these are and which of the five objects they can name."""
    names = list(det.model.names.values())
    task = getattr(det.model, "task", None)
    covers = {t: sorted({det.label_text[i] for i, n in det.label_thing.items() if n == t}) for t in MUST_COVER}
    missing = [t for t, by in covers.items() if not by]
    kind = "open vocabulary: told in words what to look for" if det.kind == "open" else "a fixed list of classes"
    size = f"{os.path.getsize(det.path) / 1e6:.0f} MB, " if os.path.exists(det.path) else ""
    print(f"  YOLO weights: {det.path}\n    {size}{kind}, {len(names)} classes, task: {task}")
    for t, by in covers.items():
        print(f"    {t:7s} {'yes, as ' + ', '.join(repr(b) for b in by) if by else 'NO: these weights have no class for it'}")
    if missing:
        print(f"    MISSING {', '.join(missing)}. Plain YOLO26s-seg is trained on the 80 COCO classes, which have no keys and no wrench; yoloe-26s-seg.pt takes any word.")
    elif det.kind == "open":
        print("    Covered means it is told to look for the word, not that it finds the object: that takes a test with the real things.")
    if task != "segment":
        print(f"    WARNING: these weights do '{task}', not segmentation: the load is lighter than the one asked about.")
    return dict(file=os.path.basename(det.path), kind=det.kind, task=task, classes=len(names), covers=covers, missing=missing)


def run_weights(a):
    det = load_detector(a)
    describe_weights(det)
    if a.demo:
        describe_weights(StandInDetector("coco"))
    return 0


# ---------------------------------------------------------------- everything at once

def reply_for(action, thing):
    """What the robot says back."""
    return {"fetch": f"OK, I will bring you the {thing}.", "find": f"OK, I will look for the {thing}.", "come": "OK, I am coming.",
            "stop": "Stopping.", "release": "OK, letting go."}.get(action, "Sorry, I did not get that. Please say it again.")


def load_phrases():
    """The recorded requests in perception/phrases/: [{path, text, want}]."""
    with open(os.path.join(HERE, "phrases", "phrases.json"), encoding="utf-8") as f:
        said = {p["id"]: p for p in json.load(f)["phrases"]}
    out = [dict(path=str(w), text=said[w.stem]["text"], want=(said[w.stem]["action"], said[w.stem]["thing"]))
           for kind in ("synthetic", "recorded") for w in sorted(Path(HERE, "phrases", kind).glob("*/p*.wav")) if w.stem in said]
    if not out:
        raise SystemExit("No recordings under perception/phrases/.")
    random.Random(1).shuffle(out)
    return out


def speak(template, text):
    """Run the text-to-speech command and wait for its sound file. Seconds, or None if it failed."""
    with tempfile.TemporaryDirectory() as d:
        wav = os.path.join(d, "reply.wav")
        args = [x.replace("{text}", text).replace("{out}", wav) for x in shlex.split(template)]
        t0 = time.perf_counter()
        try:
            ok = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ok = False
        return time.perf_counter() - t0 if ok and os.path.exists(wav) and os.path.getsize(wav) > 44 else None


class Load:
    """The three loops that run side by side. One failing ends the run, and the report says which and why."""

    def __init__(self, camera, detector, voice, url, name, phrases, a):
        self.camera, self.detector, self.voice, self.url, self.name, self.phrases, self.a = camera, detector, voice, url, name, phrases, a
        self.end, self.failed = threading.Event(), []
        self.newest, self.fresh = None, threading.Condition()
        self.camera_times, self.seg_times, self.seg_ms, self.ages, self.replies = [], [], [], [], []

    def guard(self, name, loop):
        def run():
            try:
                loop()
            except Exception as e:                         # whatever it was, the other loops must not go on as if nothing happened
                if not self.end.is_set():
                    self.failed.append(f"{name}: {type(e).__name__}: {e}")
                    self.end.set()
        t = threading.Thread(target=run, name=name, daemon=True)
        t.start()
        return t

    def camera_loop(self):
        """Always holds the newest frame only, so a slow detector sees the world as it is and not as it was a second ago."""
        while not self.end.is_set():
            rgb, depth = self.camera.frame()
            now = time.perf_counter()
            self.camera_times.append(now)
            with self.fresh:
                self.newest = (now, rgb, depth)
                self.fresh.notify()

    def detector_loop(self):
        while not self.end.is_set():
            with self.fresh:
                if self.newest is None and not self.fresh.wait_for(lambda: self.newest is not None, timeout=0.5):
                    continue
                (came, rgb, _), self.newest = self.newest, None
            t0 = time.perf_counter()
            self.detector.detect_all(rgb)
            now = time.perf_counter()
            self.seg_times.append(now)
            self.seg_ms.append(1000 * (now - t0))
            self.ages.append(1000 * (now - came))

    def voice_loop(self):
        import voice
        sounds = [voice.read_wav(p["path"]) for p in self.phrases]
        i = 0
        while not self.end.is_set():
            began = time.perf_counter()
            self.replies.append(self.one_request(self.phrases[i % len(sounds)], sounds[i % len(sounds)]))
            i += 1
            self.end.wait(max(0.0, self.a.every - (time.perf_counter() - began)))

    def one_request(self, phrase, sound):
        """From the last sample of the sentence to the reply. The clock starts when the finished recording is handed over."""
        t0 = time.perf_counter()
        heard, stt_s = self.voice.transcribe(sound)
        row = dict(at=t0, said=phrase["text"], heard=heard, stt_s=stt_s, ttft_s=None, model_s=None, tts_s=None, error="")
        c = before_model(heard)
        if c:
            route, got = "command.py", (c.action, c.thing)
        else:
            m = ask(self.url, heard, self.name, self.a.temperature)
            row.update(ttft_s=m["ttft_s"], model_s=m["total_s"], error=m["error"])
            if m["valid"]:
                route, got = "model", checked(heard, m["action"], m["thing"])
            else:
                c = command.parse(heard)
                route, got = "command.py, no answer from the model", (c.action, c.thing)
        if self.a.tts_cmd:
            row["tts_s"] = speak(self.a.tts_cmd, reply_for(*got))
        row.update(route=route, got=got, right=got == phrase["want"], seconds=time.perf_counter() - t0)
        return row

    def run(self, seconds):
        self.t0 = time.perf_counter()
        for name, loop in (("camera", self.camera_loop), ("segmentation", self.detector_loop), ("speech and language model", self.voice_loop)):
            self.guard(name, loop)
        told = self.t0
        try:
            while not self.end.is_set() and time.perf_counter() - self.t0 < seconds:
                self.end.wait(0.25)
                now = time.perf_counter()
                if now - (self.camera_times[-1] if self.camera_times else self.t0) > self.a.camera_silence:
                    self.failed.append(f"camera: no frame for {self.a.camera_silence:g} s")
                    break
                if now - told > 60:
                    told = now
                    print(f"  {(now - self.t0) / 60:4.0f} min   {rate(self.seg_times, now - 60, now):.1f} frames a second   {len(self.replies)} replies", flush=True)
        except KeyboardInterrupt:
            self.failed.append("stopped by hand")
        self.t1 = time.perf_counter()
        self.end.set()


def rate(times, t0, t1):
    return sum(t0 <= t < t1 for t in list(times)) / max(1e-9, t1 - t0)


def windows(times, t0, t1, width):
    """Frames a second in each whole window of the run."""
    n = int((t1 - t0) // width)
    counts, _ = np.histogram(list(times), bins=t0 + width * np.arange(n + 1)) if n else ([], None)
    return [float(c) / width for c in counts]


def run_load(a):
    folder = new_folder("load", a.demo)
    seconds = 60 * a.minutes
    if a.demo:
        phrases = load_phrases()
        voice_model, detector, camera = StandInVoice(phrases), load_detector(a), StandInCamera(a.demo_fault)
    else:
        import oak
        import voice
        phrases = load_phrases()
        detector = load_detector(a)
    weights = describe_weights(detector)
    if not a.tts_cmd:
        print("  TEXT TO SPEECH IS NOT INCLUDED: no --tts-cmd was given, so reply times end when the words of the reply are ready.")
    telemetry = Telemetry(**a.telemetry)
    server = None
    closers = []
    try:
        name = a.models[0][0] if a.models else a.name
        if a.models:
            server = Server(a.server_bin, name, a.models[0][1], a.port, os.path.join(folder, f"server_{name}.log"), a.context)
            print(f"  {name} loaded in {server.load_s:.1f} s")
        url = server.url if server else a.url
        if not a.demo:
            voice_model = voice.Voice(a.engine)
            print(f"  {a.engine} loaded in {voice_model.load_s:.1f} s")
            camera = oak.OakCamera(size=(1024, 768), fps=a.camera_fps)
        closers.append(camera.close)
        # Once through everything before the clock starts: the first call of each is slow and is not what is being asked.
        rgb, _ = camera.frame()
        for _ in range(3):
            detector.detect_all(rgb)
        voice_model.transcribe(np.zeros(16000, np.float32))
        first = ask(url, "Good morning.", name, a.temperature, 60)
        if first["error"]:
            raise SystemExit(f"The language model does not answer. {first['error']}")
        if a.tts_cmd and speak(a.tts_cmd, "Ready.") is None:
            raise SystemExit("--tts-cmd made no sound file. It must contain {text} and {out}, and write a WAV file to {out}.")
        if a.demo_fault == "server":
            threading.Timer(seconds / 2, server.stop).start()
        run = Load(camera, detector, voice_model, url, name, phrases, a)
        print(f"  running for {a.minutes:g} minutes, a request every {a.every:g} s (Ctrl-C ends early and still reports)", flush=True)
        run.run(seconds)
        seen = telemetry.summary(run.t0, run.t1)
    finally:
        for c in closers:
            c()
        if server:
            server.stop()
        telemetry.stop()
    ran = run.t1 - run.t0
    replies = [r for r in run.replies if r["at"] + r["seconds"] <= run.t1]         # one cut off by the end of the run says nothing
    wide = 10.0 if ran >= 60 else 2.0
    slow = windows(run.seg_times, run.t0, run.t1, wide)
    by_model = [r["seconds"] for r in replies if r["route"] == "model"]
    direct = [r["seconds"] for r in replies if r["route"] == "command.py"]
    fallback = [r for r in replies if r["route"].startswith("command.py,")]
    tts_failed = sum(r["tts_s"] is None for r in replies) if a.tts_cmd else 0
    out = dict(
        what="perception/jetson_bench.py load", computer=about_this_computer(a.demo), minutes_asked=a.minutes, minutes_run=round(ran / 60, 2), ended_early=run.failed,
        weights=weights, speech_engine=a.engine, language_model=name, image_size=a.imgsz, camera_size="1024x768", camera_fps_asked=a.camera_fps,
        fps=dict(camera=round(rate(run.camera_times, run.t0, run.t1), 2), segmentation=round(rate(run.seg_times, run.t0, run.t1), 2),
                 slowest_window=round(min(slow), 2) if slow else None, window_s=wide, segmentation_ms_median=round(float(np.median(run.seg_ms)), 1) if run.seg_ms else None,
                 frame_age_ms_p95=round(float(np.percentile(run.ages, 95)), 1) if run.ages else None),
        reply=dict(text_to_speech_included=bool(a.tts_cmd), requests=len(replies), through_the_model=len(by_model), median_ms=ms(by_model), p95_ms=ms(by_model, 95), worst_ms=ms(by_model, 100),
                   over_target=sum(s > MAX_REPLY_S for s in by_model), without_the_model_p95_ms=ms(direct, 95), speech_to_text_ms_median=ms([r["stt_s"] for r in replies]),
                   first_token_ms_median=ms([r["ttft_s"] for r in replies]), model_ms_median=ms([r["model_s"] for r in replies]), text_to_speech_ms_median=ms([r["tts_s"] for r in replies]),
                   text_to_speech_failed=tts_failed, model_gave_no_answer=len(fallback), right_command=sum(r["right"] for r in replies)),
        board=seen, requests=[{**r, "at": round(r["at"] - run.t0, 2)} for r in replies])
    out["targets"] = verdicts(out)
    print_load(out)
    write_log(os.path.join(folder, "log.csv"), run, telemetry)
    save(folder, out)
    return 1 if run.failed else 0


def verdicts(r):
    """Each target: met, missed, or not shown, with the figure it rests on."""
    out = {}
    m = r["board"]["memory"]
    if not m:
        out["memory"] = ("not shown", "memory was not recorded")
    else:
        text = f"peak {m['peak_gb']} GB ({m['peak_mib']} MiB) for the whole computer, target under {MAX_MEMORY_BYTES / 1e9:g} GB; swap grew {m['swap_growth_mib']} MiB"
        out["memory"] = ("met" if m["peak_mib"] * MIB < MAX_MEMORY_BYTES and m["swap_growth_mib"] <= SWAP_GROWTH_MB else "missed", text)
    f = r["fps"]
    slowest = f["slowest_window"]
    out["frame rate"] = ("not shown" if slowest is None else "met" if min(f["segmentation"], slowest) >= MIN_FPS else "missed",
                         f"{f['segmentation']} frames a second segmented, {slowest} in the slowest {f['window_s']:g} s, target {MIN_FPS:g}; the camera delivered {f['camera']}")
    s = r["reply"]
    if s["p95_ms"] is None:
        out["reply"] = ("not shown", "no request went through the language model")
    else:
        text = f"{s['median_ms']} ms median, {s['p95_ms']} ms 95th percentile, {s['worst_ms']} ms worst over {s['through_the_model']} requests; {s['over_target']} over {MAX_REPLY_S:g} s"
        if s["p95_ms"] >= 1000 * MAX_REPLY_S:
            word = "missed"
        elif not s["text_to_speech_included"]:
            word = "not shown"
            text += f". TEXT TO SPEECH NOT INCLUDED: {1000 * MAX_REPLY_S - s['p95_ms']:.0f} ms are left for it"
        elif s["text_to_speech_failed"]:
            word, text = "not shown", text + f". Text to speech failed {s['text_to_speech_failed']} times"
        else:
            word = "met"
        if s["model_gave_no_answer"]:
            word = "not shown" if word == "met" else word
            text += f". The model gave no usable answer {s['model_gave_no_answer']} times; those are not in these times"
        out["reply"] = (word, text)
    if r["ended_early"] or r["minutes_run"] < 0.98 * r["minutes_asked"]:
        out = {k: ("missed" if w == "missed" else "not shown", t + ". The run was cut short") for k, (w, t) in out.items()}
    return out


def print_load(r):
    print(f"\nRan {r['minutes_run']} of {r['minutes_asked']:g} minutes")
    for why in r["ended_early"]:
        print(f"  ENDED EARLY: {why}")
    for k, (word, text) in r["targets"].items():
        print(f"  {k:11s} {word.upper():9s}  {text}")
    s, b = r["reply"], r["board"]
    print(f"  in a reply: speech to text {s['speech_to_text_ms_median']} ms, first token {s['first_token_ms_median']} ms, whole answer {s['model_ms_median']} ms, "
          f"text to speech {s['text_to_speech_ms_median'] if s['text_to_speech_included'] else 'NOT INCLUDED'} (medians)")
    if s["without_the_model_p95_ms"] is not None:
        print(f"  a stop, which skips the model: {s['without_the_model_p95_ms']} ms 95th percentile")
    print(f"  {s['right_command']} of {s['requests']} requests became the right command; the model gave no usable answer {s['model_gave_no_answer']} times and command.py answered")
    print("  not in any reply time: the microphone, and the pause a live listener waits through to know that the sentence is over")
    if b["memory"]:
        print(f"  memory {b['memory']['first_minute_mib']} MiB at the start, {b['memory']['last_minute_mib']} MiB at the end")
    if b["temperature_c"]:
        k = max(b["temperature_c"], key=lambda k: b["temperature_c"][k]["peak"])
        t = b["temperature_c"][k]
        print(f"  hottest sensor {k}: {t['start']} C at the start, {t['peak']} C peak, {t['end']} C at the end")
    if b["power_w"]:
        print("  power " + ", ".join(f"{k} {v['mean']} W mean, {v['peak']} W peak" for k, v in b["power_w"].items()))
    if not b["temperature_c"] or not b["power_w"]:
        print("  temperature or power was NOT RECORDED")


def write_log(path, run, telemetry):
    """One row a second: frame rates over that second, memory, temperatures, power, and any reply that finished in it."""
    memory, board, replies = list(telemetry.memory), list(telemetry.board), list(run.replies)
    temps = sorted({k for _, b in board for k in b["temps"]})
    rails = sorted({k for _, b in board for k in b["power"]})

    def last(rows, t):
        return next((r for r in reversed(rows) if t - 3 <= r[0] <= t), None)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["second", "camera_fps", "segmentation_fps", "memory_mib", "swap_mib", "gpu_pct", *[k + "_c" for k in temps], *[k + "_mw" for k in rails], "reply_ms", "reply_route"])
        cam, seg = (np.histogram(list(x), bins=run.t0 + np.arange(int(run.t1 - run.t0) + 2))[0] for x in (run.camera_times, run.seg_times))
        for s in range(int(run.t1 - run.t0)):
            t = run.t0 + s + 1
            m, b = last(memory, t), last(board, t)
            b = b[1] if b else dict(gpu_pct=None, temps={}, power={})
            done = [r for r in replies if t - 1 <= r["at"] + r["seconds"] < t]
            w.writerow([s + 1, cam[s], seg[s], round(m[1]) if m else "", round(m[2]) if m else "", b["gpu_pct"], *[b["temps"].get(k, "") for k in temps],
                        *[b["power"].get(k, "") for k in rails], ms([done[-1]["seconds"]]) if done else "", done[-1]["route"] if done else ""])


# ---------------------------------------------------------------- files

def new_folder(mode, demo):
    os.makedirs(OUT, exist_ok=True)
    base = os.path.join(OUT, time.strftime("%Y%m%d_%H%M%S_") + mode + ("_DEMO" if demo else ""))
    for n in range(1, 100):                                       # two runs begun in the same second must not share a folder
        folder = base if n == 1 else f"{base}_{n}"
        try:
            os.mkdir(folder)
            return folder
        except FileExistsError:
            pass
    raise SystemExit(f"Cannot make a results folder at {base}")


def save(folder, results):
    if results["computer"]["demo"]:
        results = {"DEMO": "stand-ins for the server, the camera, the models and the board's sensors: every number in this file is made up", **results}
    path = os.path.join(folder, "results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    print(f"\n{'DEMO: every number above is made up. ' if results['computer']['demo'] else ''}Wrote {os.path.relpath(path)}")


# ---------------------------------------------------------------- stand-ins, for --demo only

class StandInCamera:
    """Random pixels at 15 frames a second, in oak.OakCamera's shape."""

    def __init__(self, fault=None):
        self.n, self.fault, self.rng = 0, fault, np.random.default_rng(1)
        self.rgb, self.depth = self.rng.integers(0, 255, (768, 1024, 3), np.uint8), np.ones((768, 1024), np.float32)

    def frame(self):
        self.n += 1
        if self.fault == "camera" and self.n > 40:
            raise RuntimeError("stand-in: the USB cable came out")
        if self.fault == "camera-silent" and self.n > 40:
            time.sleep(3600)
        time.sleep(1 / 15)
        return self.rgb, self.depth

    def close(self):
        pass


class StandInDetector:
    """detect.Detector's shape, 45 ms a frame, with the open-vocabulary words or the COCO names."""

    def __init__(self, kind):
        self.kind = kind
        coco = {i: t.coco for i, t in enumerate(THINGS) if t.coco}
        self.label_text = dict(enumerate(p for t in THINGS for p in t.prompts)) if kind == "open" else {**coco, 99: "scissors"}
        self.label_thing = {i: t.name for t in THINGS for i, n in self.label_text.items() if n == t.coco or n in t.prompts}
        self.model = argparse.Namespace(names=self.label_text, task="segment")
        self.path = f"(stand-in, {'yoloe-26s-seg.pt' if kind == 'open' else 'yolo26s-seg.pt'})"

    def detect_all(self, rgb):
        time.sleep(0.045)
        return []


class StandInVoice:
    """Knows what was said by the sound itself, so the real WAV files are still read. 150 ms a phrase."""

    def __init__(self, phrases):
        import voice
        self.said = {voice.read_wav(p["path"]).tobytes(): p["text"] for p in phrases}

    def transcribe(self, samples):
        time.sleep(0.15)
        return self.said.get(samples.tobytes(), ""), 0.15


def stand_in_server(argv):
    """Speaks llama-server's protocol for the calls made here. Answers with command.py's word list; the one called
    'granite' gets some deliberately wrong, so that the grading has something to grade. Refuses to be sent a stop."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    if "--help" in argv:
        print("--reasoning --cache-ram --ctx-checkpoints --checkpoint-min-step")
        return 0
    if "--version" in argv:
        print("version: stand-in, not llama.cpp")
        return 0
    name = argv[argv.index("--alias") + 1]
    ready = time.time() + 0.5

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def answer(self, code, body):
            self.send_response(code)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            self.answer(*((200, {"status": "ok"}) if time.time() > ready else (503, {"error": {"message": "Loading model"}})))

        def do_POST(self):
            asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = asked["messages"][-1]["content"]
            c = command.parse(text)
            if c.action == "stop" or asked["chat_template_kwargs"]["enable_thinking"] or asked["response_format"]["json_schema"]["schema"] != schema():
                return self.answer(400, {"error": {"message": f"stand-in: this request should never have been sent: {text!r}"}})
            action, thing = c.action or NONE, c.thing or NONE
            if name == "granite" and "umbrella" in text:
                action, thing = "fetch", "bottle"
            if name == "granite" and "coffee" in text:
                action, thing = "find", "cup"
            words = json.dumps({"action": action, "object": thing})
            if name == "granite" and "scissors" in text:
                words = "scissors"                                    # what a server without the schema could return
            self.send_response(200)
            self.end_headers()
            time.sleep(0.03)
            parts = [words[i:i + 6] for i in range(0, len(words), 6)]
            self.event({"choices": [{"delta": {"role": "assistant", "content": None}}]})
            for p in parts:
                time.sleep(0.004)
                self.event({"choices": [{"delta": {"content": p}}]})
            self.event({"choices": [], "timings": {"prompt_n": 20, "cache_n": 400, "predicted_n": len(parts), "predicted_ms": 4.0 * len(parts)}})
            self.wfile.write(b"data: [DONE]\n\n")

        def event(self, body):
            self.wfile.write(b"data: " + json.dumps(body).encode() + b"\n\n")
            self.wfile.flush()
    ThreadingHTTPServer(("127.0.0.1", int(argv[argv.index("--port") + 1])), Handler).serve_forever()
    return 0


def stand_in_tegrastats(meminfo):
    """Lines in tegrastats' format and a file in /proc/meminfo's, with made-up, slowly rising figures."""
    n = 0
    while True:
        used = 4_800_000 + 20_000 * min(n, 20)
        with open(meminfo + ".new", "w") as f:
            f.write(f"MemTotal: 7802880 kB\nMemFree: 300000 kB\nMemAvailable: {7802880 - used} kB\nSwapTotal: 3901440 kB\nSwapFree: 3901440 kB\n")
        os.replace(meminfo + ".new", meminfo)
        c = 48 + 0.2 * min(n, 60)
        print(f"12-24-2026 10:00:{n % 60:02d} RAM {used // 1024}/7620MB (lfb 4x4MB) SWAP 0/3810MB (cached 0MB) CPU [12%@1510,8%@1510,off,off] EMC_FREQ 0% GR3D_FREQ {60 + n % 30}% "
              f"cv0@-256C cpu@{c:.1f}C/{c:.1f}C soc2@{c - 1:.1f}C gpu@{c + 1:.1f}C tj@{c + 1.5:.1f}C VDD_IN {14000 + 50 * (n % 9)}mW/14000mW/14400mW VDD_CPU_GPU_CV 6000mW/6000mW/6000mW VDD_SOC 3000mW/3000mW", flush=True)
        n += 1
        time.sleep(0.5)


def set_up_demo(a):
    """Point a run at the stand-ins. The program's own code is the same from here on."""
    d = tempfile.TemporaryDirectory()
    atexit.register(d.cleanup)
    me = [sys.executable, os.path.abspath(__file__)]
    a.keep = d
    a.server_bin = me + ["_server"]
    a.models = []
    for name in ("nemotron", "granite") if a.mode == "models" else ("nemotron",):
        path = os.path.join(d.name, name + ".gguf")
        Path(path).write_bytes(b"stand-in")
        a.models.append((name, path))
    with socket.socket() as s:                      # any free port: a real server may be running on the usual one
        s.bind(("127.0.0.1", 0))
        a.port = s.getsockname()[1]
    meminfo = os.path.join(d.name, "meminfo")
    a.telemetry = dict(meminfo=meminfo, tegrastats=me + ["_tegrastats", meminfo])
    a.settle, a.every, a.camera_silence = 1.5, 0.8, 3.0
    if a.minutes is None:
        a.minutes = 0.2


def main():
    if sys.argv[1:2] == ["_server"]:
        return stand_in_server(sys.argv[2:])
    if sys.argv[1:2] == ["_tegrastats"]:
        return stand_in_tegrastats(sys.argv[2])
    sys.stdout.reconfigure(encoding="utf-8")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))             # so the server started here is stopped here
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", nargs="?", choices=("models", "load", "weights"))
    ap.add_argument("--demo", action="store_true", help="stand-ins for the server, camera, models and sensors; runs on any computer; numbers are made up")
    ap.add_argument("--demo-fault", choices=("camera", "camera-silent", "server"), help="with load --demo: break this part way through")
    g = ap.add_argument_group("the language model")
    g.add_argument("--server-bin", default="llama-server", help="llama.cpp's llama-server")
    g.add_argument("--model", action="append", default=[], metavar="NAME=FILE.gguf", help="models: once for each model; load: one")
    g.add_argument("--url", help="use a llama.cpp server that is already running instead, e.g. http://127.0.0.1:8080")
    g.add_argument("--name", default="model", help="with --url: what to call it (its --alias)")
    g.add_argument("--port", type=int, default=8093)
    g.add_argument("--context", type=int, default=4096)
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--repeats", type=int, default=3, help="models: times through the whole list (default 3, for steadier times)")
    g = ap.add_argument_group("load")
    g.add_argument("--minutes", type=float, default=None, help="default 30")
    g.add_argument("--every", type=float, default=10.0, help="seconds between spoken requests")
    g.add_argument("--engine", default="whisper-tiny.en", help="speech to text, a name from voice.py")
    g.add_argument("--camera-fps", type=int, default=15)
    g.add_argument("--tts-cmd", help='a text-to-speech command that writes a WAV file, with {text} and {out} in it; without one, reply times leave speech out')
    g = ap.add_argument_group("segmentation")
    g.add_argument("--weights", help="default: yoloe-26s-seg.pt in CHASE_MODELS, as detect.py")
    g.add_argument("--allow-download", action="store_true", help="let Ultralytics fetch missing weights")
    g.add_argument("--imgsz", type=int, default=640)
    g.add_argument("--device", default="0", help="0 is the graphics chip; cpu")
    a = ap.parse_args()
    if a.demo and a.mode is None:
        code = 0
        for mode in ("weights", "models", "load"):
            print(f"\n=== {mode} (DEMO) ===", flush=True)
            code |= subprocess.run([sys.executable, os.path.abspath(__file__), mode, *sys.argv[1:]]).returncode
        return code
    if a.mode is None:
        ap.error("choose models, load or weights, or give --demo")
    a.telemetry, a.settle, a.camera_silence = {}, 5.0, 10.0
    a.models = []
    if a.demo:
        set_up_demo(a)
    elif a.mode != "weights":
        for m in a.model:
            name, _, path = m.partition("=")
            path = os.path.abspath(os.path.expanduser(path))
            if not re.fullmatch(r"[\w.-]+", name) or not os.path.isfile(path):
                ap.error(f"--model {m}: want NAME=FILE.gguf, and the file must exist")
            a.models.append((name, path))
        if bool(a.models) == bool(a.url) or a.mode == "load" and len(a.models) > 1:
            ap.error("give --url, or --model (load takes one)")
        a.server_bin = [os.path.expanduser(a.server_bin)]
        if a.models and not shutil.which(a.server_bin[0]):
            ap.error(f"no llama-server at {a.server_bin[0]}: name it with --server-bin")
    if a.minutes is None:
        a.minutes = 30.0
    return {"models": run_models, "load": run_load, "weights": run_weights}[a.mode](a)


if __name__ == "__main__":
    sys.exit(main())
