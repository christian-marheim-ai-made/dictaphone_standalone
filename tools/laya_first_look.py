"""A first look at Laya as the command decider, on the owner's first takes (2026-09-25). Processor only.

Zero-shot: Laya has never been trained on game commands. Three probes, all on TEXT (Laya never hears audio):
  A. clean text   - every Norwegian command phrase and every must-not-fire line, typed -> which command?
  B. real text    - every distinct thing Whisper wrote for the owner's 15 takes (tiny/base/small, processor and
                    card, free mode) -> which command? Side by side with today's matcher on the same text.
  C. context      - one clear and two murky transcripts under two game states -> does the state move the answer,
                    and does it ever flip the clear one (the owner's ruling: never, at the voice level)?
Run with E:\\dictaphone\\venv-laya\\Scripts\\python.exe [catalog.toml]. It ran on 2026-09-25 against the first
command list (commit 4ae06b2) and the first takes (benchmark/commands-no-v1); the list has changed since, so a re-run
passes that list: git show 4ae06b2:fixtures/commands/commands.toml > v1.toml. Writes laya-first-look-<ts>.json there.
"""
import glob
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, r"E:\dictaphone\models\laya")
sys.path.insert(0, r"C:\Code\dictaphone\tools")

import torch  # noqa: E402

torch.set_num_threads(4)
from rl_agent_api import RLAgent  # noqa: E402
import command_bench as cb  # noqa: E402

BENCH = Path(r"C:\Code\dictaphone\benchmark\commands-no-v1")
THRESHOLD = 0.6


def say(msg):
    print(msg, flush=True)


catalog = cb.load_catalog(sys.argv[1]) if len(sys.argv) > 1 else cb.load_catalog()
commands = catalog["command"] if isinstance(catalog, dict) and "command" in catalog else catalog
options = {}
for c in commands:
    options[c["id"]] = ", ".join(c.get("no", []))
options["none"] = "not an order: talk, a question, a negated or cancelled order"
negatives = (catalog.get("negatives", {}) if isinstance(catalog, dict) else {}).get("no", [])

INSTRUCTIONS = ("A player of a strategy game speaks orders to their warband in Norwegian. The state holds what a "
                "speech recognizer wrote down; it can contain mishearings. Which order did the player give?")


def question():
    return {"cmd": {"type": "choice", "instructions": INSTRUCTIONS, "criteria": dict(options)}}


t0 = time.perf_counter()
agent = RLAgent(r"E:\dictaphone\models\laya\multilingual", device="cpu")
load_ms = round((time.perf_counter() - t0) * 1000)
say(f"Laya multilingual loaded on the processor in {load_ms} ms (4 threads)")

times = []


def ask(state):
    t = time.perf_counter()
    a = agent.system_one(state, question())["answers"]["cmd"]
    times.append((time.perf_counter() - t) * 1000)
    probs = sorted(a["probabilities"].items(), key=lambda kv: -kv[1])
    return {"choice": a["choice"], "p": probs[0][1], "runner_up": probs[1], "confidence": a["confidence"],
            "act_probability": round(a["rl_agent"]["act_probability"], 3)}


def verdict(got, p, want):
    if got == "none" or p < THRESHOLD:
        return "nothing" if want != "none" else "right"
    return "right" if got == want else "WRONG"


out = {"model": "convaiinnovations/laya@55cf4c4 multilingual", "threshold": THRESHOLD, "load_ms": load_ms}

# ---- A. clean text
say("\n== A. typed text (the command list's own phrases, and the must-not-fire lines)")
rows_a = []
for c in commands:
    for phrase in c.get("no", []):
        rows_a.append((phrase, c["id"]))
rows_a += [(n, "none") for n in negatives]
tally = {"right": 0, "WRONG": 0, "nothing": 0}
res_a = []
for text, want in rows_a:
    r = ask({"heard": text})
    v = verdict(r["choice"], r["p"], want)
    tally[v] += 1
    res_a.append({"text": text, "want": want, **r, "verdict": v})
    say(f"  {v:7} {text!r:24} want {want:10} -> {r['choice']:10} p {r['p']:.2f}  (2nd {r['runner_up'][0]} {r['runner_up'][1]:.2f})  act {r['act_probability']:.2f}")
say(f"  A: {tally}")
out["A"] = {"tally": tally, "rows": res_a}

# ---- B. what Whisper actually wrote for the owner's takes (free mode, both devices, all sizes)
say("\n== B. what Whisper wrote for your 15 takes: Laya against today's matcher, on the same text")
seen = {}
for f in sorted(glob.glob(str(BENCH / "command-bench-no-*.json"))):
    for run in json.load(open(f, encoding="utf-8"))["runs"]:
        if run["mode"] != "free":
            continue
        for x in run["rows"]:
            key = (x["heard"], x["expected"])
            seen.setdefault(key, {"heard": x["heard"], "want": x["expected"], "matcher": (x["got"], x["score"]),
                                  "count": 0})
            seen[key]["count"] += 1
lt = {"right": 0, "WRONG": 0, "nothing": 0}
mt = {"right": 0, "WRONG": 0, "nothing": 0}
res_b = []
for (heard, want), s in sorted(seen.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    mg, ms = s["matcher"]
    mv = verdict(mg, ms, want)
    if not heard:
        r = {"choice": "none", "p": 1.0, "runner_up": ("-", 0.0), "confidence": 1.0, "act_probability": 0.0}
    else:
        r = ask({"heard": heard})
    lv = verdict(r["choice"], r["p"], want)
    lt[lv] += s["count"]
    mt[mv] += s["count"]
    res_b.append({"heard": heard, "want": want, "times_heard": s["count"], "laya": {**r, "verdict": lv},
                  "matcher": {"got": mg, "score": ms, "verdict": mv}})
    say(f"  x{s['count']} want {want:8} heard {heard!r:34} | matcher {mg:10} {ms:.2f} {mv:7} | "
        f"Laya {r['choice']:10} {r['p']:.2f} {lv:7} act {r['act_probability']:.2f}")
say(f"  B, weighted by how often each text came up (90 transcripts): matcher {mt} · Laya {lt}")
out["B"] = {"matcher": mt, "laya": lt, "rows": res_b}

# ---- C. context
say("\n== C. the same words under two game states")
states = {
    "5 % health, losing": {"hero_health": "5%", "battle": "losing badly, the warband is being crushed"},
    "full health, winning": {"hero_health": "100%", "battle": "winning, the enemy is fleeing"},
}
probes = [("Angrip!", "clear attack"), ("Trekk tilbake.", "clear retreat"),
          ("Det er et langt grøt.", "murky: a 'til angrep' take that small wrote this way")]
res_c = []
for text, note in probes:
    for sname, st in states.items():
        r = ask({"heard": text, **st})
        res_c.append({"heard": text, "note": note, "state": sname, **r})
        say(f"  {text!r:24} [{sname:20}] -> {r['choice']:10} p {r['p']:.2f} (2nd {r['runner_up'][0]} {r['runner_up'][1]:.2f})  act {r['act_probability']:.2f}   ({note})")
out["C"] = res_c

out["per_question_ms"] = {"median": round(statistics.median(times)), "p90": round(sorted(times)[int(0.9 * (len(times) - 1))]),
                          "n": len(times)}
say(f"\nper question on the processor: median {out['per_question_ms']['median']} ms, p90 {out['per_question_ms']['p90']} ms, n {len(times)}")
dest = BENCH / time.strftime("laya-first-look-%Y%m%d-%H%M%S.json")
dest.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
say(f"=== RESULT === {dest}")
