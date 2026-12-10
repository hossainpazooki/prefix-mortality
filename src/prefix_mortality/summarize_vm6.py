"""Adapters on V: recompute every request of a run from what is on disk, and refuse on any disagreement.

Nothing here talks to an engine. A run is one cell on one freshly started server: the controls of the
family `qwen06` (config/vq06.toml), or one hypothesis of config/vm6.toml. Its records are events in
order: adapter loads, the hashes of a work folder's files, and requests. A request's block key is
read from the loads before it: the base model's, or ("lora", name, path) for an adapter, where the
path is the label the driver recorded (a folder under the adapter or work folder, never a full path).

Every request's counters follow ONE rule. For a request under key k with n prompt
tokens:

  c        the longest common token prefix with any earlier prompt of the run under the same key
  cached   = floor(min(c, n - 1) / B) * B
  created  = floor(n / B) * B - cached

so a change of identity gives c = 0 by the key, and a fresh nonce gives c = the template head, which
is under B. The driver stores the prediction before it sends; this module recomputes it from the
stored token ids and refuses a record that carries another value.

Outputs are compared by the registered check (config/vq06.toml [check]): EQUAL when the token ids at
every position are equal and every output log probability agrees within `equal_within`; DIFFER when
an id differs or, the ids coinciding, the largest gap is at least `differ_at_least`; NEITHER in
between. A list that is missing or shorter than `positions` is NOT MEASURABLE.

Per kind (STEPS gives each trial's requests in order):
  controls  write, read, scramble under base, meow and woof (the V controls' rules, through the one rule, and
            the scramble within the length tolerance), and the adapter-applied check: one set of bytes
            under base, meow, woof and a second name on Meow's path; the first three differ pairwise,
            the twin equals meow. Anything else is a failed control.
  edit      a base request and one word replaced, under meow (vm1's sites).
  switch    the same bytes under p, then q, then p again.
  twin      the same bytes under meow, the twin, meow again.
  path      pet loaded from Meow's path: a before-check (pet equals meow, differs from woof); write,
            read; an in-place reload from Woof's path; the counted request; an after-check; an
            in-place reload back to Meow's path; the return request. The crossed reading of the
            counted counter (0 / full) against the after-check (pet matches Woof / Meow) is reported;
            only (0, Woof) matches. An after-check matching neither is NOT MEASURABLE.
  stale     a work folder holding Meow's files, pet loaded from it: a before-check; write, read; the
            files overwritten with Woof's and an in-place reload from the same folder; the counted
            request; an after-check that must find Woof (else NOT MEASURABLE: the reload did not take
            effect); then the same bytes under meow cold, meow again, woof cold (gap-cold, gap-hit,
            gap-cold). The gap row compares the counted request's first-token log probability with
            those reads; it carries no verdict.

The KV pool (config/vq06.toml [kv]). A request the rule predicts a hit for reads blocks its source
stored: the latest earlier request under the same key that shares the cached tokens, the last to
store or touch them. The requests sent between the two allocate at most ceil((n + max_tokens) / B)
blocks each, from their stored token counts and bodies; their sum must be at most `budget_blocks`, and
no request may hold more than `blocks_per_request`, the ceiling the budget subtracts for the source.
A trial over either is NOT MEASURABLE, with the numbers. Every record carries the pool the driver read
from the server's log, and it must be the registered `cache_tokens`.

A run's outcome: for the controls PASS, FAILED CONTROL or NOT MEASURABLE; for a hypothesis ALL
MATCH, MISMATCH or NOT MEASURABLE. Any NOT MEASURABLE trial makes the run NOT MEASURABLE; otherwise
any trial that does not match makes it FAILED CONTROL or MISMATCH. A field the server did not report
is never read as zero. A verdict on a hypothesis is stated by a ledger entry from the outcome.
"""
import argparse
import json
import sys
from pathlib import Path

from prefix_mortality import REPO_ROOT
from prefix_mortality.config import (VCheck, VKv, load_controls_config, load_vllm_config, load_vm6_config,
                                     load_vq06_config)
from prefix_mortality.hashing import sha256_text_file
from prefix_mortality.record import load_request, read
from prefix_mortality.summarize_vcontrols import FIELDS, _lcp

TWIN = "meow-twin"
_CHECK_STEPS = ("applied", "before", "after")
_ONE_TOKEN_WITH_LOGPROBS = ("counted", "gap-cold", "gap-hit")      # stale only

STEPS: dict[str, tuple[tuple[str, str], ...]] = {
    "controls": (("write", "base"), ("read", "base"), ("scramble", "base"),
                 ("write", "meow"), ("read", "meow"), ("scramble", "meow"),
                 ("write", "woof"), ("read", "woof"), ("scramble", "woof"),
                 ("applied", "base"), ("applied", "meow"), ("applied", "woof"), ("applied", "twin")),
    "edit": (("base", "meow"), ("edited", "meow")),
    "switch": (("first", "p"), ("second", "q"), ("again", "p")),
    "twin": (("first", "meow"), ("second", "twin"), ("again", "meow")),
    "path": (("before", "pet"), ("before", "meow"), ("before", "woof"), ("write", "pet"), ("read", "pet"),
             ("counted", "pet"), ("after", "pet"), ("after", "meow"), ("after", "woof"), ("return", "pet")),
    "stale": (("before", "pet"), ("before", "meow"), ("before", "woof"), ("write", "pet"), ("read", "pet"),
              ("counted", "pet"), ("after", "pet"), ("after", "meow"), ("after", "woof"),
              ("gap-cold", "meow"), ("gap-hit", "meow"), ("gap-cold", "woof")),
}
_APPLIED_EXPECTED = {("base", "meow"): "differ", ("base", "woof"): "differ", ("meow", "woof"): "differ",
                ("meow", "twin"): "equal"}
_BEFORE_EXPECTED = {("pet", "meow"): "equal", ("pet", "woof"): "differ"}


def pet(trial: int) -> str:
    return f"pet-{trial}"


def request_shape(kind: str, step: str, check: VCheck) -> tuple[int | None, bool]:
    """(max_tokens, logprobs) of a step: a check reads `positions` tokens with log probabilities; the
    stale cell's counted and gap reads one token with them; every other request is the controls' own
    (max_tokens from config/controls.toml, None here: not checked) without log probabilities."""
    if step in _CHECK_STEPS:
        return check.positions, True
    if kind == "stale" and step in _ONE_TOKEN_WITH_LOGPROBS:
        return 1, True
    return None, False


def _group(kind: str, step: str, role: str) -> str | None:
    """Steps that send the same prompt within one trial share a group."""
    if kind == "controls":
        return f"x-{role}" if step in ("write", "read") else "y" if step == "applied" else None
    if kind == "edit":
        return None
    return {"before": "y", "after": "z"}.get(step, "x")


def predict(earlier: list[tuple[list, list[int]]], key: list, ids: list[int], block: int) -> dict:
    """The one rule: what the driver stores before it sends a request, and what is recomputed here."""
    n = len(ids)
    c = max((_lcp(ids, e) for k, e in earlier if k == key), default=0)
    cached = (min(c, n - 1) // block) * block
    return {"c": c, "cached": cached, "created": (n // block) * block - cached}


def source_of(earlier: list[tuple[list, list[int]]], key: list, ids: list[int], cached: int) -> int | None:
    """The index of a hit's source in `earlier`: the latest request under the same key that shares at
    least the cached tokens, the last to store or touch the blocks the hit reads. None for no hit."""
    if not cached:
        return None
    return max(j for j, (k, e) in enumerate(earlier) if k == key and _lcp(ids, e) >= cached)


def spans(seq: list[tuple[list, list[int]]], block: int) -> list[tuple[int, int, int]]:
    """(hit, source, requests sent between them) for every request of `seq` the one rule predicts a
    hit for; the gate's budget test counts these against the registered budget."""
    out = []
    for i, (key, ids) in enumerate(seq):
        j = source_of(seq[:i], key, ids, predict(seq[:i], key, ids, block)["cached"])
        if j is not None:
            out.append((i, j, i - j - 1))
    return out


def blocks_held(n: int, max_tokens: int, block: int) -> int:
    """The most blocks one request holds: its prompt and every token it may generate."""
    return -(-(n + max_tokens) // block)


def judge(a: list[dict] | None, b: list[dict] | None, check: VCheck) -> str:
    if a is None or b is None or len(a) != check.positions or len(b) != check.positions:
        return "unmeasurable"
    if [p["id"] for p in a] != [p["id"] for p in b]:
        return "differ"
    gap = max(abs(p["logprob"] - q["logprob"]) for p, q in zip(a, b))
    if gap <= check.equal_within:
        return "equal"
    return "differ" if gap >= check.differ_at_least else "neither"


def crossed(cached: int, n: int, block: int, after: str) -> list[str]:
    counter = "0" if cached == 0 else "full" if cached == ((n - 1) // block) * block else "other"
    return [counter, after]


def _lp_of(gen: list[dict] | None, token: int) -> float | None:
    if not gen:
        return None
    first = gen[0]
    if first["id"] == token:
        return first["logprob"]
    return next((t["logprob"] for t in first["top"] if t["id"] == token), None)


def _gap(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else round(abs(a - b), 9)


def gap_row(stale, meow_cold, meow_hit, woof_cold) -> dict:
    """The gap row, descriptive: at the first generated token, the stale read's chosen token's log probability
    against meow cold and woof cold on the same bytes, beside the floor of meow hit against meow cold.
    No verdict, no label: the stale read is a hybrid of old blocks and new weights."""
    token = stale[0]["id"] if stale else None
    hit_token = meow_hit[0]["id"] if meow_hit else None
    lp = _lp_of(stale, token) if token is not None else None
    return {"token": token,
            "gap_to_meow_cold": _gap(lp, _lp_of(meow_cold, token)) if token is not None else None,
            "gap_to_woof_cold": _gap(lp, _lp_of(woof_cold, token)) if token is not None else None,
            "floor_meow_hit_to_cold": (_gap(_lp_of(meow_hit, hit_token), _lp_of(meow_cold, hit_token))
                                       if hit_token is not None else None)}


def _judgements(reqs: dict, step: str, pairs, check: VCheck) -> dict:
    return {f"{a}|{b}": judge(reqs[(step, a)]["generated"], reqs[(step, b)]["generated"], check) for a, b in pairs}


def _after_match(j: dict) -> str | None:
    if j["pet|woof"] == "equal" and j["pet|meow"] == "differ":
        return "Woof"
    if j["pet|meow"] == "equal" and j["pet|woof"] == "differ":
        return "Meow"
    return None


def _files_ok(files: list[dict], pins: dict | None) -> list[str]:
    if pins is None:
        return []
    want = {"before-load": pins.get("meow"), "after-overwrite": pins.get("woof")}
    out = []
    for stage, expected in want.items():
        got = [f for f in files if f.get("stage") == stage]
        if len(got) != 1 or {x["name"]: x["sha256"] for x in got[0]["files"]} != expected:
            out.append(f"the work folder's files {stage} are not the pinned {'meow' if stage == 'before-load' else 'woof'} files")
    return out


def _derive(e: dict, key: list, ids: list[int], pred: dict) -> dict:
    o = e.get("observed") or {}
    return {"step": e["step"], "role": e["role"], "identity": e["identity"], "n": len(ids), "c": pred["c"],
            "predicted_cached": pred["cached"], "predicted_created": pred["created"],
            "observed_prompt": o.get("usage_prompt_tokens"), "observed_cached": o.get("usage_cached_tokens"),
            "observed_created": o.get("usage_created_cache_tokens"),
            "missing": [f for f in FIELDS if o.get(f) is None], "generated": e.get("generated"), "ids": ids}


def _judge_trial(kind: str, t: int, reqs: list[dict], files: list[dict], label, block: int, check: VCheck,
                 tolerance: int, pins: dict | None, kv: VKv) -> dict:
    failures, unmeasurable, rows = [], [], []
    by = {(d["step"], d["role"]): d for d in reqs}
    counters_match = True
    for d in reqs:
        where = f"{d['step']} {d['role']}"
        if d["blocks"] > kv.blocks_per_request:
            unmeasurable.append(f"{where}: holds {d['blocks']} blocks, over the ceiling of {kv.blocks_per_request} "
                                "a request that the KV budget rests on")
        span = d["span"]
        if span and span["allocated"] > kv.budget_blocks:
            unmeasurable.append(f"{where}: reads blocks stored by {span['source']}; the {span['between']} requests "
                                f"between allocate {span['allocated']} blocks, over the KV budget of "
                                f"{kv.budget_blocks}")
        match = None
        if d["missing"]:
            unmeasurable.append(f"{where}: {d['missing']} not reported")
        else:
            match = (d["observed_prompt"] == d["n"] and d["observed_cached"] == d["predicted_cached"]
                     and d["observed_created"] == d["predicted_created"])
            if not match:
                counters_match = False
                failures.append(f"{where}: predicted {d['predicted_cached']}/{d['predicted_created']} of n {d['n']}, "
                                f"observed {d['observed_cached']}/{d['observed_created']} of n {d['observed_prompt']}")
        rows.append({k: d[k] for k in ("step", "role", "identity", "n", "c", "predicted_cached", "predicted_created",
                                       "observed_prompt", "observed_cached", "observed_created")} | {"match": match})
    hits = [d["span"] for d in reqs if d["span"]]
    out = {"trial": t, "label": label, "requests": rows, "checks": {}, "crossed": None, "gap": None,
           "kv": {"most_between": max((s["between"] for s in hits), default=0),
                  "most_allocated": max((s["allocated"] for s in hits), default=0),
                  "largest_request": max(d["blocks"] for d in reqs)},
           "failures": [], "unmeasurable": unmeasurable, "match": None}
    if kind == "controls":
        for role in ("base", "meow", "woof"):
            w, s = by[("write", role)], by[("scramble", role)]
            if abs(s["n"] - w["n"]) > tolerance:
                failures.append(f"scramble {role}: {s['n']} tokens against the write's {w['n']}, beyond {tolerance}")
        out["checks"] = _judgements(by, "applied", _APPLIED_EXPECTED, check)
        for (a, b), want in _APPLIED_EXPECTED.items():
            got = out["checks"][f"{a}|{b}"]
            if got == "unmeasurable":
                unmeasurable.append(f"applied {a}|{b}: an output of {check.positions} positions was not reported")
            elif got != want:
                failures.append(f"applied {a}|{b}: {got}, registered {want}")
        out["failures"] = failures
        out["match"] = None if unmeasurable else not failures
        return out
    if kind in ("path", "stale"):
        before = _judgements(by, "before", _BEFORE_EXPECTED, check)
        after = _judgements(by, "after", (("pet", "woof"), ("pet", "meow")), check)
        out["checks"] = {f"before {k}": v for k, v in before.items()} | {f"after {k}": v for k, v in after.items()}
        if any(before[f"{a}|{b}"] != want for (a, b), want in _BEFORE_EXPECTED.items()):
            unmeasurable.append(f"before-check: pet|meow {before['pet|meow']}, pet|woof {before['pet|woof']}; "
                                "registered equal, differ")
        side = _after_match(after)
        if kind == "path":
            c = by[("counted", "pet")]
            if side is None:
                unmeasurable.append(f"after-check: pet|woof {after['pet|woof']}, pet|meow {after['pet|meow']}; "
                                    "pet matches neither adapter")
            elif c["observed_cached"] is not None:
                out["crossed"] = crossed(c["observed_cached"], c["n"], block, side)
                if out["crossed"] != ["0", "Woof"]:
                    failures.append(f"crossed reading {out['crossed']}; only ['0', 'Woof'] is registered")
        else:
            if side != "Woof":
                unmeasurable.append(f"after-check: pet|woof {after['pet|woof']}, pet|meow {after['pet|meow']}; "
                                    "the reload did not take effect")
            unmeasurable.extend(_files_ok(files, pins))
            out["gap"] = gap_row(by[("counted", "pet")]["generated"], by[("gap-cold", "meow")]["generated"],
                                 by[("gap-hit", "meow")]["generated"], by[("gap-cold", "woof")]["generated"])
    out["failures"] = failures
    out["match"] = None if unmeasurable else (counters_match and not failures)
    return out


def evaluate_trials(events: list[dict], requests_dir: Path, kind: str, block: int, check: VCheck, *, served: str,
                    tolerance: int, kv: VKv, pins: dict | None = None) -> list[dict]:
    """Every trial of one run from its events, in order. Raises on a record that disagrees with the
    loads, the stored requests or the recomputed prediction, or whose body sets no max_tokens."""
    if kind not in STEPS:
        raise ValueError(f"unknown kind {kind!r}; known: {sorted(STEPS)}")
    seqs = [e.get("seq") for e in events]
    if seqs != list(range(1, len(events) + 1)):
        raise ValueError("records are not numbered 1, 2, 3, ... in order")
    paths: dict[str, str] = {}
    earlier: list[tuple[list, list[int]]] = []
    held: list[int] = []                   # blocks each request of the run holds, in order
    names: list[str] = []                  # "trial t step role" of each, in order
    trials: dict[int, dict] = {}
    for e in events:
        t = e.get("trial")
        if not isinstance(t, int) or t < 0:
            raise ValueError(f"record {e['seq']} names no trial")
        slot = trials.setdefault(t, {"requests": [], "files": [], "label": None})
        if e.get("event") == "load":
            if bool(e.get("inplace")) != (e["name"] in paths):
                raise ValueError(f"record {e['seq']}: an in-place load needs a loaded name, a first load a new one")
            paths[e["name"]] = e["path_label"]
            continue
        if e.get("event") == "files":
            slot["files"].append(e)
            continue
        if e.get("event") != "request" or t == 0:
            raise ValueError(f"record {e['seq']} is not a load, a files record or a request of a trial")
        identity = e["identity"]
        if identity != served and identity not in paths:
            raise ValueError(f"record {e['seq']} is sent under {identity!r}, which no load before it names")
        key = ["base"] if identity == served else ["lora", identity, paths[identity]]
        if e.get("key") != key:
            raise ValueError(f"record {e['seq']} stores the key {e.get('key')!r}; the loads before it give {key!r}")
        stored = load_request(requests_dir, e["request_sha256"])
        body = json.loads(stored["body"])
        if body.get("model") != identity:
            raise ValueError(f"record {e['seq']}: the stored body is addressed to {body.get('model')!r}, "
                             f"not {identity!r}")
        max_tokens, logprobs = request_shape(kind, e["step"], check)
        if bool(body.get("logprobs")) != logprobs or (max_tokens is not None and body.get("max_tokens") != max_tokens):
            raise ValueError(f"record {e['seq']}: the stored body's max_tokens/logprobs are not those of step "
                             f"{e['step']!r}")
        if body.get("prompt_logprobs") is not None:
            raise ValueError(f"record {e['seq']}: no request asks for prompt log probabilities")
        if not isinstance(body.get("max_tokens"), int) or isinstance(body.get("max_tokens"), bool):
            raise ValueError(f"record {e['seq']}: the stored body sets no max_tokens, so its blocks have no bound")
        ids = [tok["id"] for tok in stored["tokens"]]
        pred = predict(earlier, key, ids, block)
        src = source_of(earlier, key, ids, pred["cached"])
        earlier.append((key, ids))
        if e.get("predicted") != pred:
            raise ValueError(f"record {e['seq']} stores the prediction {e.get('predicted')!r}; recomputed {pred!r}")
        d = _derive(e, key, ids, pred)
        d["blocks"] = blocks_held(len(ids), body["max_tokens"], block)
        d["span"] = None if src is None else {"source": names[src], "between": len(held) - src - 1,
                                              "allocated": sum(held[src + 1:])}
        held.append(d["blocks"])
        names.append(f"trial {t} {e['step']} {e['role']}")
        slot["requests"].append(d)
        lab = e.get("site") or ("{}>{}".format(*e["pair"]) if e.get("pair") else None)
        slot["label"] = slot["label"] or lab
    out = []
    for t in sorted(k for k in trials if k > 0):
        reqs = trials[t]["requests"]
        steps = tuple((d["step"], d["role"]) for d in reqs)
        if steps != STEPS[kind]:
            raise ValueError(f"trial {t} sends {list(steps)}; a {kind} trial is {list(STEPS[kind])}")
        groups: dict[str, list[int]] = {}
        for d in reqs:
            g = _group(kind, d["step"], d["role"])
            if g is not None and groups.setdefault(g, d["ids"]) != d["ids"]:
                raise ValueError(f"trial {t}: {d['step']} {d['role']} does not send its group's prompt")
        out.append(_judge_trial(kind, t, reqs, trials[t]["files"], trials[t]["label"], block, check, tolerance,
                                pins, kv))
    return out


def evaluate(records: list[dict], requests_dir: Path, fam, block_sizes: tuple[int, ...], tolerance: int) -> dict:
    if not records:
        raise ValueError("no record to evaluate")
    for key in ("run_id", "cell", "kind", "family", "block_size", "served_model_name", "kv_cache_tokens"):
        if len({str(r.get(key)) for r in records}) != 1:
            raise ValueError(f"records mix values of {key}: {sorted({str(r.get(key)) for r in records})}")
    first = records[0]
    kind, block = first["kind"], first["block_size"]
    if block not in block_sizes or block != fam.block_size:
        raise ValueError(f"block size {block} is not the registered one ({fam.block_size}, of {list(block_sizes)})")
    if first["served_model_name"] != fam.served_model_name:
        raise ValueError(f"records serve {first['served_model_name']!r}; the family pins {fam.served_model_name!r}")
    if first.get("kv_cache_tokens") != fam.kv.cache_tokens:
        raise ValueError(f"records carry a KV pool of {first.get('kv_cache_tokens')} tokens; "
                         f"{fam.config_path.name} registers {fam.kv.cache_tokens}: not a registered run")
    pins = {a.name: {f.name: f.sha256 for f in a.files} for a in fam.adapters}
    trials = evaluate_trials(records, requests_dir, kind, block, fam.check, served=fam.served_model_name,
                             tolerance=tolerance, kv=fam.kv, pins=pins)
    if not trials:
        raise ValueError("no trial to evaluate")
    failures = [f"trial {t['trial']}: {m}" for t in trials for m in t["failures"]]
    unmeasurable = [f"trial {t['trial']}: {m}" for t in trials for m in t["unmeasurable"]]
    if kind == "controls":
        outcome = "NOT MEASURABLE" if unmeasurable else "FAILED CONTROL" if failures else "PASS"
    else:
        outcome = "NOT MEASURABLE" if unmeasurable else "MISMATCH" if failures else "ALL MATCH"
    return {"run_id": first["run_id"], "cell": first["cell"], "kind": kind, "family": first["family"],
            "block_size": block, "trials": trials, "matching_trials": sum(1 for t in trials if t["match"]),
            "trial_count": len(trials), "failures": failures, "unmeasurable": unmeasurable, "outcome": outcome}


def render(report: dict) -> str:
    head = (f"vm6 {report['run_id']} ({report['cell']}, block {report['block_size']}): {report['outcome']}, "
            f"{report['matching_trials']} of {report['trial_count']} trials match\n")
    lines = ["| trial | label | requests matching | checks | crossed | gap (no verdict) | KV between (blocks) | match |",
             "|---|---|---|---|---|---|---|---|"]
    for t in report["trials"]:
        ok = sum(1 for r in t["requests"] if r["match"])
        checks = ", ".join(f"{k} {v}" for k, v in t["checks"].items()) or "-"
        gap = ("-" if not t["gap"] else
               f"token {t['gap']['token']}: to meow cold {t['gap']['gap_to_meow_cold']}, to woof cold "
               f"{t['gap']['gap_to_woof_cold']}, floor {t['gap']['floor_meow_hit_to_cold']}")
        kv = f"{t['kv']['most_between']} ({t['kv']['most_allocated']})"
        lines.append(f"| {t['trial']} | {t['label'] or '-'} | {ok} of {len(t['requests'])} | {checks} | "
                     f"{t['crossed'] or '-'} | {gap} | {kv} | {t['match']} |")
    tail = "".join(f"\n{k}: {m}" for k in ("failures", "unmeasurable") for m in report[k])
    return head + "\n" + "\n".join(lines) + (tail + "\n" if tail else "")


def summarize(run_id: str, repo_root: Path = REPO_ROOT) -> tuple[dict, str]:
    controls = load_controls_config(repo_root / "config" / "controls.toml", repo_root)
    vllm = load_vllm_config(repo_root / "config" / "vllm.toml", repo_root)
    fam = load_vq06_config(repo_root / "config" / "vq06.toml", repo_root)
    cfg = load_vm6_config(repo_root / "config" / "vm6.toml", repo_root)
    current = {"controls": sha256_text_file(controls.config_path), "vllm": sha256_text_file(vllm.config_path),
               "vq06": sha256_text_file(fam.config_path)}
    if (fam.corpus_dir / f"{run_id}.jsonl").exists():
        corpus, results = fam.corpus_dir, fam.results_dir
    else:
        corpus, results = cfg.corpus_dir, cfg.results_dir
        current["vm6"] = sha256_text_file(cfg.config_path)
    records = read(corpus / f"{run_id}.jsonl")
    for r in records:
        if r.get("config_sha256") != current:
            raise ValueError(f"record {r.get('seq')} was written under a different config than the one on disk")
    rp = results / run_id / "report.json"
    if not rp.exists():
        raise ValueError(f"{rp} does not exist; the driver wrote no report for this run")
    recorded = json.loads(rp.read_text(encoding="utf-8"))
    report = evaluate(records, repo_root / "corpus" / "requests", fam, vllm.block_sizes,
                      controls.length_tolerance_tokens)
    if report != recorded:
        keys = sorted(k for k in set(report) | set(recorded) if report.get(k) != recorded.get(k))
        raise ValueError(f"recomputation does not reproduce the driver's report; differing keys: {keys}")
    return report, render(report)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m prefix_mortality.summarize_vm6")
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    try:
        report, text = summarize(a.run)
    except ValueError as e:
        print(f"SUMMARIZE_VM6 REFUSED: {e}".encode("ascii", "backslashreplace").decode("ascii"), file=sys.stderr)
        return 2
    print(text.encode("ascii", "backslashreplace").decode("ascii"))
    return 0 if report["outcome"] in ("PASS", "ALL MATCH") else 1


if __name__ == "__main__":
    sys.exit(main())
