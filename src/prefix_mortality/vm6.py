"""Adapters on V: the controls of the family `qwen06` and the five adapter cells, each run against one
freshly started vLLM server (config/vq06.toml gives its arguments; `serve-args` prints them).

A cell is a list of trials, and a trial is a list of actions: an adapter load (a first load, or an
in-place reload under a loaded name), a files action (the stale cell's work folder filled with one
adapter's pinned files, then hashed), and a request. One executor runs them in order and appends one
record per action. A request is rendered, tokenized and stored before it is sent, and its
prediction is computed from the stored token ids of the run's earlier requests under the same block
key; the record carries it. `summarize_vm6` states the rules and recomputes everything from disk.

Records name an adapter's folder by a label ("adapters/<folder>", "work/pet-k"), never by its full
path; the label stands for the path in the block key. No driver unloads an adapter (the pin lacks
upstream #64570's fix), so a cell's names stay loaded to its end and `--max-cpu-loras` must cover them.

The controls cell stops at the first trial that does not pass, as `vcontrols` does. A hypothesis cell
runs every trial: a prediction that is not met is a result.

`run` refuses, before it loads or sends anything, unless config/controls.toml, config/vllm.toml and
config/vq06.toml are registered (and config/vm6.toml for a hypothesis), the block size is registered
and is the hypothesis's, every pinned model and adapter file hashes to its digest, the cell's names fit
`--max-cpu-loras`, the stale cell has a work folder with no trial's folder in it yet, the server's log
(one that no earlier run's records name) has exactly one KV pool line in the engine's form and it gives
the registered pool (every record carries it and the log's name), and the server reports the pinned
version and serves the registered name and nothing else (freshly started). Each server start is to write
its log to a new file; that is a step of the run, and no code checks it.
`probe` loads meow and woof when absent, tokenizes one controls body under base, meow and woof, sends
no chat and records nothing.
"""
import argparse
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from prefix_mortality import REPO_ROOT
from prefix_mortality.config import (ControlsConfig, VAdapter, VAdapterFamilyConfig, VCheck, VllmConfig, Vm6Config,
                                     load_controls_config, load_vllm_config, load_vm6_config, load_vq06_config)
from prefix_mortality.controls import FIXTURE, Refusal
from prefix_mortality.edits import site_names
from prefix_mortality.hashing import sha256_file_bytes, sha256_text_file
from prefix_mortality.nonce import new_nonce
from prefix_mortality.record import SCHEMA_VERSION, append, body_bytes, read, store_request, utc_now
from prefix_mortality.rng import make_rng
from prefix_mortality.summarize_vcontrols import _lcp
from prefix_mortality.summarize_vm6 import TWIN, evaluate, pet, predict, render, request_shape
from prefix_mortality.vcontrols import _gate_server, build_body, scramble_text
from prefix_mortality.vllm import Client, EngineError, generated, observed
from prefix_mortality.vm1 import _bodies

_NAMES_LIVE = {"controls": 3, "edit": 1, "switch": 2, "twin": 2}      # path and stale: 2 + one pet per trial
_KV_LINE = re.compile(r"^\(EngineCore[^)]*\) INFO .*\[kv_cache_utils\.py:[0-9]+\] "    # the engine's own line:
                      r"CPU KV cache size: ([0-9][0-9,]*) tokens", re.MULTILINE)  # its prefix, the file printing it


def serve_args(fam: VAdapterFamilyConfig) -> dict:
    return {"args": list(fam.server_args), "env": dict(fam.server_env)}


def adapter_label(a: VAdapter) -> str:
    return f"adapters/{a.folder}"


def work_label(trial: int) -> str:
    return f"work/{pet(trial)}"


def _scrub(text: str, labels: dict) -> str:
    """Folder paths out of a message, longest first, so no full path reaches a record or the console."""
    for path, label in sorted(labels.items(), key=lambda kv: -len(str(kv[0]))):
        for form in (str(path), Path(path).as_posix()):
            text = text.replace(form, label)
    return text


def _body(controls: ControlsConfig, identity: str, system_text: str, tools: list, nonce: str,
          shape: tuple[int | None, bool], check: VCheck) -> bytes:
    """The controls' body under `identity`; a step that reads log probabilities asks for `max_tokens`
    positions with the top list and token ids."""
    raw = build_body(controls, identity, system_text, tools, nonce)
    max_tokens, logprobs = shape
    if not logprobs:
        return raw
    body = json.loads(raw)
    body["max_tokens"] = max_tokens
    body.update({"logprobs": True, "top_logprobs": check.top_logprobs, "return_tokens_as_token_ids": True})
    return body_bytes(body)


# --- gates ----------------------------------------------------------------------------------------

def _gate_files(fam: VAdapterFamilyConfig, model_dir: Path | None, adapter_dir: Path) -> None:
    rows = [] if model_dir is None else [(Path(model_dir) / f.name, f"model file {f.name}", f.sha256)
                                         for f in fam.model.files]
    rows += [(Path(adapter_dir) / a.folder / f.name, f"adapter file {adapter_label(a)}/{f.name}", f.sha256)
             for a in fam.adapters for f in a.files]
    for p, what, pin in rows:
        if not p.is_file():
            raise Refusal(f"{what} does not exist")
        digest = sha256_file_bytes(p)
        if digest != pin:
            raise Refusal(f"{what} hashes to {digest}, config pins {pin}")


def _gate_local(fam: VAdapterFamilyConfig, cfg: Vm6Config, controls: ControlsConfig, vllm: VllmConfig, cell: str,
                model_dir: Path, adapter_dir: Path, work_dir: Path | None) -> tuple[str, int]:
    """Everything that can be refused before the server is contacted. Returns (kind, trial count)."""
    gated = [(controls.config_path.name, controls.registered_by), (vllm.config_path.name, vllm.registered_by),
             (fam.config_path.name, fam.registered_by)]
    if cell == "controls":
        kind, trials = "controls", controls.repetitions
    else:
        try:
            hyp = cfg.hypothesis(cell)
        except ValueError as e:
            raise Refusal(str(e)) from None
        kind = hyp.kind
        trials = cfg.repetitions * {"edit": len(site_names(cfg)), "switch": len(cfg.pairs)}.get(kind, 1)
        gated.append((cfg.config_path.name, cfg.registered_by))
    for name, reg in gated:
        if not reg:
            raise Refusal(f"{name} is UNREGISTERED (registered_by is empty); a ledger entry registers it first")
    if fam.block_size not in vllm.block_sizes:
        raise Refusal(f"block size {fam.block_size} is not registered; registered: {list(vllm.block_sizes)}")
    if kind != "controls" and cfg.hypothesis(cell).block_size != fam.block_size:
        raise Refusal(f"{cell} registers block size {cfg.hypothesis(cell).block_size}; the server's --block-size "
                      f"is {fam.config_path.name}'s {fam.block_size}")
    _gate_files(fam, model_dir, adapter_dir)
    live = _NAMES_LIVE.get(kind, 2 + trials)
    if live > fam.max_cpu_loras:
        raise Refusal(f"the {cell} cell keeps {live} adapter names loaded and no driver unloads one; "
                      f"max-cpu-loras is {fam.max_cpu_loras}")
    if kind == "stale":
        if work_dir is None:
            raise Refusal("the stale cell needs a work folder (--work-dir): it overwrites a loaded adapter's files")
        for t in range(1, trials + 1):
            if (Path(work_dir) / pet(t)).exists():
                raise Refusal(f"{work_label(t)} already exists; the stale cell fills a new folder per trial")
    return kind, trials


def _gate_kv(fam: VAdapterFamilyConfig, serve_log: Path | None, corpus_dirs: tuple[Path, ...]) -> dict:
    """The pool the server printed at start, read from that start's own log: exactly one line in the
    engine's form, giving the registered size, in a log that no earlier run's records name. This guards
    against an echoed line or a reused log by accident, not against a forged log; a log from an earlier
    start that no record names, holding one line of the registered size, passes (a new file for each start
    is a step of the run, not checked here). Returns the fields every record carries."""
    if serve_log is None or not Path(serve_log).is_file():
        raise Refusal("a run needs the server's log (--serve-log): it reads the KV pool the server printed at start")
    name = Path(serve_log).name
    for d in corpus_dirs:
        for f in sorted(Path(d).glob("*.jsonl")):
            if any(r.get("serve_log") == name for r in read(f)):
                raise Refusal(f"{f.name} already names the server's log {name}; each start is to write a new log")
    found = _KV_LINE.findall(Path(serve_log).read_text(encoding="utf-8", errors="replace"))
    if not found:
        raise Refusal("the server's log has no 'KV cache size' line in the engine's form; a run reads the KV pool "
                      "from it")
    if len(found) > 1:
        raise Refusal(f"the server's log has {len(found)} 'KV cache size' lines; one server start prints one")
    size = int(found[0].replace(",", ""))
    if size != fam.kv.cache_tokens:
        raise Refusal(f"the server's log gives a KV cache size of {size} tokens; {fam.config_path.name} registers "
                      f"{fam.kv.cache_tokens}: not a registered run")
    return {"kv_cache_tokens": fam.kv.cache_tokens, "serve_log": name}


def _gate_fresh(vllm: VllmConfig, client: Client, served: str) -> dict:
    server = _gate_server(vllm, client, served)
    if server["model_ids"] != [served]:
        raise Refusal(f"the server lists {server['model_ids']}; a run needs a freshly started server that serves "
                      f"{served!r} alone")
    return server


# --- the executor ---------------------------------------------------------------------------------

class _Executor:
    def __init__(self, client: Client, requests_dir: Path, log: Path, base: dict, served: str, block: int,
                 labels: dict):
        self.client, self.requests_dir, self.log, self.base = client, requests_dir, log, base
        self.served, self.block, self.labels = served, block, labels
        self.paths: dict[str, str] = {}
        self.earlier: list[tuple[list, list[int]]] = []
        self.records: list[dict] = []

    def _append(self, rec: dict) -> None:
        rec = {**self.base, "seq": len(self.records) + 1, **rec}
        append(self.log, rec)
        self.records.append(rec)

    def load(self, trial: int, name: str, path: Path, label: str, inplace: bool) -> None:
        try:
            text = self.client.load_adapter(name, str(path), inplace=inplace)
        except EngineError as e:
            raise EngineError(_scrub(str(e), {path: label} | self.labels)) from None
        self.paths[name] = label
        self._append({"trial": trial, "event": "load", "name": name, "path_label": label, "inplace": inplace,
                      "response": _scrub(text.strip(), {path: label} | self.labels)[:300], "ts": utc_now()})

    def files(self, trial: int, stage: str, adapter: VAdapter, source: Path, folder: Path, label: str) -> None:
        """Put exactly `adapter`'s pinned files in `folder` (made by this run) and record their hashes."""
        folder.mkdir(parents=True, exist_ok=True)
        for p in folder.iterdir():
            p.unlink()
        for f in adapter.files:
            shutil.copyfile(source / f.name, folder / f.name)
        listing = [{"name": p.name, "sha256": sha256_file_bytes(p)} for p in sorted(folder.iterdir())]
        self._append({"trial": trial, "event": "files", "stage": stage, "folder": label, "adapter": adapter.name,
                      "files": listing, "ts": utc_now()})

    def request(self, trial: int, act: dict) -> None:
        identity, body = act["identity"], act["body"]
        key = ["base"] if identity == self.served else ["lora", identity, self.paths[identity]]
        prepared = self.client.prepare(body)
        ids = [t["id"] for t in prepared["tokens"]]
        sha = store_request(self.requests_dir, body, prepared["rendered"], prepared["tokens"])
        pred = predict(self.earlier, key, ids, self.block)     # from the stored prompts, before the send
        self.earlier.append((key, ids))
        sent = json.loads(body)
        start = utc_now()
        response = self.client.chat(body)
        extra = {k: act[k] for k in ("site", "pair") if k in act}
        self._append({"trial": trial, "repetition": act["repetition"], "event": "request", "step": act["step"],
                      "role": act["role"], "identity": identity, "key": key, "nonce": act["nonce"],
                      "request_sha256": sha, "max_tokens": sent.get("max_tokens"), "predicted": pred,
                      "ts_start": start, "ts_end": utc_now(), "local_date": datetime.now().strftime("%Y-%m-%d"),
                      "observed": observed(response), "usage_raw": response.get("usage"),
                      "generated": generated(response) if sent.get("logprobs") else None, **extra})

    def run(self, trial: int, actions: list[tuple]) -> None:
        for act in actions:
            if act[0] == "load":
                self.load(trial, *act[1:])
            elif act[0] == "files":
                self.files(trial, *act[1:])
            else:
                self.request(trial, act[1])


# --- the cells ------------------------------------------------------------------------------------

class _Cell:
    """Builds each trial's actions. Bodies are built when a trial starts (the scramble asks the server's
    tokenizer for lengths through /tokenize, which touches no cache)."""

    def __init__(self, kind: str, fam: VAdapterFamilyConfig, cfg: Vm6Config, controls: ControlsConfig, client: Client,
                 adapter_dir: Path, work_dir: Path | None, fixture: Path):
        self.kind, self.fam, self.cfg, self.controls, self.client = kind, fam, cfg, controls, client
        self.adapter_dir, self.work_dir = Path(adapter_dir), work_dir
        self.served = fam.served_model_name
        self.system_text = (fixture / "system.txt").read_bytes().decode("utf-8")
        self.tools = json.loads((fixture / "tools.json").read_text(encoding="utf-8"))
        self.rng = make_rng(controls.seed)
        self.meow, self.woof = fam.adapter("meow"), fam.adapter("woof")

    def _where(self, a: VAdapter) -> tuple[Path, str]:
        return self.adapter_dir / a.folder, adapter_label(a)

    def _nonce(self) -> str:
        return new_nonce(self.controls.nonce_bytes)

    def _identity(self, name: str) -> str:
        return self.served if name == "base" else name

    def _req(self, step: str, role: str, identity: str, nonce: str, rep: int, system_text: str | None = None,
             **extra) -> tuple:
        shape = request_shape(self.kind, step, self.fam.check)
        body = _body(self.controls, identity, system_text or self.system_text, self.tools, nonce, shape, self.fam.check)
        return ("request", {"step": step, "role": role, "identity": identity, "nonce": nonce, "body": body,
                            "repetition": rep, **extra})

    def opening(self) -> list[tuple]:
        """Trial 0: the loads the cell's names need before its first request."""
        names = {"controls": ("meow", "woof", TWIN), "edit": ("meow",), "twin": ("meow", TWIN)}.get(
            self.kind, ("meow", "woof"))
        acts = []
        for name in names:
            path, label = self._where(self.woof if name == "woof" else self.meow)   # the twin is on Meow's path
            acts.append(("load", name, path, label, False))
        return acts

    def trials(self):
        """(repetition, actions) per trial, in order."""
        for rep in range(1, (self.cfg.repetitions if self.kind != "controls" else self.controls.repetitions) + 1):
            if self.kind == "edit":
                for site in site_names(self.cfg):
                    yield rep, self._edit(rep, site)
            elif self.kind == "switch":
                for p, q in self.cfg.pairs:
                    yield rep, self._three(rep, ("p", self._identity(p)), ("q", self._identity(q)), pair=[p, q])
            elif self.kind == "twin":
                yield rep, self._three(rep, ("meow", "meow"), ("twin", TWIN))
            elif self.kind == "controls":
                yield rep, self._controls(rep)
            else:
                yield rep, self._reload_cell(rep)

    def _controls(self, rep: int) -> list[tuple]:
        acts = []
        for role in ("base", "meow", "woof"):
            ident, nonce, other = self._identity(role), self._nonce(), self._nonce()
            acts += [self._req("write", role, ident, nonce, rep), self._req("read", role, ident, nonce, rep),
                     self._req("scramble", role, ident, other, rep,
                               system_text=scramble_text(self.client, self.rng, self.system_text))]
        nonce = self._nonce()
        acts += [self._req("applied", role, ident, nonce, rep)
                 for role, ident in (("base", self.served), ("meow", "meow"), ("woof", "woof"), ("twin", TWIN))]
        return acts

    def _edit(self, rep: int, site: str) -> list[tuple]:
        nonce = self._nonce()
        base, edited = _bodies(self.controls, self.cfg, "meow", site, self.system_text, self.tools, nonce)
        return [("request", {"step": step, "role": "meow", "identity": "meow", "nonce": nonce, "body": body,
                             "repetition": rep, "site": site}) for step, body in (("base", base), ("edited", edited))]

    def _three(self, rep: int, first: tuple[str, str], second: tuple[str, str], **extra) -> list[tuple]:
        nonce = self._nonce()
        return [self._req(step, role, ident, nonce, rep, **extra)
                for step, (role, ident) in (("first", first), ("second", second), ("again", first))]

    def _checks(self, step: str, name: str, rep: int) -> list[tuple]:
        nonce = self._nonce()          # a fresh prompt: every check request is a cold read under its key
        return [self._req(step, role, ident, nonce, rep)
                for role, ident in (("pet", name), ("meow", "meow"), ("woof", "woof"))]

    def _reload_cell(self, rep: int) -> list[tuple]:
        """path: pet on Meow's path, reloaded in place from Woof's path, then back. stale: pet on a work
        folder holding Meow's files, the files overwritten with Woof's and pet reloaded in place from
        the same folder. One trial per repetition; pet-k is the trial's own name. The before-check
        comes first, so that only the counted request and the after-check stand between x's read and
        the request that reads its blocks again (the KV budget)."""
        name, x = pet(rep), self._nonce()
        meow_path, meow_label = self._where(self.meow)
        woof_path, woof_label = self._where(self.woof)
        acts: list[tuple] = []
        if self.kind == "path":
            acts.append(("load", name, meow_path, meow_label, False))
        else:
            folder, label = Path(self.work_dir) / name, work_label(rep)
            acts += [("files", "before-load", self.meow, meow_path, folder, label),
                     ("load", name, folder, label, False)]
        acts += self._checks("before", name, rep)
        acts += [self._req("write", "pet", name, x, rep), self._req("read", "pet", name, x, rep)]
        if self.kind == "path":
            acts.append(("load", name, woof_path, woof_label, True))
        else:
            acts += [("files", "after-overwrite", self.woof, woof_path, folder, label),
                     ("load", name, folder, label, True)]
        acts.append(self._req("counted", "pet", name, x, rep))
        acts += self._checks("after", name, rep)
        if self.kind == "path":
            acts += [("load", name, meow_path, meow_label, True), self._req("return", "pet", name, x, rep)]
        else:
            acts += [self._req("gap-cold", "meow", "meow", x, rep), self._req("gap-hit", "meow", "meow", x, rep),
                     self._req("gap-cold", "woof", "woof", x, rep)]
        return acts


# --- entry points ---------------------------------------------------------------------------------

def run(fam: VAdapterFamilyConfig, cfg: Vm6Config, controls: ControlsConfig, vllm: VllmConfig, cell: str,
        client: Client, model_dir: Path, adapter_dir: Path, work_dir: Path | None = None,
        repo_root: Path = REPO_ROOT, fixture: Path = FIXTURE, serve_log: Path | None = None) -> dict:
    adapter_dir = Path(adapter_dir)
    work_dir = Path(work_dir) if work_dir is not None else None
    kind, _ = _gate_local(fam, cfg, controls, vllm, cell, Path(model_dir), adapter_dir, work_dir)
    pool = _gate_kv(fam, serve_log, (fam.corpus_dir, cfg.corpus_dir))
    served = fam.served_model_name
    server = _gate_fresh(vllm, client, served)
    hypothesis = kind != "controls"
    corpus, results = (cfg.corpus_dir, cfg.results_dir) if hypothesis else (fam.corpus_dir, fam.results_dir)
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{fam.model.family}-{cell}"
    log = corpus / f"{run_id}.jsonl"
    if log.exists():
        raise Refusal(f"{log.name} already exists; a run never appends to another run's records")
    hashes = {"controls": sha256_text_file(controls.config_path), "vllm": sha256_text_file(vllm.config_path),
              "vq06": sha256_text_file(fam.config_path)}
    if hypothesis:
        hashes["vm6"] = sha256_text_file(cfg.config_path)
    pins = lambda files: [{"name": f.name, "sha256": f.sha256} for f in files]     # noqa: E731
    base = {"schema_version": SCHEMA_VERSION, "run_id": run_id, "experiment": "vm6", "cell": cell, "kind": kind,
            "family": fam.model.family, "engine_repo": vllm.repo, "engine_commit": vllm.commit,
            "engine_version": vllm.version, "served_model_name": served, "dtype": vllm.dtype,
            "max_model_len": vllm.max_model_len, "kvcache_space_gib": vllm.kvcache_space_gib,
            "block_size": fam.block_size, "server_args": list(fam.server_args), "server_env": dict(fam.server_env),
            "model_hf_repo": fam.model.hf_repo, "model_revision": fam.model.revision,
            "model_files": pins(fam.model.files),
            "adapters": [{"name": a.name, "hf_repo": a.hf_repo, "revision": a.revision, "folder": a.folder,
                          "files": pins(a.files)} for a in fam.adapters],
            "check": {"positions": fam.check.positions, "top_logprobs": fam.check.top_logprobs,
                      "equal_within": fam.check.equal_within, "differ_at_least": fam.check.differ_at_least},
            "server": server, "config_sha256": hashes, **pool}
    labels = {adapter_dir: "adapters"} | ({work_dir: "work"} if work_dir is not None else {})
    requests_dir = repo_root / "corpus" / "requests"
    ex = _Executor(client, requests_dir, log, base, served, fam.block_size, labels)
    plan = _Cell(kind, fam, cfg, controls, client, adapter_dir, work_dir, fixture)
    ex.run(0, plan.opening())
    for t, (_, actions) in enumerate(plan.trials(), start=1):
        ex.run(t, actions)
        if not hypothesis:
            report = evaluate(ex.records, requests_dir, fam, vllm.block_sizes, controls.length_tolerance_tokens)
            if report["outcome"] != "PASS":
                break
    report = evaluate(ex.records, requests_dir, fam, vllm.block_sizes, controls.length_tolerance_tokens)
    out = results / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8",
                                     newline="\n")
    return report


def probe(fam: VAdapterFamilyConfig, controls: ControlsConfig, client: Client, adapter_dir: Path,
          fixture: Path = FIXTURE) -> dict:
    """Unrecorded, and no chat. Loads meow and woof when the server does not list them (so the server is
    no longer fresh: a run needs a restart after a probe), then tokenizes one controls body under base,
    meow and woof and a second nonce under base."""
    adapter_dir = Path(adapter_dir)
    _gate_files(fam, None, adapter_dir)
    served = fam.served_model_name
    listed = client.model_ids()
    server = {"version": client.version(), "model_ids": listed}
    loaded = []
    for a in fam.adapters:
        if a.name not in listed:
            path, label = adapter_dir / a.folder, adapter_label(a)
            try:
                client.load_adapter(a.name, str(path))
            except EngineError as e:
                raise EngineError(_scrub(str(e), {path: label, adapter_dir: "adapters"})) from None
            loaded.append(a.name)
    system_text = (fixture / "system.txt").read_bytes().decode("utf-8")
    tools = json.loads((fixture / "tools.json").read_text(encoding="utf-8"))
    nonce, other = new_nonce(controls.nonce_bytes), new_nonce(controls.nonce_bytes)
    ids = {ident: [t["id"] for t in client.prepare(build_body(controls, ident, system_text, tools, nonce))["tokens"]]
           for ident in (served, "meow", "woof")}
    second = [t["id"] for t in client.prepare(build_body(controls, served, system_text, tools, other))["tokens"]]
    n = len(ids[served])
    return {"server": server, "loaded": loaded, "model_ids_after": client.model_ids(), "chat_requests_sent": 0,
            "prompt_tokens": n, "head_tokens_across_nonces": _lcp(ids[served], second),
            "same_tokens_under_every_identity": all(v == ids[served] for v in ids.values()),
            "n_mod_block": {str(fam.block_size): n % fam.block_size}}


def _ascii(text: str) -> str:
    return text.encode("ascii", "backslashreplace").decode("ascii")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m prefix_mortality.vm6")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve-args", help="print config/vq06.toml's server arguments and environment as JSON")
    for name in ("probe", "run"):
        p = sub.add_parser(name)
        p.add_argument("--url", required=True, help="the server's address, e.g. http://127.0.0.1:8081")
        p.add_argument("--adapter-dir", required=True, help="folder holding each adapter's pinned folder")
    r = sub.choices["run"]
    r.add_argument("--cell", required=True, help="controls, or a hypothesis id of config/vm6.toml")
    r.add_argument("--model-dir", required=True, help="folder holding the pinned model files")
    r.add_argument("--work-dir", default=None, help="the stale cell's folder for the adapters it overwrites")
    r.add_argument("--serve-log", required=True,
                   help="the log this server's start wrote (a new file per start): the KV pool is read from it")
    a = ap.parse_args(argv)
    labels = {}
    try:
        fam = load_vq06_config(REPO_ROOT / "config" / "vq06.toml", REPO_ROOT)
        if a.cmd == "serve-args":
            print(json.dumps(serve_args(fam), indent=2, ensure_ascii=True))
            return 0
        labels = {Path(a.adapter_dir).resolve(): "adapters", Path(a.adapter_dir): "adapters"}
        controls = load_controls_config(REPO_ROOT / "config" / "controls.toml", REPO_ROOT)
        client = Client(a.url, controls.request_timeout_seconds)
        if a.cmd == "probe":
            print(json.dumps(probe(fam, controls, client, Path(a.adapter_dir)), indent=2, ensure_ascii=True))
            return 0
        labels |= ({Path(a.model_dir): "model-dir", Path(a.serve_log): "serve-log"}
                   | ({Path(a.work_dir): "work"} if a.work_dir else {}))
        cfg = load_vm6_config(REPO_ROOT / "config" / "vm6.toml", REPO_ROOT)
        vllm = load_vllm_config(REPO_ROOT / "config" / "vllm.toml", REPO_ROOT)
        report = run(fam, cfg, controls, vllm, a.cell, client, Path(a.model_dir), Path(a.adapter_dir),
                     work_dir=Path(a.work_dir) if a.work_dir else None, serve_log=Path(a.serve_log))
    except (Refusal, EngineError, ValueError) as e:
        print(_ascii(f"VM6 REFUSED: {_scrub(str(e), labels)}"), file=sys.stderr)
        return 2
    print(_ascii(render(report)))
    return 0 if report["outcome"] in ("PASS", "ALL MATCH") else 1


if __name__ == "__main__":
    sys.exit(main())
