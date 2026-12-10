"""The adapter cells' driver against the stand-in: every cell holds on a stand-in that follows the
reading, with the registered request counts, and the summarizer reproduces the driver's report; each
red mode turns the cell it targets red in the registered way; the gates refuse before any request,
the server's log among them (one pool line in the engine's form, in a log no earlier run names); every
cell keeps its hits within the registered KV budget, and a path trial with its before-check after the
read, planted, does not; the work folder is hashed before the load and after the overwrite, and no
record carries a full path; the probe sends no chat; serve-args prints the registered arguments."""
import json

import pytest

from prefix_mortality import REPO_ROOT
from prefix_mortality.config import load_vm6_config, load_vq06_config
from prefix_mortality.controls import Refusal
from prefix_mortality.hashing import sha256_file_bytes
from prefix_mortality.record import load_request, read
from prefix_mortality.summarize_vm6 import STEPS, spans, summarize
from prefix_mortality.vm6 import main, probe, run
from prefix_mortality.vllm import Client
from tests.fake_vllm import serve
from tests.test_vcontrols import _world

SERVED = "qwen3-0.6b"
CELLS = ("controls", "H-M1VA8", "H-M6VX8", "H-M6VN8", "H-M6VP8", "H-M6VS8")
REQUESTS_PER_TRIAL = {"controls": 13, "H-M1VA8": 2, "H-M6VX8": 3, "H-M6VN8": 3, "H-M6VP8": 10, "H-M6VS8": 12}
TRIALS = {"controls": 2, "H-M1VA8": 3 * 2, "H-M6VX8": 4 * 2, "H-M6VN8": 2, "H-M6VP8": 2, "H-M6VS8": 2}
MOST_BETWEEN = {"controls": 0, "H-M1VA8": 0, "H-M6VX8": 1, "H-M6VN8": 1, "H-M6VP8": 4, "H-M6VS8": 0}
LATE_BEFORE_CHECK = (("write", "pet"), ("read", "pet"), ("before", "pet"), ("before", "meow"),
                     ("before", "woof"), ("counted", "pet"), ("after", "pet"), ("after", "meow"), ("after", "woof"), ("return", "pet"))
POOL = 9360        # the stand-in world's pool: its prompts are about 1,407 tokens, 177 blocks of 8
ENGINE = "(EngineCore pid=1) INFO 12-09 16:55:32 [kv_cache_utils.py:2481] CPU KV cache size: "   # the pin's form


def _vq06(registered: str, model_rows: str, meow: str, woof: str, max_cpu: int) -> str:
    return f'''
[vq06]
registered_by = "{registered}"
served_model_name = "{SERVED}"
server_args = ["--served-model-name", "{SERVED}", "--enable-prompt-tokens-details", "--block-size", "8",
               "--host", "127.0.0.1", "--enable-lora", "--max-loras", "4", "--max-cpu-loras", "{max_cpu}",
               "--max-lora-rank", "8"]
corpus_dir = "corpus/live/vq06"
results_dir = "results/vq06"
[vq06.server_env]
VLLM_ALLOW_RUNTIME_LORA_UPDATING = "True"
[vq06.check]
positions = 8
top_logprobs = 5
equal_within = 1e-6
differ_at_least = 1e-4
[vq06.kv]
cache_tokens = 9360
blocks_per_request = 180
budget_blocks = 809
[vq06.model]
family = "qwen06"
hf_repo = "Qwen/Qwen3-0.6B"
revision = "c1899de2"
{model_rows}
[vq06.adapters.meow]
hf_repo = "vllm/Qwen3-0.6B-Meow-LoRA"
revision = "cb7cfa7c"
folder = "M-LoRA"
{meow}
[vq06.adapters.woof]
hf_repo = "vllm/Qwen3-0.6B-Woof-LoRA"
revision = "6d13b4e5"
folder = "W-LoRA"
{woof}
'''


VM6 = '''
[vm6]
repetitions = {reps}
replacement = "zebra"
system_fractions = [0.5]
tool_indexes = [1]
edit_user_message = true
pairs = [["base", "meow"], ["meow", "base"], ["meow", "woof"], ["woof", "meow"]]
corpus_dir = "corpus/live/vm6"
results_dir = "results/vm6"
registered_by = "{registered}"
[vm6.hypotheses.H-M1VA8]
block_size = 8
[vm6.hypotheses.H-M6VX8]
block_size = 8
[vm6.hypotheses.H-M6VN8]
block_size = 8
[vm6.hypotheses.H-M6VP8]
block_size = 8
[vm6.hypotheses.H-M6VS8]
block_size = 8
'''


def _rows(table: str, files) -> str:
    return "".join(f'[[{table}.files]]\nname = "{n}"\nsha256 = "{s}"\n' for n, s in files)


def _vm6_world(tmp_path, *, fam_registered="0056", vm6_registered="0057", max_cpu=16, reps=2):
    w = _world(tmp_path)
    root = w["root"]
    for d in ("corpus/live/vq06", "corpus/live/vm6"):
        (root / d).mkdir(parents=True)
    adir = root / "adapters"
    pins = {}
    for name, folder in (("meow", "M-LoRA"), ("woof", "W-LoRA")):
        d = adir / folder
        d.mkdir(parents=True)
        (d / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")
        (d / "adapter_model.bin").write_bytes(f"weights of {name}".encode())
        (d / "README.md").write_text("not pinned", encoding="utf-8")
        pins[name] = [(f, sha256_file_bytes(d / f)) for f in ("adapter_config.json", "adapter_model.bin")]
    models = [(p.name, sha256_file_bytes(p)) for p in sorted(w["model_dir"].iterdir())]
    (root / "config" / "vq06.toml").write_text(
        _vq06(fam_registered, _rows("vq06.model", models), _rows("vq06.adapters.meow", pins["meow"]),
              _rows("vq06.adapters.woof", pins["woof"]), max_cpu), encoding="utf-8")
    (root / "config" / "vm6.toml").write_text(VM6.format(reps=reps, registered=vm6_registered), encoding="utf-8")
    log = root / "serve.log"
    log.write_text(f"INFO start\n{ENGINE}{POOL:,} tokens, Maximum concurrency for 16,384 tokens per request: 2.29x\n"
                   "INFO ready\n", encoding="utf-8")
    w.update(fam=load_vq06_config(root / "config" / "vq06.toml", root),
             vm6=load_vm6_config(root / "config" / "vm6.toml", root), adapter_dir=adir, work_dir=root / "work",
             serve_log=log)
    return w


def _go(w, url, cell, *, work=True):
    return run(w["fam"], w["vm6"], w["controls"], w["vllm"], cell, Client(url, 30.0), w["model_dir"],
               w["adapter_dir"], work_dir=w["work_dir"] if work else None, repo_root=w["root"],
               fixture=w["root"] / "fixture", serve_log=w["serve_log"])


def _run(tmp_path, cell, mode="faithful", lora_mode="faithful", **kw):
    w = _vm6_world(tmp_path, **kw)
    with serve(mode, served=SERVED, block_size=8, lora_mode=lora_mode) as (url, engine):
        report = _go(w, url, cell)
    corpus = w["fam"].corpus_dir if cell == "controls" else w["vm6"].corpus_dir
    return w, report, read(corpus / f"{report['run_id']}.jsonl"), engine


@pytest.mark.parametrize("cell", CELLS)
def test_every_cell_holds_on_the_faithful_stand_in_and_the_summarizer_reproduces_it(tmp_path, cell):
    w, report, records, _ = _run(tmp_path, cell)
    assert report["outcome"] == ("PASS" if cell == "controls" else "ALL MATCH"), report["failures"] + report["unmeasurable"]
    assert report["trial_count"] == TRIALS[cell] == report["matching_trials"]
    requests = [r for r in records if r["event"] == "request"]
    assert len(requests) == TRIALS[cell] * REQUESTS_PER_TRIAL[cell]
    assert {r["block_size"] for r in records} == {8} and {r["served_model_name"] for r in records} == {SERVED}
    assert {r["kv_cache_tokens"] for r in records} == {POOL}
    recomputed, text = summarize(report["run_id"], w["root"])
    assert recomputed == report and report["outcome"] in text


def test_the_registered_kv_budget_is_the_logged_pool_less_two_requests():
    fam = load_vq06_config(REPO_ROOT / "config" / "vq06.toml", REPO_ROOT)
    kv, usable = fam.kv, fam.kv.cache_tokens // fam.block_size - 1
    assert (kv.cache_tokens, fam.block_size, usable, kv.blocks_per_request, kv.budget_blocks) == (37440, 32, 1169, 153, 863)
    assert kv.budget_blocks == usable - kv.blocks_per_request - kv.blocks_per_request


def _sequence(w, records, trial, order):
    """(key, stored token ids) of one trial's requests, in `order` of (step, role)."""
    reqs = {(r["step"], r["role"]): (r["key"], [t["id"] for t in load_request(
        w["root"] / "corpus" / "requests", r["request_sha256"])["tokens"]])
        for r in records if r["event"] == "request" and r["trial"] == trial}
    return [reqs[s] for s in order]


@pytest.mark.parametrize("cell", CELLS)
def test_every_cell_keeps_its_hits_within_the_registered_kv_budget(tmp_path, cell):
    """The gate's budget test: the requests between each predicted hit and its source, at the registered
    153 blocks a request, stay within the registered 863. Hits and sources are set by keys and nonces, so
    the stand-in's block size does not change the count."""
    w, report, records, _ = _run(tmp_path, cell)
    kv = load_vq06_config(REPO_ROOT / "config" / "vq06.toml", REPO_ROOT).kv
    most = max(t["kv"]["most_between"] for t in report["trials"])
    assert most == MOST_BETWEEN[cell]
    assert most * kv.blocks_per_request <= kv.budget_blocks
    for t in range(1, report["trial_count"] + 1):
        kind = "controls" if cell == "controls" else w["vm6"].hypothesis(cell).kind
        seq = _sequence(w, records, t, STEPS[kind])
        assert max((k for _, _, k in spans(seq, 8)), default=0) * kv.blocks_per_request <= kv.budget_blocks


def test_a_late_before_check_breaks_the_registered_kv_budget(tmp_path):
    """The planted control: one path trial's own requests with the before-check after the read
    put 7 requests between x's read and its return, 7 x 153 = 1,071 blocks, over 863; the order the
    driver sends puts 4 (612)."""
    w, report, records, _ = _run(tmp_path, "H-M6VP8")
    kv = load_vq06_config(REPO_ROOT / "config" / "vq06.toml", REPO_ROOT).kv
    now, late = (max(k for _, _, k in spans(_sequence(w, records, 1, order), 8))
                 for order in (STEPS["path"], LATE_BEFORE_CHECK))
    assert (now, now * kv.blocks_per_request) == (4, 612) and now * kv.blocks_per_request <= kv.budget_blocks
    assert (late, late * kv.blocks_per_request) == (7, 1071) and not late * kv.blocks_per_request <= kv.budget_blocks


def test_the_path_cell_reads_zero_then_woof_and_its_return_leg_hits(tmp_path):
    _, report, _, _ = _run(tmp_path, "H-M6VP8")
    for t in report["trials"]:
        assert t["crossed"] == ["0", "Woof"]
        ret = next(r for r in t["requests"] if r["step"] == "return")
        assert ret["observed_cached"] == ((ret["n"] - 1) // 8) * 8 > 0


def test_the_stale_cell_reuses_the_old_blocks_and_reports_the_gap_row_without_a_verdict(tmp_path):
    w, report, records, _ = _run(tmp_path, "H-M6VS8")
    for t in report["trials"]:
        counted = next(r for r in t["requests"] if r["step"] == "counted")
        assert counted["observed_cached"] == ((counted["n"] - 1) // 8) * 8 > 0
        assert set(t["gap"]) == {"token", "gap_to_meow_cold", "gap_to_woof_cold", "floor_meow_hit_to_cold"}
    stages = [(r["trial"], r["stage"]) for r in records if r["event"] == "files"]
    assert stages == [(1, "before-load"), (1, "after-overwrite"), (2, "before-load"), (2, "after-overwrite")]
    text = (w["vm6"].corpus_dir / f"{report['run_id']}.jsonl").read_text(encoding="utf-8")
    root = str(w["root"])
    assert root not in text and json.dumps(root)[1:-1] not in text and w["root"].as_posix() not in text
    assert {r["path_label"] for r in records if r["event"] == "load"} == {
        "adapters/M-LoRA", "adapters/W-LoRA", "work/pet-1", "work/pet-2"}


@pytest.mark.parametrize("cell, lora_mode, outcome, crossed", [
    ("controls", "base_weights", "FAILED CONTROL", None),
    ("controls", "no_lora_key", "FAILED CONTROL", None),
    ("H-M6VP8", "name_key", "MISMATCH", ["full", "Woof"]),
    ("H-M6VP8", "no_reread", "MISMATCH", ["0", "Meow"]),
    ("H-M6VP8", "flush_on_load", "MISMATCH", ["0", "Woof"]),
    ("H-M6VS8", "no_reread", "NOT MEASURABLE", None),
    ("H-M6VS8", "flush_on_load", "MISMATCH", None),
    ("H-M6VX8", "no_lora_key", "MISMATCH", None),
    ("H-M6VN8", "name_key", "ALL MATCH", None),
])
def test_each_red_mode_turns_its_cell_red_in_the_registered_way(tmp_path, cell, lora_mode, outcome, crossed):
    _, report, records, _ = _run(tmp_path, cell, lora_mode=lora_mode)
    assert report["outcome"] == outcome, report["failures"] + report["unmeasurable"]
    if crossed:
        assert all(t["crossed"] == crossed for t in report["trials"])
    if cell == "controls":
        assert report["trial_count"] == 1, "the controls stop at the first failed trial"


def test_a_field_the_server_does_not_report_is_not_measurable(tmp_path):
    _, report, _, _ = _run(tmp_path, "H-M6VN8", mode="no_details")
    assert report["outcome"] == "NOT MEASURABLE"


def _refused(tmp_path, cell, needle, *, before=None, served=SERVED, work=True, **kw):
    w = _vm6_world(tmp_path, **kw)
    if before:
        before(w)
    with serve(served=served, block_size=8) as (url, engine):
        if callable(needle):
            needle = needle(url)
        with pytest.raises(Refusal, match=needle):
            _go(w, url, cell, work=work)
        assert engine.requests == 0
    assert not list(w["fam"].corpus_dir.iterdir()) and not list(w["vm6"].corpus_dir.iterdir())


@pytest.mark.parametrize("log, needle", [
    (None, "needs the server's log"),
    ("INFO start\nINFO ready\n", "no 'KV cache size' line"),
    (f"CPU KV cache size: {POOL:,} tokens, Maximum concurrency\n", "no 'KV cache size' line"),   # not the engine's form
    (f"serve.log:49:{ENGINE}{POOL:,} tokens\n", "no 'KV cache size' line"),                      # an echoed line
    (f"INFO start\n{ENGINE}37,440 tokens, Maximum concurrency\n", "not a registered run"),
    (f"{ENGINE}{POOL:,} tokens\n{ENGINE}{POOL:,} tokens\n", "2 'KV cache size' lines"),
])
def test_the_servers_log_must_give_the_registered_kv_pool_once_in_the_engines_form(tmp_path, log, needle):
    def spoil(w):
        if log is None:
            w["serve_log"].unlink()
        else:
            w["serve_log"].write_text(log, encoding="utf-8")
    _refused(tmp_path, "H-M6VX8", needle, before=spoil)


def test_a_log_that_an_earlier_runs_records_name_is_refused(tmp_path):
    w = _vm6_world(tmp_path)
    with serve(served=SERVED, block_size=8) as (url, _):
        first = _go(w, url, "controls")
    records = read(w["fam"].corpus_dir / f"{first['run_id']}.jsonl")
    assert first["outcome"] == "PASS" and {r["serve_log"] for r in records} == {"serve.log"}
    with serve(served=SERVED, block_size=8) as (url, engine):
        with pytest.raises(Refusal, match="already names the server's log serve.log"):
            _go(w, url, "H-M6VN8")
        assert engine.requests == 0
    assert not list(w["vm6"].corpus_dir.iterdir())


def test_a_log_that_an_earlier_hypothesis_runs_records_name_is_refused(tmp_path):
    w = _vm6_world(tmp_path)
    with serve(served=SERVED, block_size=8) as (url, _):
        first = _go(w, url, "H-M6VN8")
    records = read(w["vm6"].corpus_dir / f"{first['run_id']}.jsonl")
    assert records and {r["serve_log"] for r in records} == {"serve.log"}
    with serve(served=SERVED, block_size=8) as (url, engine):
        with pytest.raises(Refusal, match="already names the server's log serve.log"):
            _go(w, url, "controls")
        assert engine.requests == 0
    assert not list(w["fam"].corpus_dir.iterdir())


def test_an_unregistered_family_refuses_every_cell(tmp_path):
    _refused(tmp_path, "controls", "vq06.toml is UNREGISTERED", fam_registered="")


def test_an_unregistered_experiment_refuses_a_hypothesis_and_not_the_controls(tmp_path):
    _refused(tmp_path, "H-M6VN8", "vm6.toml is UNREGISTERED", vm6_registered="")
    w = _vm6_world(tmp_path / "c", vm6_registered="")
    with serve(served=SERVED, block_size=8) as (url, _):
        assert _go(w, url, "controls")["outcome"] == "PASS"


def test_a_file_off_its_pin_refuses(tmp_path):
    def spoil(w):
        (w["adapter_dir"] / "W-LoRA" / "adapter_model.bin").write_bytes(b"other weights")
    _refused(tmp_path, "H-M6VX8", "hashes to", before=spoil)
    _refused(tmp_path / "m", "controls", "hashes to",
             before=lambda w: (w["model_dir"] / "config.json").write_bytes(b"{}"))


def test_a_server_that_is_not_fresh_or_serves_another_name_refuses(tmp_path):
    def preload(url):
        Client(url, 30.0).load_adapter("meow", str(tmp_path / "repo" / "adapters" / "M-LoRA"))
        return "freshly started"
    _refused(tmp_path, "H-M6VN8", preload)
    _refused(tmp_path / "s", "H-M6VN8", "serves", served="qwen3-1.7b")


def test_capacity_and_the_work_folder_are_gated(tmp_path):
    _refused(tmp_path, "H-M6VP8", "max-cpu-loras", max_cpu=3)
    _refused(tmp_path / "w", "H-M6VS8", "work folder", work=False)

    def taken(w):
        (w["work_dir"] / "pet-2").mkdir(parents=True)
    _refused(tmp_path / "t", "H-M6VS8", "already exists", before=taken)


def test_the_probe_sends_no_chat_and_reads_the_head(tmp_path):
    w = _vm6_world(tmp_path)
    with serve(served=SERVED, block_size=8) as (url, engine):
        out = probe(w["fam"], w["controls"], Client(url, 30.0), w["adapter_dir"], fixture=w["root"] / "fixture")
        assert engine.requests == 0
    assert out["chat_requests_sent"] == 0 and out["loaded"] == ["meow", "woof"]
    assert 0 < out["head_tokens_across_nonces"] < out["prompt_tokens"]
    assert out["same_tokens_under_every_identity"] is True
    assert str(w["root"]) not in json.dumps(out)


def test_serve_args_prints_the_registered_arguments(capsys):
    assert main(["serve-args"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "--enable-lora" in out["args"] and "--disable-log-stats" in out["args"]
    assert out["env"]["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] == "True"
