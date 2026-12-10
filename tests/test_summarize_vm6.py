"""The adapter cells' summarizer on hand-made records: the one rule for every counter, the output
check rule of the registered thresholds, the crossed reading of the path cell with its four outcomes
named in advance, the stale cell's two-sided check and its descriptive gap row, the KV budget (a path
trial with its before-check after the read, planted, is NOT MEASURABLE with its numbers), and the
refusals that keep a record honest (a key that disagrees with the loads, a stored prediction that
disagrees with the recomputed one, records that carry another KV pool). A missing field is NOT
MEASURABLE, never zero."""
import json

import pytest

from prefix_mortality import REPO_ROOT
from prefix_mortality.config import VCheck, VKv, load_vq06_config
from prefix_mortality.record import store_request
from prefix_mortality.summarize_vm6 import (STEPS, blocks_held, crossed, evaluate, evaluate_trials, gap_row, judge,
                                            predict, spans)

CHECK = VCheck(positions=8, top_logprobs=5, equal_within=1e-6, differ_at_least=1e-4)
KV = VKv(cache_tokens=9360, blocks_per_request=153, budget_blocks=863)      # 1,169 usable blocks of 8
B = 8
HEAD = [1, 2, 3]                       # the template head every prompt shares across nonces


def _gen(lps, ids=None):
    ids = ids or [100 + i for i in range(len(lps))]
    return [{"id": i, "logprob": lp, "top": [{"id": i, "logprob": lp}, {"id": i + 50, "logprob": lp - 3.0}]}
            for i, lp in zip(ids, lps)]


def test_predict_is_one_rule_at_and_off_the_boundaries():
    x = list(range(40))
    assert predict([], ["base"], x, B) == {"c": 0, "cached": 0, "created": 40}
    assert predict([(["base"], x)], ["base"], x, B) == {"c": 40, "cached": 32, "created": 8}, "capped at n - 1"
    assert predict([(["lora", "meow", "a/m"], x)], ["base"], x, B)["cached"] == 0, "another key does not count"
    assert predict([(["lora", "pet", "a/m"], x)], ["lora", "pet", "a/w"], x, B)["cached"] == 0, "the path is in the key"
    edited = x[:17] + [999] + x[18:]
    assert predict([(["base"], x)], ["base"], edited, B) == {"c": 17, "cached": 16, "created": 24}
    fresh = HEAD + [500 + i for i in range(37)]
    assert predict([(["base"], HEAD + x[3:])], ["base"], fresh, B) == {"c": 3, "cached": 0, "created": 40}
    assert predict([(["base"], x[:39])], ["base"], x[:39], B) == {"c": 39, "cached": 32, "created": 0}


@pytest.mark.parametrize("b, expected", [
    (_gen([0.0] * 8), "equal"),
    (_gen([0.0] * 7 + [-1e-6]), "equal"),                 # at equal_within: still equal
    (_gen([0.0] * 7 + [-5e-6]), "neither"),
    (_gen([0.0] * 7 + [-9.9e-5]), "neither"),
    (_gen([0.0] * 7 + [-1e-4]), "differ"),                # at differ_at_least: differ
    (_gen([0.0] * 8, ids=[100, 101, 102, 103, 104, 105, 106, 999]), "differ"),
    (_gen([0.0] * 7), "unmeasurable"),
    (None, "unmeasurable"),
])
def test_judge_reads_the_registered_thresholds_on_every_position(b, expected):
    assert judge(_gen([0.0] * 8), b, CHECK) == expected


@pytest.mark.parametrize("counter, after, expected", [
    (0, "Woof", ["0", "Woof"]), (32, "Woof", ["full", "Woof"]),
    (0, "Meow", ["0", "Meow"]), (32, "Meow", ["full", "Meow"]), (8, "Woof", ["other", "Woof"]),
])
def test_the_crossed_reading_names_its_row(counter, after, expected):
    assert crossed(counter, 40, B, after) == expected


def test_the_gap_row_reports_three_gaps_and_no_verdict():
    stale = [{"id": 7, "logprob": -0.5, "top": [{"id": 7, "logprob": -0.5}]}]
    meow_cold = [{"id": 7, "logprob": -0.25, "top": [{"id": 7, "logprob": -0.25}]}]
    meow_hit = [{"id": 7, "logprob": -0.26, "top": [{"id": 7, "logprob": -0.26}]}]
    woof_cold = [{"id": 9, "logprob": -0.1, "top": [{"id": 9, "logprob": -0.1}, {"id": 7, "logprob": -0.75}]}]
    row = gap_row(stale, meow_cold, meow_hit, woof_cold)
    assert row == {"token": 7, "gap_to_meow_cold": 0.25, "gap_to_woof_cold": 0.25, "floor_meow_hit_to_cold": 0.01}
    assert "verdict" not in row and "match" not in row
    assert gap_row(stale, meow_cold, meow_hit, [{"id": 9, "logprob": -0.1, "top": []}])["gap_to_woof_cold"] is None
    assert gap_row(None, meow_cold, meow_hit, woof_cold)["token"] is None


def test_a_request_holds_its_prompt_and_its_generated_tokens_in_blocks():
    assert blocks_held(4872, 8, 32) == 153 and blocks_held(4864, 0, 32) == 152 and blocks_held(4865, 0, 32) == 153
    seq = [(["k"], [1, 2, 3, 4, 5, 6, 7, 8, 9]), (["j"], [9]), (["k"], [1, 2, 3, 4, 5, 6, 7, 8, 9])]
    assert spans(seq, 8) == [(2, 0, 1)], "the hit, its source, one request between"


# --- one path-cell trial from hand-made records -----------------------------------------------------

def _path_world(tmp_path, *, counted=0, after=("woof", "meow"), drop=None, tamper=None, key_of_counted=None,
                n=40, late_before_check=False):
    """One trial of the path cell. `after` names whose output pet's after-check copies: (equal-to,
    different-from). `drop` removes a usage field from the counted request; `tamper` changes its stored
    prediction; `key_of_counted` overrides its stored key. `n` is every prompt's length (40: full = 32;
    1,216: 153 blocks of 8 with the generated tokens); `late_before_check` sends the before-check after the read."""
    req = tmp_path / "requests"
    x = HEAD + [10_000 + i for i in range(n - 3)]
    y, z = HEAD + [20_000 + i for i in range(n - 3)], HEAD + [30_000 + i for i in range(n - 3)]
    outs = {"meow": [-0.1] * 8, "woof": [-0.2] * 8}
    pet_before, pet_after = outs["meow"], outs[after[0]] if after[0] else [-0.1 + 5e-6] * 8
    m, w, p = ["lora", "meow", "adapters/M"], ["lora", "woof", "adapters/W"], ["lora", "pet-1", "adapters/M"]
    pw = ["lora", "pet-1", "adapters/W"]
    events = [{"seq": 1, "trial": 0, "event": "load", "name": "meow", "path_label": "adapters/M", "inplace": False},
              {"seq": 2, "trial": 0, "event": "load", "name": "woof", "path_label": "adapters/W", "inplace": False},
              {"seq": 3, "trial": 1, "event": "load", "name": "pet-1", "path_label": "adapters/M", "inplace": False}]
    before = [("before", "pet", p, y, pet_before), ("before", "meow", m, y, outs["meow"]),
              ("before", "woof", w, y, outs["woof"])]
    xs = [("write", "pet", p, x, None), ("read", "pet", p, x, None)]
    plan = (xs + before if late_before_check else before + xs) + [
            ("load", "adapters/W"), ("counted", "pet", pw, x, None),
            ("after", "pet", pw, z, pet_after), ("after", "meow", m, z, outs["meow"]),
            ("after", "woof", w, z, outs["woof"]),
            ("load", "adapters/M"), ("return", "pet", p, x, None)]
    earlier = []
    for item in plan:
        seq = len(events) + 1
        if item[0] == "load":
            events.append({"seq": seq, "trial": 1, "event": "load", "name": "pet-1", "path_label": item[1],
                           "inplace": True})
            continue
        step, role, key, ids, lps = item
        identity = "pet-1" if role == "pet" else role
        positions = 8 if step in ("before", "after") else 1
        body = json.dumps({"model": identity, "max_tokens": positions, "logprobs": positions == 8,
                           "nonce": str(ids[3])}).encode("utf-8")
        sha = store_request(req, body, "r", [{"id": i, "piece": str(i)} for i in ids])
        pred = predict(earlier, key, ids, B)
        earlier.append((key, ids))
        cached = pred["cached"]
        if step == "counted":
            cached = counted
        obs = {"usage_prompt_tokens": len(ids), "usage_cached_tokens": cached,
               "usage_created_cache_tokens": (len(ids) // B) * B - cached}
        rec = {"seq": seq, "trial": 1, "event": "request", "step": step, "role": role, "identity": identity,
               "key": key, "request_sha256": sha, "predicted": dict(pred), "observed": obs,
               "generated": _gen(lps) if lps else None}
        if step == "counted":
            if drop:
                obs[drop] = None
            if tamper:
                rec["predicted"]["cached"] = tamper
            if key_of_counted:
                rec["key"] = key_of_counted
        events.append(rec)
    return events, req


def _one(tmp_path, **kw):
    events, req = _path_world(tmp_path, **kw)
    return evaluate_trials(events, req, "path", B, CHECK, served="qwen3-0.6b", tolerance=16, kv=KV)


def test_the_path_trial_matches_only_on_its_first_row(tmp_path):
    t = _one(tmp_path)[0]
    assert t["crossed"] == ["0", "Woof"] and t["match"] is True and not t["unmeasurable"]


@pytest.mark.parametrize("counted, after, row", [
    (32, ("woof", "meow"), ["full", "Woof"]), (0, ("meow", "woof"), ["0", "Meow"]),
    (32, ("meow", "woof"), ["full", "Meow"]),
])
def test_the_other_three_rows_are_named_and_do_not_match(tmp_path, counted, after, row):
    t = _one(tmp_path, counted=counted, after=after)[0]
    assert t["crossed"] == row and t["match"] is False and not t["unmeasurable"]


def test_an_after_check_that_names_neither_adapter_is_not_measurable(tmp_path):
    t = _one(tmp_path, after=(None, None))[0]
    assert t["unmeasurable"] and t["match"] is None


def test_a_missing_field_is_not_measurable_and_never_zero(tmp_path):
    t = _one(tmp_path, drop="usage_cached_tokens")[0]
    assert t["unmeasurable"] and t["match"] is None


def test_the_path_trial_keeps_its_return_within_the_kv_budget(tmp_path):
    t = _one(tmp_path, n=1216)[0]
    assert t["kv"] == {"most_between": 4, "most_allocated": 612, "largest_request": 153}
    assert t["match"] is True and not t["unmeasurable"]


def test_a_late_before_check_is_over_the_kv_budget_and_not_measurable(tmp_path, monkeypatch):
    """The planted control: the before-check after the read puts 7 requests of 153 blocks between x's read
    and its return, 1,071 blocks against the budget of 863. The summarizer refuses that step order outright;
    with that order allowed, the budget alone makes the trial NOT MEASURABLE."""
    events, req = _path_world(tmp_path, n=1216, late_before_check=True)
    steps = tuple((e["step"], e["role"]) for e in events if e["event"] == "request")
    assert steps[:5] == (("write", "pet"), ("read", "pet"), ("before", "pet"), ("before", "meow"), ("before", "woof"))
    with pytest.raises(ValueError, match="a path trial is"):
        evaluate_trials(events, req, "path", B, CHECK, served="qwen3-0.6b", tolerance=16, kv=KV)
    monkeypatch.setitem(STEPS, "path", steps)
    t = evaluate_trials(events, req, "path", B, CHECK, served="qwen3-0.6b", tolerance=16, kv=KV)[0]
    assert t["kv"]["most_between"] == 7 and t["kv"]["most_allocated"] == 1071
    assert t["match"] is None and any("1071 blocks, over the KV budget of 863" in m for m in t["unmeasurable"])


def test_a_request_over_the_ceiling_is_not_measurable(tmp_path):
    t = _one(tmp_path, n=1220)[0]                         # 1,220 + 8 generated: 154 blocks of 8
    assert t["kv"]["largest_request"] == 154 and t["match"] is None
    assert any("over the ceiling of 153" in m for m in t["unmeasurable"])


def test_a_stored_prediction_or_key_that_disagrees_is_refused(tmp_path):
    with pytest.raises(ValueError, match="prediction"):
        _one(tmp_path, tamper=8)
    with pytest.raises(ValueError, match="key"):
        _one(tmp_path / "k", key_of_counted=["lora", "pet-1", "adapters/M"])


def test_every_kind_has_its_steps():
    assert set(STEPS) == {"controls", "edit", "switch", "twin", "path", "stale"}
    assert STEPS["path"][-1] == ("return", "pet") and STEPS["stale"][-1] == ("gap-cold", "woof")
    assert STEPS["path"][:5] == STEPS["stale"][:5] == (("before", "pet"), ("before", "meow"), ("before", "woof"),
                                                       ("write", "pet"), ("read", "pet"))
    assert sum(1 for s, _ in STEPS["controls"] if s == "applied") == 4


def test_records_that_carry_another_kv_pool_are_refused(tmp_path):
    fam = load_vq06_config(REPO_ROOT / "config" / "vq06.toml", REPO_ROOT)
    rec = {"run_id": "r", "cell": "H-M6VX32", "kind": "switch", "family": "qwen06", "block_size": 32,
           "served_model_name": fam.served_model_name, "event": "load", "trial": 0, "seq": 1}
    with pytest.raises(ValueError, match="KV pool of 18720 tokens"):
        evaluate([dict(rec, kv_cache_tokens=18720)], tmp_path, fam, (32,), 16)
    with pytest.raises(ValueError, match="mix values of kv_cache_tokens"):
        evaluate([dict(rec, kv_cache_tokens=37440), dict(rec, seq=2, kv_cache_tokens=18720)], tmp_path, fam, (32,), 16)
