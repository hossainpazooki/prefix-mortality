"""Adapters on the stand-in, as read at the pinned commit: a load answers plain text and a second load
of a name needs `load_inplace`; the block key carries the adapter's name and path; an in-place reload
re-reads the files and the in-place flag stays set; output follows the weights. Each red mode breaks
one of those on purpose. And the client: `load_adapter` and `generated`."""
import json
import shutil

import pytest

from prefix_mortality.vllm import Client, EngineError, generated, observed
from tests.fake_vllm import LORA_MODES, serve

SYSTEM = " ".join(f"Rule {i}: the agent checks booking {i} before it changes flight {i * 7}." for i in range(30))


def _dirs(tmp_path) -> dict:
    out = {}
    for name in ("meow", "woof"):
        d = tmp_path / name
        d.mkdir()
        (d / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")
        (d / "adapter_model.bin").write_bytes(f"weights of {name}".encode())
        out[name] = d
    return out


def _copy(src, dst):
    dst.mkdir(exist_ok=True)
    for f in src.iterdir():
        shutil.copyfile(f, dst / f.name)


def _body(model: str, nonce: str = "n1", positions: int = 1, logprobs: bool = False) -> bytes:
    b = {"model": model, "messages": [{"role": "system", "content": f"run {nonce}\n{SYSTEM}"},
                                      {"role": "user", "content": "Hello."}],
         "max_tokens": positions, "temperature": 0.0, "stream": False}
    if logprobs:
        b.update(logprobs=True, top_logprobs=5, return_tokens_as_token_ids=True)
    return json.dumps(b).encode("utf-8")


def _cached(c: Client, model: str, nonce: str = "n1") -> tuple[int, int]:
    o = observed(c.chat(_body(model, nonce)))
    return o["usage_cached_tokens"], o["usage_prompt_tokens"]


def _out(c: Client, model: str, nonce: str) -> list:
    return generated(c.chat(_body(model, nonce, positions=8, logprobs=True)))


def _full(n: int, b: int) -> int:
    return ((n - 1) // b) * b


def test_a_load_answers_text_lists_the_name_and_a_second_load_of_the_name_needs_inplace(tmp_path):
    d = _dirs(tmp_path)
    with serve(block_size=8) as (url, engine):
        c = Client(url, 30.0)
        assert "added successfully" in c.load_adapter("meow", str(d["meow"]))
        assert c.model_ids() == ["qwen3-1.7b", "meow"]
        with pytest.raises(EngineError, match="HTTP 400"):
            c.load_adapter("meow", str(d["woof"]))
        with pytest.raises(EngineError, match="HTTP 4"):
            c.load_adapter("bark", str(tmp_path / "missing"))
        with pytest.raises(EngineError, match="HTTP 404"):
            c.chat(_body("bark"))
        assert "added successfully" in c.load_adapter("meow", str(d["woof"]), inplace=True)
        assert engine.requests == 0


def test_the_key_carries_the_identity_and_the_output_follows_the_weights(tmp_path):
    d = _dirs(tmp_path)
    with serve(block_size=8) as (url, _):
        c = Client(url, 30.0)
        for name, path in (("meow", d["meow"]), ("woof", d["woof"]), ("twin", d["meow"])):
            c.load_adapter(name, str(path))
        assert _cached(c, "qwen3-1.7b")[0] == 0
        assert _cached(c, "meow")[0] == 0, "another key: the base's blocks are not reused"
        cached, n = _cached(c, "meow")
        assert cached == _full(n, 8) > 0
        assert _cached(c, "twin")[0] == 0, "a second name on one path is another key"
        outs = {m: _out(c, m, "fresh") for m in ("qwen3-1.7b", "meow", "woof", "twin")}
        assert outs["meow"] == outs["twin"], "one path, one set of weights"
        for a, b in (("qwen3-1.7b", "meow"), ("qwen3-1.7b", "woof"), ("meow", "woof")):
            assert outs[a] != outs[b]


def test_an_inplace_reload_from_another_path_changes_the_key_and_a_reload_back_restores_it(tmp_path):
    d = _dirs(tmp_path)
    with serve(block_size=8) as (url, _):
        c = Client(url, 30.0)
        c.load_adapter("pet", str(d["meow"]))
        _cached(c, "pet")
        cached, n = _cached(c, "pet")
        assert cached == _full(n, 8)
        c.load_adapter("pet", str(d["woof"]), inplace=True)
        assert _cached(c, "pet")[0] == 0
        c.load_adapter("pet", str(d["meow"]), inplace=True)
        assert _cached(c, "pet")[0] == _full(n, 8)


def test_an_inplace_reload_from_one_folder_keeps_the_key_and_the_flag_stays_set(tmp_path):
    d = _dirs(tmp_path)
    w = tmp_path / "work"
    _copy(d["meow"], w)
    with serve(block_size=8) as (url, _):
        c = Client(url, 30.0)
        for name in ("meow", "woof"):
            c.load_adapter(name, str(d[name]))
        c.load_adapter("pet", str(w))
        _cached(c, "pet")
        assert _out(c, "pet", "y") == _out(c, "meow", "y")
        _copy(d["woof"], w)
        assert _out(c, "pet", "y2") == _out(c, "meow", "y2"), "no reload yet: the weights held in memory"
        c.load_adapter("pet", str(w), inplace=True)
        cached, n = _cached(c, "pet")
        assert cached == _full(n, 8), "the key did not change: the old blocks are reused"
        assert _out(c, "pet", "z") == _out(c, "woof", "z")
        _copy(d["meow"], w)
        assert _out(c, "pet", "z2") == _out(c, "meow", "z2"), "the in-place flag stays set: files re-read"


def _red_run(tmp_path, mode: str):
    d = _dirs(tmp_path)
    w = tmp_path / "work"
    _copy(d["meow"], w)
    with serve(block_size=8, lora_mode=mode) as (url, _):
        c = Client(url, 30.0)
        for name in ("meow", "woof"):
            c.load_adapter(name, str(d[name]))
        c.load_adapter("pet", str(d["meow"]))
        c.load_adapter("slot", str(w))
        base_then_meow = (_cached(c, "qwen3-1.7b", "a"), _cached(c, "meow", "a"))
        outs = {m: _out(c, m, "b") for m in ("qwen3-1.7b", "meow")}
        _cached(c, "pet", "x")
        c.load_adapter("pet", str(d["woof"]), inplace=True)
        after_path = _cached(c, "pet", "x")
        _cached(c, "slot", "s")
        _copy(d["woof"], w)
        c.load_adapter("slot", str(w), inplace=True)
        after_files = _cached(c, "slot", "s")
        slot_vs = (_out(c, "slot", "z"), _out(c, "woof", "z"), _out(c, "meow", "z"))
    return base_then_meow, outs, after_path, after_files, slot_vs


@pytest.mark.parametrize("mode", LORA_MODES)
def test_each_red_mode_breaks_its_one_rule(tmp_path, mode):
    (b, m), outs, after_path, after_files, (slot, woof, meow) = _red_run(tmp_path, mode)
    faithful = {"no_lora_key": m[0] == 0, "base_weights": outs["qwen3-1.7b"] != outs["meow"],
                "name_key": after_path[0] == 0, "flush_on_load": after_files[0] == _full(after_files[1], 8),
                "no_reread": slot == woof}
    if mode == "faithful":
        assert all(faithful.values()), faithful
    else:
        assert not faithful[mode], f"{mode} keeps its rule"
        implied = {"no_lora_key": ("name_key",)}.get(mode, ())   # no adapter in the key: no name either
        assert all(v for k, v in faithful.items() if k != mode and k not in implied), faithful


def test_generated_reads_ids_logprobs_and_the_top_list(tmp_path):
    with serve(block_size=8) as (url, _):
        c = Client(url, 30.0)
        g = generated(c.chat(_body("qwen3-1.7b", "g", positions=8, logprobs=True)))
        assert len(g) == 8
        for pos in g:
            assert isinstance(pos["id"], int) and pos["logprob"] <= 0 and len(pos["top"]) == 5
            assert pos["top"][0] == {"id": pos["id"], "logprob": pos["logprob"]}
            assert [t["logprob"] for t in pos["top"]] == sorted((t["logprob"] for t in pos["top"]), reverse=True)
        assert generated(c.chat(_body("qwen3-1.7b", "g"))) is None
    with pytest.raises(EngineError, match="token_id"):
        generated({"choices": [{"logprobs": {"content": [{"token": "hi", "logprob": -0.1, "top_logprobs": []}]}}]})
