"""The adapter family file (config/vq06.toml) and the adapter experiment file (config/vm6.toml): the
committed files load UNREGISTERED with their pins and the KV pool, and each loader refuses what would
make a run ambiguous: an unknown key, server args that disagree with the pins or lack a flag the
readings need, a check rule whose two thresholds overlap, a KV budget that is not the pool less two
requests' ceiling, adapters other than the two the cells name, and hypotheses or pairs the driver could
not place."""
import pytest

from prefix_mortality import REPO_ROOT
from prefix_mortality.config import load_vm6_config, load_vq06_config

ARGS = ('["--served-model-name", "qwen3-0.6b", "--dtype", "bfloat16", "--max-model-len", "16384", '
        '"--enforce-eager", "--enable-prompt-tokens-details", "--block-size", "8", "--host", "127.0.0.1", '
        '"--port", "8081", "--enable-lora", "--max-loras", "4", "--max-cpu-loras", "16", "--max-lora-rank", "8", '
        '"--disable-log-stats"]')
SHA = "0" * 64

VQ06 = f'''
[vq06]
registered_by = ""
served_model_name = "qwen3-0.6b"
server_args = {ARGS}
corpus_dir = "corpus/live/vq06"
results_dir = "results/vq06"

[vq06.server_env]
VLLM_CPU_KVCACHE_SPACE = "4"
VLLM_ALLOW_RUNTIME_LORA_UPDATING = "True"

[vq06.check]
positions = 8
top_logprobs = 5
equal_within = 1e-6
differ_at_least = 1e-4

[vq06.kv]
cache_tokens = 9360
blocks_per_request = 153
budget_blocks = 863

[vq06.model]
family = "qwen06"
hf_repo = "Qwen/Qwen3-0.6B"
revision = "c1899de2"
[[vq06.model.files]]
name = "model.safetensors"
sha256 = "{SHA}"

[vq06.adapters.meow]
hf_repo = "vllm/Qwen3-0.6B-Meow-LoRA"
revision = "cb7cfa7c"
folder = "Qwen3-0.6B-Meow-LoRA"
[[vq06.adapters.meow.files]]
name = "adapter_model.bin"
sha256 = "{SHA}"

[vq06.adapters.woof]
hf_repo = "vllm/Qwen3-0.6B-Woof-LoRA"
revision = "6d13b4e5"
folder = "Qwen3-0.6B-Woof-LoRA"
[[vq06.adapters.woof.files]]
name = "adapter_model.bin"
sha256 = "{SHA}"
'''

VM6 = '''
[vm6]
repetitions = 2
replacement = "zebra"
system_fractions = [0.24]
tool_indexes = [1]
edit_user_message = true
pairs = [["base", "meow"], ["meow", "base"], ["meow", "woof"], ["woof", "meow"]]
corpus_dir = "corpus/live/vm6"
results_dir = "results/vm6"
registered_by = ""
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


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_the_committed_family_file_loads_registered_by_0056_with_every_pin():
    f = load_vq06_config(REPO_ROOT / "config" / "vq06.toml", REPO_ROOT)
    assert f.registered_by == "0056"
    assert f.model.family == "qwen06" and f.served_model_name == "qwen3-0.6b"
    assert f.model.hf_repo == "Qwen/Qwen3-0.6B" and f.model.revision == "c1899de289a04d12100db370d81485cdf75e47ca"
    assert {x.name for x in f.model.files} == {"model.safetensors", "config.json", "tokenizer.json",
                                               "tokenizer_config.json", "generation_config.json", "vocab.json",
                                               "merges.txt"}
    assert [a.name for a in f.adapters] == ["meow", "woof"]
    for a, rev in ((f.adapter("meow"), "cb7cfa7c6f4e8fd7ed9d917a1ffa8dc64b865178"),
                   (f.adapter("woof"), "6d13b4e5a64e7d4d35428114acc6210f9424d2ee")):
        assert a.revision == rev and {x.name for x in a.files} == {"adapter_config.json", "adapter_model.bin"}
    assert f.adapter("meow").files != f.adapter("woof").files, "the two adapters' weights differ by their pins"
    assert (f.block_size, f.max_loras, f.max_cpu_loras, f.max_lora_rank) == (32, 4, 64, 8)
    assert "--disable-log-stats" in f.server_args and f.server_args[f.server_args.index("--host") + 1] == "127.0.0.1"
    assert f.server_env == {"VLLM_CPU_KVCACHE_SPACE": "4", "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"}
    assert (f.check.positions, f.check.top_logprobs, f.check.equal_within, f.check.differ_at_least) == (8, 5, 1e-6, 1e-4)
    assert (f.kv.cache_tokens, f.kv.blocks_per_request, f.kv.budget_blocks) == (37440, 153, 863)
    assert f.corpus_dir == REPO_ROOT / "corpus" / "live" / "vq06"


def test_the_committed_experiment_file_loads_registered_by_0057_with_five_kinds_at_block_32():
    c = load_vm6_config(REPO_ROOT / "config" / "vm6.toml", REPO_ROOT)
    assert c.registered_by == "0057" and c.repetitions == 5 and c.replacement == "zebra"
    assert [(h.id, h.kind, h.block_size) for h in c.hypotheses] == [
        ("H-M1VA32", "edit", 32), ("H-M6VX32", "switch", 32), ("H-M6VN32", "twin", 32),
        ("H-M6VP32", "path", 32), ("H-M6VS32", "stale", 32)]
    assert c.pairs == (("base", "meow"), ("meow", "base"), ("meow", "woof"), ("woof", "meow"))
    assert (c.system_fractions, c.tool_indexes, c.edit_user_message) == ((0.24,), (4,), True)
    assert c.corpus_dir == REPO_ROOT / "corpus" / "live" / "vm6"


def test_a_written_pair_of_files_loads(tmp_path):
    f = load_vq06_config(_write(tmp_path, "vq06.toml", VQ06), tmp_path)
    assert f.block_size == 8 and f.max_cpu_loras == 16
    c = load_vm6_config(_write(tmp_path, "vm6.toml", VM6), tmp_path)
    assert c.hypothesis("H-M6VS8").kind == "stale"
    with pytest.raises(ValueError, match="registers no hypothesis"):
        c.hypothesis("H-M6VS32")


@pytest.mark.parametrize("old, new, needle", [
    ('registered_by = ""', 'registered_by = ""\nextra = 1', "unknown keys"),
    ('"--served-model-name", "qwen3-0.6b"', '"--served-model-name", "qwen3-1.7b"', "served-model-name"),
    ('"--enable-lora", ', '', "--enable-lora"),
    ('"--enable-prompt-tokens-details", ', '', "--enable-prompt-tokens-details"),
    ('"--host", "127.0.0.1"', '"--host", "0.0.0.0"', "loopback"),
    ('VLLM_ALLOW_RUNTIME_LORA_UPDATING = "True"', 'VLLM_ALLOW_RUNTIME_LORA_UPDATING = "False"',
     "VLLM_ALLOW_RUNTIME_LORA_UPDATING"),
    ('"--max-cpu-loras", "16", ', '', "--max-cpu-loras"),
    ('"--block-size", "8"', '"--block-size", "eight"', "--block-size"),
    ("equal_within = 1e-6", "equal_within = 1e-3", "equal_within"),
    ("[vq06.adapters.woof]", "[vq06.adapters.bark]", "meow and woof"),
    ('[vq06.server_env]', '[vq06.server_env]\nVLLM_X = 4', "server_env"),
    ("budget_blocks = 863", "budget_blocks = 1016", "budget_blocks"),          # no margin
    ("cache_tokens = 9360", "cache_tokens = 9364", "multiple of the block size"),
    ("blocks_per_request = 153", "blocks_per_request = 153\nnull_blocks = 1", "unknown keys"),
    ("[vq06.kv]\ncache_tokens = 9360\nblocks_per_request = 153\nbudget_blocks = 863\n", "", "missing"),
])
def test_the_family_loader_refuses(tmp_path, old, new, needle):
    assert old in VQ06
    with pytest.raises(ValueError, match=needle):
        load_vq06_config(_write(tmp_path, "vq06.toml", VQ06.replace(old, new, 1)), tmp_path)


@pytest.mark.parametrize("old, new, needle", [
    ('registered_by = ""', 'registered_by = ""\nextra = 1', "unknown keys"),
    ("[vm6.hypotheses.H-M6VS8]", "[vm6.hypotheses.H-M6VQ8]", "names no kind"),
    ("[vm6.hypotheses.H-M6VS8]", "[vm6.hypotheses.H-M6VP16]", "one hypothesis per kind"),
    ('["woof", "meow"]]', '["woof", "bark"]]', "base, meow or woof"),
    ('["woof", "meow"]]', '["woof", "woof"]]', "two identities"),
    ("block_size = 8\n[vm6.hypotheses.H-M6VX8]", "block_size = 0\n[vm6.hypotheses.H-M6VX8]", "block_size"),
])
def test_the_experiment_loader_refuses(tmp_path, old, new, needle):
    assert old in VM6
    with pytest.raises(ValueError, match=needle):
        load_vm6_config(_write(tmp_path, "vm6.toml", VM6.replace(old, new, 1)), tmp_path)
