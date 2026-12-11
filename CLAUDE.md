# prefix-mortality — repo brief

Read `README.md` for what this is. `ledger/ledger.md` is the record and is append-only by numbered
entry; entry 0001 carries the scope, the claim under test and the registration rules, entry 0002
the controls' rules for llama.cpp, entries 0003 and 0004 their outcomes, entry 0005 their closure
and the one-slot rule, entry 0006 the two hypotheses on edit position, entries 0007 and 0009 their
verdicts, entry 0008 rule 5 on `[VALIDATED]`, entries 0010 and 0011 the refuters' passes, and entry
0012 the hypothesis on eviction by intervening requests, entry 0013 its verdict, entry 0014 the
refuter's pass, entry 0015 the hypotheses on serialization drift and templating, entries 0016 and
0017 their verdicts, entry 0018 the refuter's pass on both, entry 0019 the two hypotheses on idle
expiry, entry 0020 their verdicts, entry 0021 the refuter's pass on both, entry 0022 the V controls'
registration on vLLM, entry 0023 their pass at both block sizes, entry 0024 the refuter's pass, and
entry 0025 the two hypotheses on edit position on vLLM, entry 0026 their verdicts, entry 0027 the
refuter's pass on both, entry 0028 the qwen17 family's controls registration on llama.cpp, and
entry 0029 their pass in both configurations, entry 0030 the two hypotheses on edit position for
that family, entry 0031 their verdicts, entry 0032 the descriptive cross-engine d agreement, and
entry 0033 the comparison table (one edit, four prices), and entry 0034 the refuter's pass on the
whole qwen17 cell with two prose corrections, entry 0035 registers the four hypotheses on
templating and serialization drift on vLLM, entry 0036 holds all four, entry 0037 validates
them after a ninth refuter, and entries 0038, 0039 and 0040 register lifespan on recorded runs,
rebuild, and model switch and restart on llama.cpp; entries 0041, 0042 and 0043 hold them; entry 0044
registers the Llama configuration with the template's date pinned; entry 0045 validates the eight
after a tenth refuter and corrects three figures (its title says eleven; 0050 corrects the count); entry 0046 (descriptive) indexes the server-side
parameters that priced every death and that neither server reports; entry 0047 holds `H-M8L1` and
`H-M8LD` on Llama under `m8l` (four runs, 1,337 of 1,337 match), the llama half now one set; entry
0048 validates it after an eleventh refuter and corrects two sentences; entry 0049 (descriptive)
corrects one sentence of 0046, 0022, 0025 and the `config/vllm.toml` comment: vLLM publishes its
`CacheConfig` as labels of `vllm:cache_config_info` on `/metrics` by default, and in full on
`/server_info` under `VLLM_SERVER_DEV_MODE`; llama.cpp's `/props` and `/metrics` publish none of
the six parameters; entry 0050 records the twelfth refuter's pass on 0049's source readings and its
refutation of the count: twenty-four validated hypotheses, not twenty-seven (0045's "eleven" is
eight). Entry 0051 registers the controls of a fourth family, SmolLM3-3B, on both engines
(`config/lsm3.toml`, `config/vsm3.toml`); entry 0052 records them: PASS on llama.cpp in both
configurations, FAIL on vLLM at block 32 (the render's first 38 tokens, which no nonce changes,
fill a block), block 128 not run. Entry 0053 closes the cell with no further run: 0052's head
corrected from 39 to 38, `config/m1sm3.toml` and `config/vm1sm3.toml` UNREGISTERED by decision,
the family's key-order prediction withdrawn by reading (both servers rebuild every tool of the
request's `tools` field before the template sees it; a `tools` key in `chat_template_kwargs`
bypasses that, and no driver sends one), and 0036's "the template normalises" corrected to the
servers. Entry 0054 records the thirteenth refuter's pass: 0052 `[VALIDATED]`, 0053's render
length and the reach of its two source readings corrected, three sentences recast. Entry 0055
(descriptive) corrects two sentences: in 0041, a conversation's first request carries the system
text and the tools alone, and after the first conversation its reuse is one below its length; in
0033, each cell of the table holds 5 trials, not 10. Entry 0056 registers the controls of a fifth
family on vLLM, Qwen3-0.6B served with two public LoRA adapters (`config/vq06.toml`);
entry 0057 registers five hypotheses on adapters and the prefix cache (`config/vm6.toml`): `H-M1VA32`,
`H-M6VX32`, `H-M6VN32`, `H-M6VP32` and `H-M6VS32`, `[STRETCH]` until entry 0058.
Entry 0058 states their results `[BASELINE]`: the controls pass, 5 of 5 trials, and all five
hypotheses held, 50 of 50 trials and 215 of 215 requests; the records and requests are committed
beside it.

## Rules
- The chassis is copied from lag-ladder, not shared. Never import `lag_ladder`, `linear_ceiling` or
  `tau2`; `tests/test_imports.py` refuses it.
- Never write a number into the ledger or a doc that was not recomputed from `corpus/` or
  `results/`. A fact from outside the repo carries a primary source and a retrieval date, or the
  word "unverified".
- Not measurable is never zero. "Floor" or "bound" precedes any zero in prose.
- A narrow detector is a defect, not a null.
- One hypothesis per instrument; ids and the two binding rules are in ledger 0001.
- A result is `[BASELINE]` when stated; `[VALIDATED]` comes only from a later entry that names an
  independent refuter, its brief, what it tried and what survived (ledger 0008, rule 5).
- Seeds and thresholds live in `config/*.toml`. Seeded randomness only via
  `prefix_mortality.rng.make_rng`; the per-run nonce only via `prefix_mortality.nonce.new_nonce`.
- A config with `registered_by = ""` is UNREGISTERED; no driver may run while it is empty. A
  `*_PENDING` pin is refused by name.
- Never edit a committed ledger entry or a sealed prediction; append.
- Ledger entries are short: what was registered, ruled or measured, its sources, its status.
- Keys live in `.env`, which is gitignored. Never write one to a log, a record or the terminal.
- Build what the next step calls. A module nothing imports does not belong here yet.

## Commands
```
.venv/Scripts/python.exe -m pytest -q                       # suite (synthetic, offline)
.venv/Scripts/python.exe -m prefix_mortality.seal verify
.venv/Scripts/python.exe -m prefix_mortality.lint_scope
.venv/Scripts/python.exe -m prefix_mortality.manifest check # `write` after adding corpus files
.venv/Scripts/python.exe -m prefix_mortality.ledger_check   # --against <rev> in CI
.venv/Scripts/python.exe -m prefix_mortality.recorded stats --dir corpus/recorded/tau2-airline-claude-3-7-sonnet
.venv/Scripts/python.exe -m prefix_mortality.controls probe --url URL    # bring an engine up; records nothing
.venv/Scripts/python.exe -m prefix_mortality.controls run --url URL --family qwen --model-path FILE
.venv/Scripts/python.exe -m prefix_mortality.summarize --run RUN_ID      # recomputes from disk; refuses on mismatch
.venv/Scripts/python.exe -m prefix_mortality.m1 probe --url URL --hypothesis H-M1L1 --sites system-0.240,user
.venv/Scripts/python.exe -m prefix_mortality.m1 run --url URL --hypothesis H-M1L1 --family qwen --model-path FILE
.venv/Scripts/python.exe -m prefix_mortality.m1 run --url URL --hypothesis H-M1L1SM3 --family smollm3 --model-path FILE --chat-template-path FILE   # lsm3.toml + m1sm3.toml; UNREGISTERED by decision (0053), refuses
.venv/Scripts/python.exe -m prefix_mortality.summarize_m1 --run RUN_ID
.venv/Scripts/python.exe -m prefix_mortality.m7 probe --url URL --hypothesis H-M7LD --family qwen --ks 1,12
.venv/Scripts/python.exe -m prefix_mortality.m7 run --url URL --hypothesis H-M7LD --family qwen --model-path FILE
.venv/Scripts/python.exe -m prefix_mortality.summarize_m7 --run RUN_ID
.venv/Scripts/python.exe -m prefix_mortality.m4 probe --url URL --hypothesis H-M4LS --family qwen --gaps 20,75 --props-at 18
.venv/Scripts/python.exe -m prefix_mortality.m4 run --url URL --hypothesis H-M4LD --family qwen --model-path FILE
.venv/Scripts/python.exe -m prefix_mortality.summarize_m4 --run RUN_ID
.venv/Scripts/python.exe -m prefix_mortality.m2 probe --url URL --hypothesis H-M2L1 --changes S1,S3
.venv/Scripts/python.exe -m prefix_mortality.m2 run --url URL --hypothesis H-M2L1 --family qwen --model-path FILE
.venv/Scripts/python.exe -m prefix_mortality.summarize_m2 --run RUN_ID
.venv/Scripts/python.exe -m prefix_mortality.m3 probe --url URL --hypothesis H-M3LD --changes T1,T2
.venv/Scripts/python.exe -m prefix_mortality.m3 run --url URL --hypothesis H-M3LD --family qwen --model-path FILE
.venv/Scripts/python.exe -m prefix_mortality.summarize_m3 --run RUN_ID
.venv/Scripts/python.exe -m prefix_mortality.vcontrols probe --url URL --pad-words 0 [--served-model ID]   # vLLM; records nothing; ID for a smoke of a later family
.venv/Scripts/python.exe -m prefix_mortality.vcontrols run --url URL --family qwen17 --block-size 32 --model-dir DIR
.venv/Scripts/python.exe -m prefix_mortality.summarize_vcontrols --run RUN_ID
.venv/Scripts/python.exe -m prefix_mortality.vm1 probe --url URL --hypothesis H-M1V32 --sites system-0.240,user
.venv/Scripts/python.exe -m prefix_mortality.vm1 run --url URL --hypothesis H-M1V32 --family qwen17 --model-dir DIR
.venv/Scripts/python.exe -m prefix_mortality.vm1 run --url URL --hypothesis H-M1V32SM3 --family smollm3 --model-dir DIR   # vsm3.toml + vm1sm3.toml; UNREGISTERED by decision (0053), refuses
.venv/Scripts/python.exe -m prefix_mortality.summarize_vm1 --run RUN_ID
.venv/Scripts/python.exe -m prefix_mortality.vm23 probe --experiment vm3 --url URL --hypothesis H-M3V32 --arms thinking-off,thinking-on
.venv/Scripts/python.exe -m prefix_mortality.vm23 run --experiment vm2 --url URL --hypothesis H-M2V32 --family qwen17 --model-dir DIR
.venv/Scripts/python.exe -m prefix_mortality.summarize_vm23 --experiment vm3 --run RUN_ID
.venv/Scripts/python.exe -m prefix_mortality.vm6 serve-args                       # vq06.toml's server args and env, as JSON
.venv/Scripts/python.exe -m prefix_mortality.vm6 probe --url URL --adapter-dir DIR   # loads meow and woof, tokenizes; no chat, records nothing
.venv/Scripts/python.exe -m prefix_mortality.vm6 run --url URL --cell controls --model-dir DIR --adapter-dir DIR --serve-log FILE [--work-dir DIR]   # or a vm6.toml id; registered by 0056 and 0057
.venv/Scripts/python.exe -m prefix_mortality.summarize_vm6 --run RUN_ID
.venv/Scripts/python.exe -m prefix_mortality.m8 probe --url URL --hypothesis H-M8LD --family qwen --task-ids 12,18 --turns 4
.venv/Scripts/python.exe -m prefix_mortality.m8 run --url URL --hypothesis H-M8LD --family qwen --c 6 --model-path PATH
.venv/Scripts/python.exe -m prefix_mortality.summarize_m8 --run RUN_ID            # --config m8l for runs under config/m8l.toml
.venv/Scripts/python.exe -m prefix_mortality.m5 probe --url URL --hypothesis H-M5LC --family qwen --task-ids 12
.venv/Scripts/python.exe -m prefix_mortality.m5 run --url URL --hypothesis H-M5LC --family qwen --model-path PATH
.venv/Scripts/python.exe -m prefix_mortality.summarize_m5 --run RUN_ID
.venv/Scripts/python.exe -m prefix_mortality.m6 probe --url URL --hypothesis H-M6LA --family qwen --server-argv '[...]' --server-log LOG
.venv/Scripts/python.exe -m prefix_mortality.m6 run --url URL --hypothesis H-M6LR --family qwen --server-argv '[...]' --server-log LOG --model-path PATH [--child-b-path PATH]
.venv/Scripts/python.exe -m prefix_mortality.summarize_m6 --run RUN_ID
```
On macOS/Linux the interpreter is `.venv/bin/python`. The project pins Python 3.12.

A driver's `run` refuses until a ledger entry registers its config: `config/controls.toml` and
`config/engines.toml` for the controls, and `config/m1.toml`, `config/m2.toml`, `config/m3.toml`,
`config/m4.toml` or `config/m7.toml` as well for edit position, serialization drift, templating, idle
expiry or eviction; `config/controls.toml` and `config/vllm.toml` for the V controls, plus `config/vm1.toml` for edit
position on vLLM (the vLLM engine pin lives in its own file because every committed llama.cpp record
hashes `config/engines.toml`, which therefore never changes); `config/l17.toml` for any run of the
`qwen17` family on llama.cpp (the third family's model pin, in its own file for the same reason —
and `config/m1.toml` is likewise sealed by the committed M1 records, so edit position on `qwen17`
lives in `config/m1q17.toml` with its own ids `H-M1L1Q17`/`H-M1LDQ17`, same CLIs; any later family
follows the same pattern through `config.FAMILY_FILES`, which maps a family to its llama.cpp file and
its vLLM file — `smollm3` → `config/lsm3.toml` (ggml-org f16 GGUF plus the owner's chat template
pinned, served by `--chat-template-file` because every published GGUF's embedded template renders no
`tools`) and `config/vsm3.toml` (bf16 safetensors, eight files at one revision, served as
`smollm3-3b`), with `config/m1sm3.toml` / `config/vm1sm3.toml` holding its edit-position ids
`H-M1L1SM3`/`H-M1LDSM3` and `H-M1V32SM3`/`H-M1V128SM3`; `lsm3`/`vsm3` registered by 0051, the two
edit-position files UNREGISTERED by decision (0053: no edit-position run for this family); a record of such a family hashes its family file under the file's stem); `config/vm3.toml`
and `config/vm2.toml` for templating and serialization drift on vLLM (`vm23` driver, arms in place
of sites, vm1's formula verbatim); `config/m8.toml` for lifespan on recorded runs (`m8` driver: the
vendored conversations replayed one request per assistant turn with no nonce, `--c` conversations in
round robin, the prediction being the pinned server's slot and prompt-cache policy in `slotsim`
over the stored token lists; `m8.toml` restates `m7.toml`'s geometry and cache size because that
file is sealed by its records; `config/m8l.toml` is the same file with Llama's template date pinned —
`m8 run --config m8l` — because Llama renders the day's date and M8's nonce-free bodies collide in the
request store across days; records name the config they hashed); `config/m5.toml` for rebuild (`m5` driver: a recorded conversation in
full, then compacted at its midpoint by a `trim` or a `summary`, M1's two rules plus the `--cache-reuse`
walk); `config/m6.toml` for model switch and restart (`m6` driver: it starts and stops the server itself
through `procs.Subprocess` from `--server-argv`, router cells with child B pinned in that file, a
restart cell with `--slot-save-path`; records carry a process generation, never the command line);
`config/vq06.toml` for the adapter controls (the `qwen06` family served with adapters: the server's
arguments and environment, the two adapters' pins, the output check) and `config/vm6.toml` as well for
the five adapter cells (`vm6` driver: one freshly started server per cell, adapters loaded and
reloaded in place at run time, records name folders by label; `vq06.toml` registered by 0056,
`vm6.toml` by 0057).
Every llama.cpp experiment's `run` also refuses a server that does not report the number of
slots its hypothesis requires; `m7 run` and `m4 run` refuse one that reports no slot context, and send
no trial whose anchor does not fit it. `m4` sends nothing inside a gap but one `GET /props` at its
end: at the pinned commit a render or a tokenization wakes a sleeping server. After a run, `manifest
write`, then commit the new files under `corpus/`.

`tools/render_tau2_prefix.py` is not run by this venv: it needs an interpreter with tau2 installed
from a checkout at the pinned commit, with the package versions in
`corpus/base_prefix/tau2-airline/environment.txt`. It refuses to overwrite a fixture, and its hash is
in the fixture's provenance, so editing it turns `tests/test_base_prefix.py` red until a re-render.

## Layout
`src/prefix_mortality/` — `hashing` · `rng` · `seal` · `ledger_check` · `lint_scope` (chassis) ·
`config` (seal, controls, m1, m2, m3, m4, m5, m6, m7, m8, engines, vllm, vm1, vm2, vm3, l17, m1q17, vq06, vm6; `FAMILY_FILES` and the
family-file loaders `load_l17_config` / `load_vfamily_config` for later families) · `nonce` · `manifest` · `llamacpp` (engine client) ·
`record` (request log) · `clock` (time as the drivers read it) · `controls` (driver) · `summarize` (the rules, and the recomputation) · `edits`
(one word replaced at a named site) · `m1` (driver) · `summarize_m1` (its rules, and the recomputation)
· `m7` (driver: anchor, K foreign requests, resend) · `summarize_m7` (its rule, and the recomputation)
· `m4` (driver: anchor, a gap, one `GET /props`, resend) · `summarize_m4` (its rule, and the recomputation)
· `serialize` (the six re-serializations of the tools) · `pairs` (two-request evaluation shared by M2
and M3) · `m2`, `summarize_m2` (serialization drift) · `m3`, `summarize_m3` (templating) · `recorded` (the
vendored tau2 simulations: extract with provenance, load, statistics) · `vllm` (the V engine client:
chat-shaped tokenize + detokenize give the render; reuse read from usage details) · `vcontrols`,
`summarize_vcontrols` (the V controls: block arithmetic, measured write side) · `vm1`,
`summarize_vm1` (edit position on V: the block formulas on the first differing token) · `vm23`,
`summarize_vm23` (templating and serialization drift on V, arms over vm1's formula) · `replay`
(a recorded conversation as chat requests at turn t; trim or summary compaction) · `slotsim` (the
pinned server's slot and prompt-cache policy as a pure predictor; the `--cache-reuse` walk) · `m8`,
`summarize_m8` (lifespan on recorded runs: the policy over the stored token lists, per-conversation
share and deaths) · `m5`, `summarize_m5` (rebuild: full then compacted, prefix/threshold/walk) ·
`procs` (a server process under the driver: start, health, stop, generation) · `m6`, `summarize_m6`
(model switch through the router, restart with slot save/restore) · `vm6`, `summarize_vm6` (adapters
on V: the qwen06 controls and five adapter cells, one block rule over the adapter's key).
`config/` — `seal.toml`, `controls.toml`, `m1.toml`, `m2.toml`, `m3.toml`, `m4.toml`, `m5.toml`,
`m6.toml`, `m7.toml`, `m8.toml`, `m8l.toml`, `engines.toml`, `vllm.toml`, `vm1.toml`, `l17.toml`,
`m1q17.toml`, `vm2.toml`, `vm3.toml`, `lsm3.toml`, `vsm3.toml`, `m1sm3.toml`, `vm1sm3.toml`, `vq06.toml`,
`vm6.toml`.
`ledger/` — `ledger.md`, `predictions/`.
`corpus/` — `base_prefix/tau2-airline/`, `recorded/tau2-airline-claude-3-7-sonnet/` (50 simulations +
`provenance.json`), `live/`, `requests/`, `MANIFEST.json`. `tools/` —
`render_tau2_prefix.py`. `results/` — gitignored past its placeholder.

## State
The controls (ledger 0002) ran on llama.cpp with two models and passed
on both: at the server's defaults every write and scramble reused 0 (ledger 0003); with the server
started with `--parallel 1` they reused the shared head and stayed within the bound (ledger 0004).
Ledger 0005 reads the cause in source (idle slots are cleared at the defaults), closes the controls,
and rules that an experiment depending on partial reuse runs with `--parallel 1`. Ledger 0006
registers edit position as `H-M1L1` (one slot) and `H-M1LD` (the defaults). Both are HELD on both
models (ledger 0007, 0009): with one slot every trial reused exactly the tokens before the first one
that differed; at the defaults it reused them above about a tenth of the prompt and nothing below,
the change bracketed between 0.0945 and 0.1048 of the prompt. Ledger 0008 adds rule 5: `[VALIDATED]`
only through an independent refuter's entry; 0010 and 0011 record the refuters' passes, and both
hypotheses are `[VALIDATED]`. Eviction by intervening requests (M7: an anchor, K foreign requests one
at a time, the anchor again) is `H-M7LD`, registered by ledger 0012 at the defaults only and HELD on
both models (ledger 0013): the resend reused *n* − 1 at every *K* up to 11 and 0 from *K* = 12, where
the anchor and the first *K* − 1 foreign prompts stop fitting in the 8192 MiB prompt cache. It is
`[VALIDATED]` (ledger 0014). Serialization drift (M2: six re-serializations of the tools) and
templating (M3: a date argument and a thinking switch)
are `H-M2L1` (one slot) and `H-M3L1`, `H-M3LD` (one slot, defaults), registered by ledger 0015 and
HELD on both models (0016, 0017): re-indenting or reordering a tool's keys changes nothing, reordering
the tools or a schema's properties ends the prefix at that point; Llama's template date, the 24th
token, ends the whole prefix at the defaults, and Qwen's thinking switch costs the last four tokens.
All three are `[VALIDATED]` (ledger 0018), so every hypothesis on this engine is. Idle expiry (M4: an
anchor, a gap, one `GET /props`, the anchor again) is `H-M4LD` (the defaults, gaps of 0, 2, 4, 60 and
600 s) and `H-M4LS` (`--sleep-idle-seconds 60`, gaps of 20 and 100 s), registered by ledger 0019 and HELD
on both models (ledger 0020): at the defaults every resend reused *n* − 1 out to 600 s with the server
awake throughout; with the timer on, *n* − 1 at 20 s and 0 at 100 s with the server asleep before each
resend. Both are `[VALIDATED]` (ledger 0021), so every hypothesis on this engine is. Fifty recorded tau2 airline conversations
(one trial per task, claude-3-7-sonnet agent) are vendored under `corpus/recorded/` with their provenance;
`recorded stats` reports their turn counts and the idle the serving side sees between an agent's
requests (0.0 s median, 1.5 s at the 90th percentile, 3.9 s at most in these runs). The V instrument
(vLLM at a pinned commit, CPU backend on the same machine, Qwen3-1.7B bf16, block sizes 32 and 128) is
built as `vllm`, `vcontrols` and `summarize_vcontrols` with its own stand-in and registered by ledger
0022 (`config/vllm.toml`, `registered_by = "0022"`); the controls passed at both block sizes (ledger
0023) and are `[VALIDATED]` (ledger 0024, an independent refuter) — at these prompt lengths the
records do not witness the block size (its multiples coincide below *n* mod 128 = 32), which 0023
discloses and 0024 confirms by recomputation. No vLLM hypothesis is registered yet. On V a cache hit is block-aligned
and capped at *n* − 1, and the write side is measured: `created_cache_tokens` counts the prompt's full
blocks that were not a hit and never a generated token (it is finalized at the first output emission;
an earlier generated-inclusive reading was refuted on the live server, 2026-10-09). A chat that
carries tools is sent with `tool_choice: "none"`: the server refuses the default "auto" without a
tool-call parser. The CPU backend refuses any `--block-size` that is not a multiple of 32 — block 32
replaced the GPU default 16 by ruling of 2026-10-09. Edit position on V (`H-M1V32`, `H-M1V128`: one
word replaced at the same sites as M1, byte-identical across engines by ruling of 2026-10-10; cached
= floor(min(*d*, *n* − 1)/*B*)·*B*, created completes floor(*n*/*B*)·*B*) is built as `vm1` and
`summarize_vm1` and registered by ledger 0025 (`config/vm1.toml`, `registered_by = "0025"`): both
`HELD` by ledger 0026 (ALL MATCH, 65 of 65 trials each; 57 of 65 discriminate the block size, so
the flag's effect is record-witnessed) and `[VALIDATED]` by ledger 0027's refuter pass. The
cross-engine cell (Qwen3-1.7B as the owner's Q8_0 GGUF on llama.cpp, family `qwen17`) is built as
`config/l17.toml` + `config/m1q17.toml` (sites byte-identical to m1's, held by a test) and
registered in two steps per the rulings of 2026-10-11: ledger 0028 registered `config/l17.toml`
(controls for the family — PASS in both configurations, `[BASELINE]` by ledger 0029); ledger 0030
registered `config/m1q17.toml` (`H-M1L1Q17`, `H-M1LDQ17`); ledger 0031 holds both `HELD`
`[BASELINE]` (ALL MATCH, 65 of 65 counted each; the 0.10 cliff brackets at 0.0950/0.1044 on this
tokenizer). Ledger 0032 (descriptive): the two engines put each edit at the same position within
nonce jitter, all 13 sites. Ledger 0033 (descriptive): the comparison table — one edit, four
prices; vLLM trails one-slot by at most B−1, the defaults cliff zeroes the three low sites; at
system-0.000 block 128 both pay 0 — see 0034's correction). Ledger 0034: the eighth refuter passed
the whole cell — H-M1L1Q17 and H-M1LDQ17 `[VALIDATED]`, twelve validated hypotheses across two
engines, two prose sentences corrected (0031's n-row label; 0033's low-site sentence). The blog's
central figure is measured. M3 and M2 are ported to V as `vm23` (arms: thinking-off/on;
keyorder/properties — the probes of 2026-10-11 found BOTH engines append the think block, normalise
function key order and preserve property order, so the registered contrast is price only) and
registered by ledger 0035 (`config/vm3.toml`, `config/vm2.toml`, both `registered_by = "0035"`);
ledger 0036 holds all four `HELD` and ledger 0037 makes them `[VALIDATED]` after the ninth refuter
— sixteen validated hypotheses across two engines (ALL MATCH, 10 of 10 each: appended think block and
normalised key order price as an identical resend at both block sizes; preserved property order
dies at the first reordered tool and block 128 recomputes 64 more tokens than block 32 for the
same *d*). Ledger 0038 registers lifespan on recorded runs (`config/m8.toml`, `registered_by =
"0038"`): `H-M8L1` (one slot, the 50 conversations one after another) and `H-M8LD` (defaults, the C
longest interleaved, C in {2, 6, 12}), both `[STRETCH]`, not run; the prediction is the pinned
server's slot and prompt-cache policy (`slotsim`), read from the source and probed live on both
models before registration. Rebuild (M5: `config/m5.toml`, `trim` and `summary` arms, cells
`H-M5L1`/`H-M5LD`/`H-M5LC`, the last under `--cache-reuse 256`) and model switch and restart (M6:
`config/m6.toml`, router cells `H-M6LA`/`H-M6LB` with child B `qwen17q4` pinned there, restart cell
`H-M6LR` with slot save/restore) are registered by ledgers 0039 and 0040 and held by 0042 and 0043
`[BASELINE]` (120 of 120 M5 trials: a trim is shifted whole under `--cache-reuse 256`, a summary
costs everything after it, the defaults pay everything after the cut; 24 of 24 M6 trials: the switch
to B and back finds A's slot alive under `--models-max 4`, reads 0 under `--models-max 1`, a bare
restart reads 0 and a saved slot reads n - 1). Every cause of 0001 is now measured on llama.cpp.
Ledger 0045: the tenth refuter passed all eleven (own policy and walk implementations from the
source, every prediction and control reproduced) — `[VALIDATED]`, twenty-four validated hypotheses
across two engines (0045 and 0048 say twenty-seven; 0050 corrects the count: 16 + 8, not 16 + 11); three prose figures corrected (0042's llama full-request reuse is 3,910–3,912
with similarity 0.25–0.39; 0041's llama death-loss median is 2,550, 2,888 the mean; 0038's turn range
is 6 to 52). Ledger 0046 (descriptive, no run) indexes the parameters that priced every death and
that no client can read from either server — the block size on vLLM; the cache size, similarity
threshold, cache-reuse chunk, idle-slot flags and timer on llama.cpp — each read back from behaviour;
it is the evidentiary base for the one feature request the blog builds toward (operator's call to
file). The four llama runs under `m8l` are the last planned Mac work. Ledger 0041 holds `H-M8L1` and `H-M8LD` `[BASELINE]` on seven runs (2,374 requests ALL
MATCH; one slot: shares 0.96/0.97, no deaths; interleaved: shares fall to 0.73 at C = 12 with a death
on most turns, the cache searched only past twice the head, evictions at C = 12); the llama C = 12 run
could not be made — Llama's template writes the date and M8's nonce-free bodies collide in the request
store across days. Ledger 0044 registers `config/m8l.toml` (`registered_by = "0044"`, the same values
with `date_string = "11 Oct 2026"` for Llama) so the four llama cells can be rerun as one set under
one configuration. Ledger 0047 holds them: four runs, 1,337 of 1,337 requests match, 415 deaths; the
C = 1, 2 and 6 runs reproduce 0041's per-request reuse series exactly (bodies differ by the kwarg
only) and supersede 0041's llama runs for the llama half; the C = 12 cell reads share 0.7454, 229
deaths of 297, every dead request back at the 5,615-token head, 48 cache searches against qwen's 93
and no eviction (predicted by the geometry) — the eviction regime stays measured on qwen alone. The
Ledger 0048: the eleventh refuter passed 0047 (own policy implementation, all 1,337 requests and
0041's 2,377 reproduced, identity with 0041's llama runs confirmed request for request) —
`[VALIDATED]` on the llama set; two sentences corrected: the search gate is f_keep over the SLOT'S
held prompt (0038's wording), and "no eviction occurred" overstates — `evicted` is a prediction
field, the llama C = 12 records only show no eviction that changed a reuse and bound the effective
cache above about 5,000 MiB (the refuter's simulation), so eviction is witnessed on qwen alone.
Ledger 0049 (descriptive, source read at both pins, no server contacted): 0046's "no client can read
from either server's self-description" is as read for llama.cpp (`/props` and the off-by-default
`/metrics` carry none of the six parameters) but overstated for vLLM, which emits every `CacheConfig`
field as string labels of `vllm:cache_config_info` on `/metrics` under a default-on logger (the V
runs never passed `--disable-log-stats`) and dumps the whole config on `/server_info` under a
development flag; the same sentence in 0022, 0025 and the sealed `config/vllm.toml` comment is
corrected by reading. The vLLM request narrows to promotion of those fields, typed, onto the API a
client calls; the llama.cpp request is unchanged. Phase 1 is closed on both engines; Phase 2 (one
blog post, both engines, vLLM's request the headline, by the rulings of 2026-10-12) is next, then on
the operator's ruling the requests upstream. Phase 1 was reopened on 2026-10-23 for one cell, the
SmolLM3-3B family on both engines (0051): its controls pass on llama.cpp, fail on vLLM at block 32
and are not run at block 128 (0052). 0053 closes it without another run, by the operator's
ruling of 2026-11-02: publish first, and a second family on vLLM, if ever, on another machine
after publication as its own design. The refuter's pass is 0054; the reopening ends there, and
the post is next.
