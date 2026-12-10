"""A stand-in for a vLLM OpenAI-compatible server, for tests only.

It follows what was read at the pinned commit (config/vllm.toml):
  * the prefix cache is a store of hashed FULL blocks of `block_size` tokens; a request's hit is the
    longest chain of stored blocks that prefixes its prompt, capped at the prompt length minus one
    ("we must recompute the last token to obtain logits", vllm/v1/core/kv_cache_manager.py 290-295),
    so the hit is the largest block multiple strictly below n when everything matches;
  * after a request finishes, every full block of its sequence INCLUDING the generated tokens is
    stored — but `created_cache_tokens` is finalized at the FIRST output emission, before any
    generated token is cached, so it reports only the prompt's full blocks that were not a hit:
    max(0, floor(n / B) * B - hit) (PrefillStats.finalize over estimate_cached_tokens; the
    generated-inclusive reading was refuted on the live server at the pin, 2026-10-09);
  * `cached_tokens` and `created_cache_tokens` ride in `usage.prompt_tokens_details` only when the
    server enables prompt-token details; without the flag the key is absent;
  * `POST /tokenize` takes the chat shape and returns ids, BPE-internal pieces and the count;
    `POST /detokenize` returns the text; `GET /version` and `GET /v1/models` identify the server.
  * the pieces do not join back to the rendered text (byte-level BPE); the fake fakes that too, by
    emitting a marker piece for whitespace;
  * a chat whose body carries `tools` under the default "auto" tool choice is refused with HTTP 400
    unless the server runs a tool-call parser; `tool_choice: "none"` is accepted (observed on the
    server at the pin, 2026-10-09). /tokenize takes no tool_choice and renders the tools either way.

Adapters, as read at the pin (vllm/entrypoints/openai/models/serving.py 167-275, the worker's
adapter manager, vllm/v1/core/kv_cache_utils.py 584):
  * `POST /v1/load_lora_adapter` answers plain text; a loaded name is refused (400) unless
    `load_inplace` is set; a path with no adapter is refused (404 here);
  * an adapter's request hashes its blocks under the key ("lora", name, path), so another name or
    another path is another key, and the base model's blocks carry no adapter key;
  * an adapter's weights are read from its adapter_* files at load; an in-place load re-reads them, and the
    in-place flag stays set on the stored request, so every later request under the name re-reads
    the files (as read at the pin);
  * generated ids come from a fixed candidate set per position, with log probabilities drawn from the
    weights and the prompt, so two weights can choose one id with different log probabilities, as
    `<think>` is chosen at the first position under every identity on the real server.

Modes beyond "faithful" break a rule on purpose so a driver can be shown going red: "no_details"
omits prompt_tokens_details; "no_cache" serves with the prefix cache off (hit 0, nothing stored);
"sticky" reports a full-looking hit for every request. LoRA modes break one adapter rule each:
"flush_on_load" drops every stored block at an in-place load; "name_key" keys an adapter by name
only; "no_reread" keeps the old weights through an in-place load; "base_weights" computes every
adapter with the base model's weights; "no_lora_key" keys no adapter at all. This file is written
from the same reading as the drivers it tests: a pass shows they agree with the reading, not that
the reading is right.
"""
import hashlib
import json
import re
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODES = ("faithful", "no_details", "no_cache", "sticky")
LORA_MODES = ("faithful", "flush_on_load", "name_key", "no_reread", "base_weights", "no_lora_key")
_SPECIAL = re.compile(r"(<\|im_start\|>|<\|im_end\|>)")
_PIECE = re.compile(r"\s+|\w+|[^\w\s]")
GEN_TOKENS = 1                              # the controls generate one token
CANDIDATES = 5                              # candidate ids per generated position


class Engine:
    def __init__(self, mode: str = "faithful", version: str = "0.31.1rc1.dev8+gb6d8e8afd",
                 served: str = "qwen3-1.7b", block_size: int = 16, lora_mode: str = "faithful"):
        assert mode in MODES, mode
        assert lora_mode in LORA_MODES, lora_mode
        self.mode, self.version, self.served, self.block_size = mode, version, served, block_size
        self.lora_mode = lora_mode
        self.ids: dict[str, int] = {}
        self.blocks: set[tuple] = set()      # a stored full block: (key, index, token ids of blocks 0..index)
        self.adapters: dict[str, dict] = {}  # name -> {"path", "weights", "inplace"}
        self.requests = 0

    @staticmethod
    def _read_weights(path: str) -> str | None:
        """The adapter's files the server reads (adapter_config.json, adapter_model.*); any other file in
        the folder, such as a README, does not change the weights."""
        d = Path(path)
        files = sorted(f for f in d.iterdir() if f.name.startswith("adapter_")) if d.is_dir() else []
        if not files:
            return None
        h = hashlib.sha256()
        for f in files:
            h.update(f.name.encode("utf-8") + b"\0" + f.read_bytes() + b"\0")
        return h.hexdigest()

    def load_adapter(self, body: dict) -> tuple[int, str]:
        name, path, inplace = body.get("lora_name"), body.get("lora_path"), bool(body.get("load_inplace"))
        if not name or not path:
            return 400, "Both 'lora_name' and 'lora_path' must be provided."
        if name in self.adapters and not inplace:
            return 400, (f"The lora adapter '{name}' has already been loaded. If you want to load the adapter "
                         "in place, set 'load_inplace' to True.")
        weights = self._read_weights(path)
        if weights is None:
            return 404, f"Loading lora {name} failed: No adapter found for {path}"
        if inplace and self.lora_mode == "flush_on_load":
            self.blocks.clear()
        if inplace and self.lora_mode == "no_reread" and name in self.adapters:
            weights = self.adapters[name]["weights"]
        self.adapters[name] = {"path": path, "weights": weights, "inplace": inplace}
        return 200, f"Success: LoRA adapter '{name}' added successfully."

    def model_ids(self) -> list[str]:
        return [self.served] + list(self.adapters)

    def identity(self, model) -> tuple | None:
        """(block key, weights) of a request's model name; None for a name the server does not serve."""
        if model == self.served:
            return None, "base"
        a = self.adapters.get(model)
        if a is None:
            return None
        if self.lora_mode == "no_lora_key":
            key = None
        elif self.lora_mode == "name_key":
            key = ("lora", model)
        else:
            key = ("lora", model, a["path"])
        weights = a["weights"]
        if a["inplace"] and self.lora_mode != "no_reread":
            weights = self._read_weights(a["path"]) or weights       # the flag stays set: re-read per request
        return key, "base" if self.lora_mode == "base_weights" else weights

    def generate(self, weights: str, ids: list[int], positions: int) -> list[tuple[int, float, list]]:
        """Per position: the chosen id, its log probability, and the candidates best first."""
        prompt = hashlib.sha256(json.dumps(ids).encode("ascii")).hexdigest()
        out = []
        for pos in range(positions):
            cands = []
            for j in range(CANDIDATES):
                h = hashlib.sha256(f"{weights}|{prompt}|{pos}|{j}".encode("ascii")).hexdigest()
                cands.append((10 ** 6 + 10 * pos + j, -int(h[:8], 16) / 0xFFFFFFFF * 8.0))
            cands.sort(key=lambda c: -c[1])
            out.append((cands[0][0], cands[0][1], cands))
        return out

    def render(self, messages: list, tools: list | None, template_kwargs: dict | None = None) -> str:
        out = ""
        for m in messages:
            out += f"<|im_start|>{m['role']}\n{m['content']}"
            if m["role"] == "system" and tools:
                # function-level keys sorted, everything nested kept in order: the real template
                # renders function key order insensitively but PRESERVES property order (probes of
                # 2026-10-11 at the pin, matching llama.cpp's S2/S5 vs S4 in entry 0016)
                norm = [{"type": t.get("type"), "function": {k: t["function"][k] for k in sorted(t["function"])}}
                        for t in tools]
                out += "\n<tools>" + json.dumps(norm) + "</tools>"
            out += "<|im_end|>\n"
        out += "<|im_start|>assistant\n"
        if template_kwargs is not None and template_kwargs.get("enable_thinking") is False:
            # the real template APPENDS an empty think block when thinking is disabled (same probe);
            # enable_thinking true is the default and changes nothing
            out += "<think>\n\n</think>\n\n"
        return out

    def tokenize(self, text: str) -> list[dict]:
        """Chat markers are single tokens, as the real tokenizer's special tokens are; whitespace
        pieces get a marker string, as byte-level BPE pieces are not the text itself."""
        toks = []
        for part in _SPECIAL.split(text):
            pieces = [part] if _SPECIAL.fullmatch(part) else _PIECE.findall(part)
            for p in pieces:
                piece = "Ċ" if p.isspace() else p
                toks.append({"id": self.ids.setdefault(p, len(self.ids) + 1), "piece": piece})
        return toks

    def _chain(self, ids: list[int], k: int, key=None) -> tuple:
        b = self.block_size
        return (key, k, tuple(ids[: k * b]))

    def _hit(self, ids: list[int], key=None) -> int:
        if self.mode == "no_cache":
            return 0
        n, b = len(ids), self.block_size
        k_cap = (n - 1) // b                                      # the hit is capped at n - 1, block-aligned
        if self.mode == "sticky":
            return k_cap * b
        k = 0
        while k + 1 <= k_cap and self._chain(ids, k + 1, key) in self.blocks:
            k += 1
        return k * b

    def chat(self, body: dict) -> dict:
        key, weights = self.identity(body.get("model"))
        ids = [t["id"] for t in self.tokenize(self.render(body["messages"], body.get("tools"),
                                                          body.get("chat_template_kwargs")))]
        n = len(ids)
        cached = self._hit(ids, key)
        self.requests += 1
        positions = body.get("max_tokens", GEN_TOKENS)
        gen = self.generate(weights, ids, positions)               # ids >= 10**6 never collide with prompt ids
        seq = ids + [g[0] for g in gen]
        if self.mode != "no_cache":
            for k in range(1, len(seq) // self.block_size + 1):
                self.blocks.add(self._chain(seq, k, key))
        # reported at first emission: only the prompt's full blocks carry a hash by then
        created = max(0, (n // self.block_size) * self.block_size - cached)
        choice = {"message": {"role": "assistant", "content": "ok"}}
        if body.get("logprobs"):
            as_id = body.get("return_tokens_as_token_ids")
            tok = (lambda i: f"token_id:{i}") if as_id else (lambda i: f"tok{i}")
            top = body.get("top_logprobs") or 0
            choice["logprobs"] = {"content": [{"token": tok(i), "logprob": lp,
                                               "top_logprobs": [{"token": tok(ci), "logprob": cl}
                                                                for ci, cl in cands[:top]]}
                                              for i, lp, cands in gen]}
        out = {"choices": [choice],
               "usage": {"prompt_tokens": n, "completion_tokens": positions, "total_tokens": n + positions,
                         "prompt_tokens_details": {"cached_tokens": cached, "created_cache_tokens": created}}}
        if self.mode == "no_details":
            del out["usage"]["prompt_tokens_details"]
        return out


def _handler(engine: Engine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _reply(self, payload, status: int = 200):
            text = isinstance(payload, str)
            data = payload.encode("utf-8") if text else json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/plain" if text else "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/version":
                self._reply({"version": engine.version})
            elif self.path == "/v1/models":
                self._reply({"object": "list", "data": [{"id": m, "object": "model"} for m in engine.model_ids()]})
            else:
                self._reply({"status": "ok"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            if self.path == "/v1/load_lora_adapter":
                status, text = engine.load_adapter(body)
                self._reply(text if status == 200 else {"error": {"message": text, "code": status}}, status=status)
                return
            if "model" in body and self.path != "/detokenize" and engine.identity(body["model"]) is None:
                self._reply({"error": {"message": f"The model `{body['model']}` does not exist.",
                                       "type": "NotFoundError", "code": 404}}, status=404)
                return
            if self.path == "/tokenize":
                if "prompt" in body:
                    toks = engine.tokenize(body["prompt"])
                else:
                    toks = engine.tokenize(engine.render(body["messages"], body.get("tools"),
                                                         body.get("chat_template_kwargs")))
                self._reply({"count": len(toks), "max_model_len": 16384, "tokens": [t["id"] for t in toks],
                             "token_strs": [t["piece"] for t in toks]})
            elif self.path == "/detokenize":
                back = {v: k for k, v in engine.ids.items()}
                self._reply({"prompt": "".join(back[i] for i in body["tokens"])})
            elif body.get("tools") and body.get("tool_choice") != "none":
                self._reply({"error": {"message": '"auto" tool choice requires --enable-auto-tool-choice'
                                                  ' and --tool-call-parser to be set',
                                       "type": "BadRequestError", "param": None, "code": 400}}, status=400)
            else:
                self._reply(engine.chat(body))
    return Handler


@contextmanager
def serve(mode: str = "faithful", **engine_kw):
    engine = Engine(mode, **engine_kw)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(engine))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", engine
    finally:
        server.shutdown()
        server.server_close()
