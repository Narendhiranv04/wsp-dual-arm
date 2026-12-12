"""Minimal reasoning-agent loop over an OpenAI-compatible chat API (local llama.cpp or GPT-OSS on Groq).

The agent only proposes: it calls whitelisted tools whose arguments are validated against JSON schemas, under hard
budgets on model calls, tool calls and tokens. Tools are deterministic Python functions supplied by the experiment;
they execute numerics and return compact JSON. Every message, tool call and token count is logged (JSONL, outside
Git). backend="none" runs the same session without a model (the deterministic baseline supplies its own plan).
API keys are read from the environment or a key file outside the repository and are never logged.
"""
import json
import os
import time
import urllib.error
import urllib.request

BACKENDS = {
    "llamacpp": {"url": "http://127.0.0.1:{port}/v1/chat/completions", "model": "qwen3.8-27b-q5_k_m", "key_env": None,
                 # output cap only (decoding unchanged): a greedy 19k-token runaway held the single slot (2026-12-10);
                 # harness v5 (2026-12-12): 8192 -> 12288 (v2/v3 programmers were cut 8 and 5 times; 32k context)
                 "sampling": {"max_tokens": 12288}, "no_think_retry": True},
    "qwen14": {"url": "http://127.0.0.1:{port}/v1/chat/completions", "model": "qwen3-14b-q8_0", "key_env": None,
               # greedy decoding loops in Qwen3 thinking mode (measured: 15k-token runaway); Qwen's recommended
               # thinking-mode sampling with a fixed seed (reproducible with one llama.cpp slot), bounded output
               "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "max_tokens": 8192},
               "no_think_retry": True},
    # local GPT-OSS-120B (bartowski MXFP4_MOE GGUF, llama.cpp --jinja harmony template, all MoE experts in host RAM:
    # 3.9 GB GPU, ~193 tok/s prompt, ~9 tok/s generation, tool-call test 10/10; measured 2026-12-10)
    "gptoss": {"url": "http://127.0.0.1:{port}/v1/chat/completions", "model": "gpt-oss-120b-mxfp4", "key_env": None,
               # harness v5 (declared before GPT-OSS G4.1 v2): output cap 8192 -> 12288, as for llamacpp
               "sampling": {"max_tokens": 12288, "chat_template_kwargs": {"reasoning_effort": "medium"}}},
    "groq": {"url": "https://api.groq.com/openai/v1/chat/completions", "model": "openai/gpt-oss-120b",
             "key_env": "GROQ_API_KEY"},
}

ROLES = {
    "analyst": "You are the network analyst. Using only tool outputs, map the policy architecture: where both arms' "
               "information enters, where it mixes, and which existing tensors could carry a coordination edit.",
    "investigator": "You are the coordination investigator. From measured rollouts and counterfactual contrasts, state "
                    "testable hypotheses about cross-arm dependence. Each hypothesis must give a numeric prediction and "
                    "the observation that would falsify it.",
    "programmer": "You are the weight programmer. Propose explicit edits to existing tensors only, choosing among the "
                  "provided operators and budgets. Explain the layer, representation, parameters, operator, predicted "
                  "behavioural change, likely side effects and the preservation test.",
    "evaluator": "You are the evaluator. Run the deterministic evaluator on the selected candidate. The acceptance "
                 "criteria are fixed and decide the outcome; you report the decision, the measured numbers and "
                 "what they mean physically. Never reinterpret a failed criterion as a pass.",
}
RULES = ("Rules: no training of any kind; never request final-test data; do not invent numbers - cite tool outputs; "
         "the evaluator's acceptance criteria are fixed. Use only the listed tools; when done, write the final JSON "
         "object as plain message content, never as a tool call.")


def _key(env_name):
    if not env_name:
        return None
    if os.environ.get(env_name):
        return os.environ[env_name]
    path = os.path.expanduser("~/.config/wsp/groq.env")
    if os.path.exists(path):
        for line in open(path):
            if line.startswith(env_name + "="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError(f"{env_name} not set")


def _validate(args, schema):
    req = schema.get("required", [])
    props = schema.get("properties", {})
    missing = [k for k in req if k not in args]
    extra = [k for k in args if k not in props]
    if missing or extra:
        raise ValueError(f"missing {missing}, unexpected {extra}")
    for k, v in args.items():
        p = props[k]
        if "enum" in p and v not in p["enum"]:
            raise ValueError(f"{k}={v!r} not in {p['enum']}")
        if v is None and k not in req:
            continue
        types = p.get("type") if isinstance(p.get("type"), list) else [p.get("type")]
        if "number" in types and not isinstance(v, (int, float)):
            raise ValueError(f"{k} must be a number")


class Session:
    def __init__(self, backend, role, tools, log_path, budget=None, port=8080, temperature=0.0, seed=0):
        self.backend, self.role, self.tools, self.log_path = backend, role, tools, log_path
        self.budget = {"calls": 20, "tool_calls": 40, "tokens": 200_000, **(budget or {})}
        self.used = {"calls": 0, "tool_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "rejected": 0}
        self._no_think = False
        self.cfg = dict(BACKENDS.get(backend, {}))
        if self.cfg:
            self.cfg["url"] = self.cfg["url"].format(port=port)
        self.temperature, self.seed = temperature, seed
        self.messages = [{"role": "system", "content": ROLES[role] + "\n" + RULES}]
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)

    def _log(self, kind, payload):
        with open(self.log_path, "a") as f:
            f.write(json.dumps({"t": time.time(), "backend": self.backend, "role": self.role, "kind": kind,
                                **payload}, default=str) + "\n")

    def _post(self, body):
        headers = {"Content-Type": "application/json", "User-Agent": "wsp-agent/0.1"}  # default urllib UA is blocked
        key = _key(self.cfg.get("key_env"))
        if key:
            headers["Authorization"] = f"Bearer {key}"
        attempt, waited = 0, 0.0
        while True:
            req = urllib.request.Request(self.cfg["url"], json.dumps(body).encode(), headers)
            try:
                with urllib.request.urlopen(req, timeout=1200) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")
                daily = "per day" in msg   # free-tier daily token cap (rolling window): wait it out, no paid tier
                if e.code == 429 and (attempt < 5 or (daily and waited < 26 * 3600)):
                    wait = float(e.headers.get("retry-after", 10)) + 1
                    wait = min(wait, 1800.0) if daily else min(wait, 90.0)
                    self._log("rate_limited", {"attempt": attempt, "daily": daily, "wait_s": wait, "body": msg[:500]})
                    time.sleep(wait)
                    attempt, waited = attempt + (not daily), waited + wait
                    continue
                raise RuntimeError(f"HTTP {e.code}: {msg[:8000]}") from None

    def _specs(self):
        return [{"type": "function", "function": {"name": n, "description": t["description"],
                                                  "parameters": t["schema"]}} for n, t in self.tools.items()]

    def run(self, user_msg):
        """Run until the model returns a final message or a budget is exhausted. Returns (final_text, usage)."""
        self.messages.append({"role": "user", "content": user_msg})
        self._log("user", {"content": user_msg})
        if self.backend == "none":
            return None, self.used
        while True:
            spent = self.used["prompt_tokens"] + self.used["completion_tokens"]
            if self.used["calls"] >= self.budget["calls"] or spent >= self.budget["tokens"]:
                self._log("budget_exhausted", {"used": self.used})
                return None, self.used
            body = {"model": self.cfg["model"], "messages": self.messages, "tools": self._specs(),
                    "temperature": self.temperature, "seed": self.seed, **self.cfg.get("sampling", {})}
            if self._no_think:   # the previous reply was truncated mid-reasoning: this turn must act, not re-reason
                body["chat_template_kwargs"] = {"enable_thinking": False}
                self._no_think = False
            try:
                resp = self._post(body)
            except RuntimeError as ex:      # provider rejected a malformed tool call: keep the text, stop the loop
                self.used["calls"] += 1
                self.used["rejected"] += 1
                text = str(ex)
                self._log("provider_rejected", {"error": text[:2000]})
                if "tool_use_failed" not in text:
                    raise
                try:
                    gen = json.loads(text.split(": ", 1)[1])["error"].get("failed_generation") or ""
                except (ValueError, KeyError, IndexError):
                    gen = ""
                try:
                    called = json.loads(gen).get("name")
                except (ValueError, AttributeError):
                    called = None
                if called is not None and called not in self.tools:   # a final answer sent as a fake tool call
                    return gen, self.used
                self.messages.append({"role": "user", "content": "Your last tool call was rejected by the API: "
                                      + text[:1500] + " Fix the arguments (omit optional ones) and continue."})
                continue
            self.used["calls"] += 1
            u = resp.get("usage", {})
            self.used["prompt_tokens"] += u.get("prompt_tokens", 0)
            self.used["completion_tokens"] += u.get("completion_tokens", 0)
            msg = resp["choices"][0]["message"]
            self._log("assistant", {"message": msg, "usage": u})
            calls = msg.get("tool_calls") or []
            if resp["choices"][0].get("finish_reason") == "length" and not calls:   # truncated: not a final answer
                self.used["truncated"] = self.used.get("truncated", 0) + 1
                tail = (msg.get("reasoning_content") or msg.get("content") or "")[-3000:]
                self._no_think = bool(self.cfg.get("no_think_retry"))
                self.messages.append({"role": "user", "content": "Your previous reply hit the output limit and was "
                                      "discarded. The end of your reasoning was:\n" + tail + "\nDo not re-derive it: "
                                      "call one tool now or return the final JSON."})
                continue
            self.messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
            if not calls:
                return msg.get("content"), self.used
            for c in calls:
                name, out = c["function"]["name"], None
                try:
                    if self.used["tool_calls"] >= self.budget["tool_calls"]:
                        raise RuntimeError("tool-call budget exhausted")
                    if name not in self.tools:
                        raise ValueError(f"unknown tool {name}")
                    args = json.loads(c["function"]["arguments"] or "{}")
                    _validate(args, self.tools[name]["schema"])
                    self.used["tool_calls"] += 1
                    out = self.tools[name]["fn"](**args)
                except Exception as ex:      # rejected proposals are logged and returned to the model, not executed
                    self.used["rejected"] += 1
                    out = {"error": str(ex)[:500]}
                text = json.dumps(out, default=str)[:6000]
                self._log("tool", {"name": name, "arguments": c["function"].get("arguments"), "result": text})
                self.messages.append({"role": "tool", "tool_call_id": c["id"], "content": text})
