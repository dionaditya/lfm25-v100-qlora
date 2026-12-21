#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prepare_v100_data.py
====================
Build a chat-format supervised fine-tuning dataset for QLoRA on
``LiquidAI/LFM2.5-8B-A1B`` targeted at an NVIDIA V100 SXM2 16GB (SM 7.0,
6 vCPU / 52 GB RAM / 410 GB disk).

It loads 18 public Hugging Face datasets (plus any local JSONL you pass with
``--extra-jsonl``), normalises every row into the conversational schema

    {"messages": [{"role": "system"|"user"|"assistant"|"tool", "content": "..."}]}

and then, using the LFM2.5 tokenizer:

  * caps every ``<think>...</think>`` / ``<thinking>...</thinking>`` /
    ``<reasoning>...</reasoning>`` block to ``--max-think-tokens`` tokens,
  * bounds the fully rendered chat sequence to ``--max-seq-len`` tokens
    (system + user are preserved, assistant text is trimmed first),
  * drops degenerate samples (no assistant turn, assistant shorter than
    ``--min-assistant-tokens``, or a prompt that cannot fit),
  * de-duplicates on the SHA-256 of the canonicalised message list,
  * shuffles deterministically and writes a 95/5 ``train.jsonl`` /
    ``valid.jsonl`` split plus a ``manifest.json``.

No synthetic data, no distillation, no API generation: every sample is a row
of a real public dataset (or of a local JSONL you provide).

Usage
-----
    python prepare_v100_data.py \
        --data-dir ./data \
        --model-id LiquidAI/LFM2.5-8B-A1B \
        --max-seq-len 4096 \
        --max-think-tokens 384

    # smoke test: 5% of every dataset, 1024-token sequences
    python prepare_v100_data.py --data-dir ./data_smoke --limit-scale 0.05 \
        --max-seq-len 1024

    # add local files (same schema, or {"instruction","input","output"} rows)
    python prepare_v100_data.py --data-dir ./data \
        --extra-jsonl ./my_data/a.jsonl ./my_data/b.jsonl

Notes
-----
* ``angrygiraffe/`` is a private/gated repo. Export ``HF_TOKEN`` (or pass
  ``--hf-token``) or the two files are skipped with a warning instead of
  aborting the run.
* ``bigcode/commitpackft`` is a script-based dataset; it is read directly from
  its ``data/<lang>/data.jsonl`` files so no remote code execution is needed.
* Large datasets (``3dcodeverse-2m``, ``commitpackft``, ``hermes-agent-NoCOT``)
  are streamed and sampled with a shuffle buffer instead of materialised.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import traceback
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

THINK_RE = re.compile(
    r"<(think|thinking|reasoning|thought)>(.*?)</\1>", re.DOTALL | re.IGNORECASE
)

# Roles that the LFM2.5 chat template renders verbatim as "<|im_start|>ROLE".
VALID_ROLES = {"system", "user", "assistant", "tool"}

ROLE_ALIASES = {
    "human": "user",
    "prompter": "user",
    "gpt": "assistant",
    "bot": "assistant",
    "model": "assistant",
    "ai": "assistant",
    "assistant_message": "assistant",
    "system_message": "system",
    "function": "tool",
    "observation": "tool",
    "tool_result": "tool",
}

# commitpackft languages requested for the file-modification samples.
COMMITPACK_LANGS = ["typescript", "jsx", "javascript", "html"]


def log(msg: str) -> None:
    print(f"[prepare] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Row -> messages normalisation
# --------------------------------------------------------------------------- #

def _clean_role(role: Any) -> str:
    r = str(role or "user").strip().lower()
    r = ROLE_ALIASES.get(r, r)
    return r if r in VALID_ROLES else "user"


def _as_text(value: Any) -> str:
    """Coerce a cell value (str / list-of-parts / dict) into plain text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, list):
        parts: List[str] = []
        for item in value:
            if isinstance(item, dict):
                if "text" in item and isinstance(item["text"], str):
                    parts.append(item["text"])
                elif "content" in item:
                    parts.append(_as_text(item["content"]))
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            else:
                parts.append(_as_text(item))
        return "".join(parts)
    if isinstance(value, dict):
        for key in ("content", "text", "value", "output", "response"):
            if key in value:
                return _as_text(value[key])
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def normalise_messages(raw: Any) -> Optional[List[Dict[str, str]]]:
    """Turn a heterogeneous message list into [{role, content}, ...]."""
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return None
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, list):
        return None

    out: List[Dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        role = _clean_role(item.get("role") or item.get("from") or item.get("speaker"))
        content = _as_text(
            item.get("content")
            if item.get("content") is not None
            else item.get("text")
            if item.get("text") is not None
            else item.get("value")
        )
        # Render tool calls inline so no information is lost by dropping them.
        tool_calls = item.get("tool_calls") or item.get("tool_calls_json")
        if tool_calls:
            try:
                if isinstance(tool_calls, str):
                    tool_calls = json.loads(tool_calls)
                rendered = json.dumps(tool_calls, ensure_ascii=False)
                content = f"{content}\n<|tool_call_start|>{rendered}<|tool_call_end|>".strip()
            except (json.JSONDecodeError, TypeError):
                pass
        content = content.strip()
        if not content:
            continue
        if out and out[-1]["role"] == role:
            out[-1]["content"] = out[-1]["content"] + "\n\n" + content
        else:
            out.append({"role": role, "content": content})

    if not out:
        return None
    # The sequence must end on an assistant turn to contribute any loss.
    if out[-1]["role"] != "assistant":
        return None
    if not any(m["role"] == "assistant" for m in out):
        return None
    return out


def qa_messages(instruction: Any, output: Any, extra_input: Any = None,
                system: Optional[str] = None) -> Optional[List[Dict[str, str]]]:
    """instruction / input / output triple -> messages."""
    instr = _as_text(instruction).strip()
    user_extra = _as_text(extra_input).strip()
    answer = _as_text(output).strip()
    if not instr or not answer:
        return None
    user = instr if not user_extra else f"{instr}\n\n{user_extra}"
    msgs: List[Dict[str, str]] = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    msgs.append({"role": "assistant", "content": answer})
    return msgs


# --------------------------------------------------------------------------- #
# Per-dataset converters: row -> messages
# --------------------------------------------------------------------------- #

def cv_messages(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """Rows that already carry a messages column (role/content or role/text)."""
    return normalise_messages(row.get("messages"))


def cv_html_css_js_cot(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """AdhyanshVerma/html-css-js-cot: question + solution, both with traces."""
    system = (
        "You are an expert front-end engineer. You build self-contained, "
        "interactive components with semantic HTML5, modern CSS and vanilla "
        "JavaScript. Think the problem through, then return complete runnable code."
    )
    q = _as_text(row.get("question_text")).strip()
    sol = _as_text(row.get("solution_full_response")).strip()
    if not q or not sol:
        return None
    # The dataset ships separate thinking traces; prepend them as a <think> block.
    q_think = _as_text(row.get("question_thinking_trace")).strip()
    s_think = _as_text(row.get("solution_thinking_trace")).strip()
    if q_think:
        q = f"{q}\n\n<think>\n{q_think}\n</think>"
    if s_think and "<think>" not in sol.lower():
        sol = f"<think>\n{s_think}\n</think>\n{sol}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": q},
        {"role": "assistant", "content": sol},
    ]


def cv_instruction(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """DONG19 / Open-COT-Data / ameeq-ul-haq / angrygiraffe instruct style."""
    return qa_messages(row.get("instruction"), row.get("output"), row.get("input"))


def cv_physics(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """0xZee/dataset-CoT-Physics-2254: question / CoT / response."""
    q = _as_text(row.get("question")).strip()
    cot = _as_text(row.get("CoT")).strip()
    resp = _as_text(row.get("response")).strip()
    if not q or not (cot or resp):
        return None
    answer = f"<think>\n{cot}\n</think>\n{resp}" if cot else resp
    return [
        {"role": "system", "content": "You are a physics tutor. Reason carefully, then answer."},
        {"role": "user", "content": q},
        {"role": "assistant", "content": answer},
    ]


def cv_supra(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """SupraLabs: user / CoT / assistant."""
    u = _as_text(row.get("user")).strip()
    cot = _as_text(row.get("CoT")).strip()
    a = _as_text(row.get("assistant")).strip()
    if not u or not (cot or a):
        return None
    answer = f"<think>\n{cot}\n</think>\n{a}" if cot else a
    return [
        {"role": "user", "content": u},
        {"role": "assistant", "content": answer},
    ]


def cv_nextjs(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """Tesslate/Next.js-Dataset: question / reasoning / response."""
    q = _as_text(row.get("question")).strip()
    reason = _as_text(row.get("reasoning")).strip()
    resp = _as_text(row.get("response")).strip()
    if not q or not resp:
        return None
    answer = f"<think>\n{reason}\n</think>\n{resp}" if reason else resp
    return [
        {"role": "system", "content": "You are an expert Next.js engineer. Think first, then give the implementation."},
        {"role": "user", "content": q},
        {"role": "assistant", "content": answer},
    ]


def cv_maple(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """tudor-iustin22/maple: input / output (output already carries <think>)."""
    return qa_messages(row.get("input"), row.get("output"))


def cv_messages_json(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """thoughtworks/agentic-coding-trajectories: JSON-encoded messages."""
    return normalise_messages(row.get("messages_json"))


def cv_codeforces(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """open-r1/codeforces-cots: use messages if complete, else prompt+generation."""
    msgs = normalise_messages(row.get("messages"))
    if msgs:
        return msgs
    prompt = _as_text(row.get("prompt") or row.get("description")).strip()
    gen = _as_text(row.get("generation")).strip()
    if not prompt or not gen:
        return None
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": gen},
    ]


def cv_3dcode(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """3dcodeverse-2m: {'from': 'human'|'gpt', 'value': ...} conversations."""
    if str(row.get("text_only")).lower() not in ("true", "1"):
        return None
    msgs = normalise_messages(row.get("conversations"))
    if not msgs:
        return None
    system = _as_text(row.get("system")).strip()
    if system:
        msgs = [{"role": "system", "content": system}] + [
            m for m in msgs if m["role"] != "system"
        ]
    return msgs


def cv_hermes_nocot(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """LiteMind/hermes-agent-NoCOT: role/text messages including tool traffic."""
    msgs = normalise_messages(row.get("messages"))
    if not msgs:
        return None
    # Keep tool traffic but never let the sample end on a tool/user turn.
    if msgs[-1]["role"] != "assistant":
        return None
    return msgs


def cv_beatsprom_dpo(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """beatsprom/cuda-triton-gpu-kernels-2026: prompt + chosen_response (SFT side)."""
    q = _as_text(row.get("prompt") or row.get("user_prompt")).strip()
    a = _as_text(row.get("chosen_response")).strip()
    if not q or not a:
        return None
    thought = _as_text(row.get("thought_chain")).strip()
    if thought and thought not in a:
        a = f"{thought}\n\n{a}"
    return [
        {"role": "user", "content": q},
        {"role": "assistant", "content": a},
    ]


def cv_rtl(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """beatsprom/semiconductor-rtl-verilog-chip-design-2026: prompt/thought/chosen."""
    q = _as_text(row.get("user_prompt") or row.get("prompt")).strip()
    a = _as_text(row.get("chosen_response")).strip()
    if not q or not a:
        return None
    thought = _as_text(row.get("thought_chain")).strip()
    if thought and thought not in a:
        a = f"{thought}\n\n{a}"
    return [
        {"role": "user", "content": q},
        {"role": "assistant", "content": a},
    ]


def cv_commitpack(row: Dict[str, Any], lang: str) -> Optional[List[Dict[str, str]]]:
    """bigcode/commitpackft row -> a file-modification user/assistant turn."""
    old_file = _as_text(row.get("old_file")).strip()
    new_file = _as_text(row.get("new_file")).strip() or old_file
    old_contents = _as_text(row.get("old_contents"))
    new_contents = _as_text(row.get("new_contents"))
    if not old_file or not new_contents or old_contents == new_contents:
        return None
    subject = _as_text(row.get("subject")).strip()
    message = _as_text(row.get("message")).strip()
    if not (subject or message):
        return None
    intent = subject or message.splitlines()[0]
    user = (
        f"Apply the following change to `{old_file}`"
        + (f" (renamed to `{new_file}`)" if new_file != old_file else "")
        + f" in this {lang} codebase.\n\n"
        f"Intent: {intent}\n\n"
        + (f"Additional context:\n{message}\n\n" if message and message != intent else "")
        + f"Current contents of `{old_file}`:\n```\n{old_contents}\n```\n\n"
        f"Return the complete new contents of the file."
    )
    assistant = f"```{lang}\n{new_contents}\n```"
    return [
        {"role": "system", "content": "You are a senior software engineer applying minimal, correct code changes."},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]


# --------------------------------------------------------------------------- #
# Dataset registry
# --------------------------------------------------------------------------- #

DATASETS: List[Dict[str, Any]] = [
    dict(key="smartcode_fable", repo="mfielding92/SmartCode-Fable-5-Distill-CoT-Reasoning-1000x",
         limit=800, converter=cv_messages),
    dict(key="react_code", repo="cfahlgren1/react-code-instructions",
         limit=800, converter=cv_messages),
    dict(key="html_css_js_cot", repo="AdhyanshVerma/html-css-js-cot",
         limit=800, converter=cv_html_css_js_cot),
    dict(key="cot_code_instruction", repo="DONG19/CoT_code_instruction_dataset",
         limit=600, converter=cv_instruction),
    dict(key="cot_math", repo="Open-COT-Data/COT-Dataset-Math",
         limit=400, converter=cv_instruction),
    dict(key="cot_physics", repo="0xZee/dataset-CoT-Physics-2254",
         limit=300, converter=cv_physics),
    dict(key="agentic_trajectories", repo="thoughtworks/agentic-coding-trajectories",
         limit=1200, converter=cv_messages_json),
    dict(key="codeforces_cots", repo="open-r1/codeforces-cots",
         config="solutions_py_decontaminated", limit=500, converter=cv_codeforces),
    dict(key="qwen35_toolcalling", repo="Mustafaege/qwen3.5-toolcalling-v1",
         limit=800, converter=cv_messages),
    dict(key="vulcan", repo="xlelords/vulcan", limit=400, converter=cv_messages),
    dict(key="supra_cot", repo="SupraLabs/Supra-Reasoning-CoT-Dataset-v2",
         limit=400, converter=cv_supra),
    dict(key="3dcodeverse", repo="3dcodeverse/3dcodeverse-2m",
         config="default", split="text", limit=800, converter=cv_3dcode,
         reservoir=True),
    dict(key="angrygiraffe_roleplay", repo="angrygiraffe/",
         data_files="roleplay_train.jsonl", limit=600, converter=cv_messages),
    dict(key="angrygiraffe_instruct", repo="angrygiraffe/",
         data_files="instruct_train.jsonl", limit=600, converter=cv_instruction),
    dict(key="maple", repo="tudor-iustin22/maple", limit=1000, converter=cv_maple),
    dict(key="webdev", repo="ameeq-ul-haq/WebDev-Dataset",
         limit=800, converter=cv_instruction),
    dict(key="nextjs", repo="Tesslate/Next.js-Dataset", limit=600, converter=cv_nextjs),
    dict(key="commitpackft", repo="bigcode/commitpackft", limit=300,
         converter=cv_commitpack, reservoir=True, per_language=True,
         languages=COMMITPACK_LANGS),
    dict(key="hermes_nocot", repo="LiteMind/hermes-agent-NoCOT",
         limit=800, converter=cv_hermes_nocot, reservoir=True),
    # beatsprom autonomous systems suites (code / kernel / RTL)
    dict(key="beatsprom_gpu_kernel", repo="beatsprom/autonomous-gpu-kernel-triton-cuda-suite-2026",
         limit=2000, converter=cv_messages),
    dict(key="beatsprom_ebpf_xdp", repo="beatsprom/autonomous-linux-kernel-ebpf-xdp-suite",
         limit=1500, converter=cv_messages),
    dict(key="beatsprom_llvm_mlir", repo="beatsprom/autonomous-llvm-mlir-compiler-suite",
         limit=1500, converter=cv_messages),
    dict(key="beatsprom_cuda_triton", repo="beatsprom/cuda-triton-gpu-kernels-2026",
         limit=800, converter=cv_beatsprom_dpo),
    dict(key="beatsprom_rtl_verilog", repo="beatsprom/semiconductor-rtl-verilog-chip-design-2026",
         limit=800, converter=cv_rtl),
    dict(key="beatsprom_swe_refactor", repo="beatsprom/swe-bench-multi-file-refactoring-sft-dpo-2026",
         limit=100, converter=cv_rtl),
]


# --------------------------------------------------------------------------- #
# Think-block capping and length bounding
# --------------------------------------------------------------------------- #

def cap_think_blocks(text: str, tokenizer, max_think_tokens: int) -> str:
    """Truncate the inside of every <think>/<thinking>/<reasoning> block."""
    if max_think_tokens <= 0 or not text:
        return text

    def _repl(match: re.Match) -> str:
        tag, inner = match.group(1), match.group(2)
        ids = tokenizer(inner, add_special_tokens=False)["input_ids"]
        if len(ids) <= max_think_tokens:
            return match.group(0)
        clipped = tokenizer.decode(ids[:max_think_tokens], skip_special_tokens=False)
        return f"<{tag}>{clipped}</{tag}>"

    return THINK_RE.sub(_repl, text)


def _n_tokens(text: str, tokenizer) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _truncate(text: str, tokenizer, keep_tokens: int) -> str:
    if keep_tokens <= 0:
        return ""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= keep_tokens:
        return text
    return tokenizer.decode(ids[:keep_tokens], skip_special_tokens=False)


def bound_length(msgs: List[Dict[str, str]], tokenizer, max_seq_len: int,
                 min_assistant_tokens: int = 32) -> Optional[List[Dict[str, str]]]:
    """Trim the sample so the rendered chat sequence fits ``max_seq_len``."""
    msgs = [dict(m) for m in msgs]
    counts = [_n_tokens(m["content"], tokenizer) for m in msgs]
    # ~6 tokens of template scaffolding per turn (<|im_start|>role\n ... <|im_end|>\n)
    overhead = 6 * len(msgs) + 4
    total = sum(counts) + overhead
    if total <= max_seq_len:
        return msgs

    excess = total - max_seq_len

    # 1) trim assistant turns, newest first, but never below min_assistant_tokens
    for i in range(len(msgs) - 1, -1, -1):
        if excess <= 0:
            break
        if msgs[i]["role"] != "assistant":
            continue
        keep = max(min_assistant_tokens, counts[i] - excess)
        if keep < counts[i]:
            msgs[i]["content"] = _truncate(msgs[i]["content"], tokenizer, keep)
            excess -= counts[i] - keep
            counts[i] = keep

    # 2) trim non-assistant turns (keep the head: instructions live there)
    for i in range(len(msgs)):
        if excess <= 0:
            break
        if msgs[i]["role"] == "assistant":
            continue
        keep = max(64, counts[i] - excess)
        if keep < counts[i]:
            msgs[i]["content"] = _truncate(msgs[i]["content"], tokenizer, keep)
            excess -= counts[i] - keep
            counts[i] = keep

    if excess > 0:
        return None

    # 3) final authoritative check against the real chat template
    #    transformers >= 5 returns a BatchEncoding here unless return_dict=False,
    #    and len(BatchEncoding) is 2 (input_ids + attention_mask), not the token
    #    count — that silently disabled this check.
    try:
        ids = tokenizer.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=False, return_dict=False
        )
        if len(ids) > max_seq_len:
            over = len(ids) - max_seq_len
            for i in range(len(msgs) - 1, -1, -1):
                if msgs[i]["role"] != "assistant":
                    continue
                keep = max(min_assistant_tokens, counts[i] - over)
                if keep < counts[i]:
                    msgs[i]["content"] = _truncate(msgs[i]["content"], tokenizer, keep)
                break
            ids = tokenizer.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=False, return_dict=False
            )
            if len(ids) > max_seq_len:
                return None
    except Exception:  # pragma: no cover - template hiccups must not kill the run
        pass

    if counts and counts[-1] < min_assistant_tokens:
        return None
    return msgs


# --------------------------------------------------------------------------- #
# Streaming helpers
# --------------------------------------------------------------------------- #

def _load_jsonl_files(repo: str, filename: str, hf_token: Optional[str]):
    """Stream a JSONL file straight out of a dataset repo, bypassing scripts.

    ``datasets`` 5.x refuses script-based datasets ("Dataset scripts are no
    longer supported"), and some repos are private, so read the raw file over
    HTTPS (or the local HF cache) and feed it to the json loader instead.
    """
    from datasets import load_dataset

    repo_id = repo.rstrip("/")
    url = f"hf://datasets/{repo_id}/{filename}"
    kwargs: Dict[str, Any] = {"data_files": url, "split": "train", "streaming": True}
    if hf_token:
        kwargs["token"] = hf_token
    return load_dataset("json", **kwargs)


def iter_rows(spec: Dict[str, Any], hf_token: Optional[str],
              streaming: bool = True) -> Iterable[Dict[str, Any]]:
    """Yield raw rows for one dataset spec (streaming by default)."""
    from datasets import load_dataset

    def _load(split: str, stream: bool):
        kwargs: Dict[str, Any] = {"split": split, "streaming": stream}
        if spec.get("config"):
            kwargs["name"] = spec["config"]
        if hf_token:
            kwargs["token"] = hf_token
        if spec.get("data_files"):
            # Raw-file path (private repos / script-free loading).
            return _load_jsonl_files(spec["repo"], spec["data_files"], hf_token)
        ds = load_dataset(spec["repo"], **kwargs)
        if spec.get("reservoir") and hasattr(ds, "shuffle"):
            ds = ds.shuffle(seed=spec.get("seed", 1234), buffer_size=10000)
        return ds

    try:
        return _load(spec.get("split", "train"), streaming)
    except Exception as exc:
        # Split names occasionally drift; retry the conventional ones before
        # letting the caller record the dataset as failed.
        for fallback in ("train", "text", "default"):
            if fallback == spec.get("split", "train"):
                continue
            try:
                log(f"    retrying {spec['repo']} with split='{fallback}' "
                    f"(first attempt: {type(exc).__name__})")
                return _load(fallback, streaming)
            except Exception:
                continue
        raise


def collect(spec: Dict[str, Any], tokenizer, args,
            hf_token: Optional[str]) -> Tuple[List[List[Dict[str, str]]], int, str]:
    """Collect up to ``limit`` accepted samples for one dataset spec."""
    limit = max(1, int(round(spec["limit"] * args.limit_scale)))
    scan_cap = max(limit * args.scan_factor, 2000)
    out: List[List[Dict[str, str]]] = []
    seen = 0
    dropped_len = 0

    for row in iter_rows(spec, hf_token, streaming=args.streaming):
        seen += 1
        if seen > scan_cap:
            break
        try:
            msgs = spec["converter"](row)
        except Exception:
            continue
        if not msgs:
            continue
        msgs = apply_preprocessing(msgs, tokenizer, args)
        if msgs is None:
            dropped_len += 1
            continue
        out.append(msgs)
        if len(out) >= limit:
            break

    note = f"scanned={seen} kept={len(out)} too_long={dropped_len}"
    return out, seen, note


def apply_preprocessing(msgs: List[Dict[str, str]], tokenizer,
                        args) -> Optional[List[Dict[str, str]]]:
    """Cap think blocks, strip empties, bound to max_seq_len."""
    cleaned: List[Dict[str, str]] = []
    for m in msgs:
        content = m["content"]
        if m["role"] == "assistant":
            content = cap_think_blocks(content, tokenizer, args.max_think_tokens)
        content = content.strip()
        if not content:
            continue
        cleaned.append({"role": m["role"], "content": content})
    if not cleaned or cleaned[-1]["role"] != "assistant":
        return None
    if _n_tokens(cleaned[-1]["content"], tokenizer) < args.min_assistant_tokens:
        return None
    return bound_length(cleaned, tokenizer, args.max_seq_len, args.min_assistant_tokens)


def collect_commitpack(spec: Dict[str, Any], tokenizer, args,
                       hf_token: Optional[str]) -> Tuple[List[List[Dict[str, str]]], int, str]:
    """Per-language streaming sample of commitpackft from its raw JSONL files.

    commitpackft is a script-based dataset, which ``datasets`` 5.x refuses to
    run. Its per-language files are plain JSONL in the repo, so read those
    directly: ``data/<lang>/data.jsonl``.
    """
    per_lang = max(1, int(round(spec["limit"] * args.limit_scale)))
    out: List[List[Dict[str, str]]] = []
    seen = 0
    detail: List[str] = []

    for lang in spec["languages"]:
        try:
            ds = _load_jsonl_files(spec["repo"], f"data/{lang}/data.jsonl", hf_token)
            ds = ds.shuffle(seed=spec.get("seed", 1234) + len(lang), buffer_size=5000)
        except Exception as exc:  # pragma: no cover
            detail.append(f"{lang}:ERR({type(exc).__name__}: {str(exc)[:60]})")
            continue

        got = 0
        for row in ds:
            seen += 1
            if seen > per_lang * len(spec["languages"]) * args.scan_factor + 5000:
                break
            try:
                msgs = spec["converter"](row, lang)
            except Exception:
                continue
            if not msgs:
                continue
            msgs = apply_preprocessing(msgs, tokenizer, args)
            if msgs is None:
                continue
            out.append(msgs)
            got += 1
            if got >= per_lang:
                break
        detail.append(f"{lang}={got}")

    return out, seen, " ".join(detail)


def load_extra_jsonl(paths: List[str], tokenizer, args) -> List[List[Dict[str, str]]]:
    """Load local JSONL files: messages rows, or instruction/input/output rows."""
    out: List[List[Dict[str, str]]] = []
    for path in paths:
        kept = 0
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict) and "messages" in row:
                    msgs = normalise_messages(row["messages"])
                elif isinstance(row, dict) and "conversations" in row:
                    msgs = normalise_messages(row["conversations"])
                elif isinstance(row, dict) and ("instruction" in row or "prompt" in row):
                    msgs = qa_messages(row.get("instruction") or row.get("prompt"),
                                       row.get("output") or row.get("response"),
                                       row.get("input"))
                else:
                    continue
                if not msgs:
                    continue
                msgs = apply_preprocessing(msgs, tokenizer, args)
                if msgs is None:
                    continue
                out.append(msgs)
                kept += 1
        log(f"extra jsonl {path}: kept={kept}")
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build train.jsonl / valid.jsonl for LFM2.5-8B-A1B QLoRA on a V100.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir", default="./data", help="output directory")
    p.add_argument("--model-id", default="LiquidAI/LFM2.5-8B-A1B",
                   help="tokenizer source (same model you will fine-tune)")
    p.add_argument("--max-seq-len", type=int, default=4096,
                   help="hard cap on rendered chat sequence length (tokens)")
    p.add_argument("--max-think-tokens", type=int, default=384,
                   help="cap for the inside of <think> blocks (0 disables)")
    p.add_argument("--min-assistant-tokens", type=int, default=32,
                   help="drop samples whose assistant turn is shorter than this")
    p.add_argument("--valid-frac", type=float, default=0.05, help="validation split fraction")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--limit-scale", type=float, default=1.0,
                   help="multiply every per-dataset limit (use <1 for smoke tests)")
    p.add_argument("--scan-factor", type=int, default=40,
                   help="scan at most limit*scan_factor rows while filtering")
    p.add_argument("--streaming", action="store_true", default=True,
                   help="stream datasets instead of downloading them")
    p.add_argument("--no-streaming", dest="streaming", action="store_false")
    p.add_argument("--extra-jsonl", nargs="*", default=[],
                   help="additional local JSONL files to include")
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"),
                   help="Hugging Face token (default: $HF_TOKEN)")
    p.add_argument("--only", nargs="*", default=None,
                   help="restrict to these dataset keys (see --list-datasets)")
    p.add_argument("--skip", nargs="*", default=[],
                   help="dataset keys to skip")
    p.add_argument("--list-datasets", action="store_true",
                   help="print the dataset registry and exit")
    p.add_argument("--workers", type=int, default=1,
                   help="reserved for future parallel loading (kept for CLI stability)")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    if args.list_datasets:
        for spec in DATASETS:
            cfg = f" [{spec['config']}]" if spec.get("config") else ""
            print(f"{spec['key']:26} {spec['repo']}{cfg}  limit={spec['limit']}")
        return 0

    if not (0.0 < args.valid_frac < 1.0):
        log("--valid-frac must be between 0 and 1")
        return 2

    os.makedirs(args.data_dir, exist_ok=True)

    log(f"loading tokenizer {args.model_id}")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id, token=args.hf_token, trust_remote_code=False
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    selected = [s for s in DATASETS
                if (args.only is None or s["key"] in args.only)
                and s["key"] not in args.skip]

    pools: List[List[Dict[str, str]]] = []
    per_dataset: Dict[str, Dict[str, Any]] = {}
    t_start = time.time()

    for spec in selected:
        t0 = time.time()
        log(f"--- {spec['key']}: {spec['repo']}"
            + (f" [{spec['config']}]" if spec.get("config") else ""))
        try:
            if spec.get("per_language"):
                samples, scanned, note = collect_commitpack(spec, tokenizer, args, args.hf_token)
            else:
                samples, scanned, note = collect(spec, tokenizer, args, args.hf_token)
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            log(f"    FAILED: {msg}")
            if any(k in msg.lower() for k in ("401", "unauthorized", "private", "gated")):
                log("    HINT: this repo is private/gated — export HF_TOKEN "
                    "(or pass --hf-token) and re-run to include it.")
            log("    " + traceback.format_exc(limit=3).replace("\n", "\n    "))
            per_dataset[spec["key"]] = {"status": "failed", "error": msg[:300]}
            continue
        pools.extend(samples)
        per_dataset[spec["key"]] = {
            "status": "ok",
            "kept": len(samples),
            "scanned": scanned,
            "detail": note,
            "seconds": round(time.time() - t0, 1),
        }
        log(f"    kept={len(samples)} ({note}) in {time.time() - t0:.1f}s")

    if args.extra_jsonl:
        extra = load_extra_jsonl(args.extra_jsonl, tokenizer, args)
        pools.extend(extra)
        per_dataset["extra_jsonl"] = {"status": "ok", "kept": len(extra),
                                      "files": args.extra_jsonl}

    # ---- de-duplicate on SHA-256 of the canonical message list ----
    seen_hashes: Dict[str, str] = {}
    deduped: List[List[Dict[str, str]]] = []
    duplicates = 0
    for msgs in pools:
        canon = json.dumps(msgs, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canon.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            duplicates += 1
            continue
        seen_hashes[digest] = canon
        deduped.append(msgs)

    log(f"total kept={len(pools)} duplicates_removed={duplicates} unique={len(deduped)}")
    if len(deduped) < 20:
        log("ERROR: fewer than 20 unique samples — refusing to write a dataset.")
        log("       Check network access to huggingface.co / HF_TOKEN for gated repos.")
        return 1

    # ---- final hard filter on the rendered chat length ----
    # bound_length() estimates, then verifies; this pass is the last word, so a
    # template quirk can never let an over-long sequence reach the trainer.
    over_limit = 0
    final: List[List[Dict[str, str]]] = []
    for msgs in deduped:
        try:
            n = len(tokenizer.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=False, return_dict=False))
        except Exception:
            n = sum(_n_tokens(m["content"], tokenizer) for m in msgs)
        if n > args.max_seq_len:
            over_limit += 1
            continue
        final.append(msgs)
    if over_limit:
        log(f"dropped {over_limit} samples still over {args.max_seq_len} tokens "
            f"after truncation")
    deduped = final
    if len(deduped) < 20:
        log("ERROR: too few samples survived the length filter.")
        return 1

    # ---- deterministic split ----
    rng = random.Random(args.seed)
    rng.shuffle(deduped)
    n_valid = max(1, int(round(len(deduped) * args.valid_frac)))
    valid, train = deduped[:n_valid], deduped[n_valid:]

    train_path = os.path.join(args.data_dir, "train.jsonl")
    valid_path = os.path.join(args.data_dir, "valid.jsonl")

    # Last line of defence: measure every row that will be written and refuse to
    # emit anything over the cap. Cheaper than a mid-run OOM at 4 a.m.
    def _render_len(msgs: List[Dict[str, str]]) -> int:
        try:
            return len(tokenizer.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=False, return_dict=False))
        except Exception:
            return sum(_n_tokens(m["content"], tokenizer) for m in msgs)

    before = len(train) + len(valid)
    train = [m for m in train if _render_len(m) <= args.max_seq_len]
    valid = [m for m in valid if _render_len(m) <= args.max_seq_len]
    dropped = before - (len(train) + len(valid))
    if dropped:
        log(f"final check: dropped {dropped} rows rendering over "
            f"{args.max_seq_len} tokens")

    for path, rows in ((train_path, train), (valid_path, valid)):
        with open(path, "w", encoding="utf-8") as fh:
            for msgs in rows:
                fh.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")

    # ---- stats ----
    lens: List[int] = []
    for msgs in train[: min(len(train), 2000)]:
        try:
            lens.append(len(tokenizer.apply_chat_template(
                msgs, tokenize=True, return_dict=False)))
        except Exception:
            lens.append(sum(_n_tokens(m["content"], tokenizer) for m in msgs))
    lens.sort()
    p = lambda q: lens[min(len(lens) - 1, int(len(lens) * q))] if lens else 0

    manifest = {
        "model_id": args.model_id,
        "max_seq_len": args.max_seq_len,
        "max_think_tokens": args.max_think_tokens,
        "valid_frac": args.valid_frac,
        "seed": args.seed,
        "limit_scale": args.limit_scale,
        "train_samples": len(train),
        "valid_samples": len(valid),
        "duplicates_removed": duplicates,
        "token_length_stats": {"p50": p(0.50), "p90": p(0.90), "p99": p(0.99),
                               "max": lens[-1] if lens else 0,
                               "sampled": len(lens)},
        "datasets": per_dataset,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t_start, 1),
    }
    with open(os.path.join(args.data_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    log("")
    log("=" * 78)
    for key, info in per_dataset.items():
        if info.get("status") == "ok":
            log(f"  {key:26} kept={info['kept']:<6} {info.get('detail', '')}")
        else:
            log(f"  {key:26} FAILED: {info.get('error', '')[:80]}")
    log("=" * 78)
    log(f"train={len(train)}  valid={len(valid)}  duplicates={duplicates}")
    log(f"tokens p50={p(0.5)} p90={p(0.9)} p99={p(0.99)} max={lens[-1] if lens else 0}")
    log(f"wrote {train_path}")
    log(f"wrote {valid_path}")
    log(f"wrote {os.path.join(args.data_dir, 'manifest.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
