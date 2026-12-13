"""Score a critic on test items: AUROC, Brier, ECE, bootstrap 95% CI, and calibrated false-alarm operating point,
pooled and within each set, for the base model, for the base model with our LoRA adapter, and for three critics that
read nothing a model reads.

    python scripts/critic/eval.py --items fresh.jsonl --model google/gemma-4-E4B-it --adapter <adapter> --seed 1,2,3

An item is one JSON line (plain or .gz): {"id", "set", "repo", "messages": [system, user], "outcome": "HOLD" | "FAIL"}
(fresh.py writes them; a chat whose last turn is the assistant's is read with that turn dropped, and its first word is
the outcome when "outcome" is missing; "held": true/false is read as HOLD/FAIL; optional "rules" carries rule label ids
for compact header prompts).

How a model is asked. The chat is put through the model's own chat template with the generation prompt (thinking off),
and the model's next-token logits are read once (logits_to_keep=1, use_cache=False). Its chance that the work holds is
the softmax of the two logits of the first token of "HOLD" and of "FAIL": p = sigmoid(l_HOLD - l_FAIL). The stage-one
critic is trained to answer with that word first, so this is its forecast, not a number it writes. A prompt longer than
--max-tokens keeps its first quarter and its last three quarters of tokens (the end of a run and the question are at
the end). The model runs with transformers and peft, which Halo's image holds, in bfloat16 on a CUDA card and in
float32 on a CPU; when both base and adapter are scored, the base weights are loaded once and the adapter attached in
place.

The three critics that read nothing a model reads (fitted out of fold, the folds by repository, so no repository is
scored by a fit that saw it; or fitted on --fit, a training file of the same form):

    bag of words    hashed words and word pairs of the prompt's first 2,000 and last 12,000 characters, tf-idf,
                    logistic regression
    rule labels     the ids of the labels the rules put under the steps (the lines that start with a key in brackets,
                    or the item's "rules" list), logistic regression
    set name        the share of the set's items that held

Calibrated alarm (--far, default 0.10): an alarm flags a run as likely FAIL when p < tau, with tau chosen out of fold
by repository via the split-conformal quantile of held runs so the expected false-alarm rate is at most --far. Both the
realized false-alarm rate (FAR on held runs) and failure catch rate (recall on failed runs) are reported.

What a seed does: it draws the folds of the cheap critics and alarm calibration, the bootstrap resamples and, with
--take, the items scored. A model's answer does not depend on it (one forward pass, no sampling), so each item needed
across the seeds is asked once and its answer reused under every seed.

Out: the tables on stdout, and with --out a JSON of the summary, every row and every scored item's p.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

WORDS = ("HOLD", "FAIL")
HEAD, TAIL = 2000, 12000
DIM = 1 << 18
FOLDS = 5
LABEL_LINE = re.compile(r"^\s*⟦[^⟧]*⟧\s*(\S+)", re.M)
TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*|\d+")


# ---------------------------------------------------------------------------------------------------- the items


def read_lines(path: Path) -> list[str]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", newline="\n") as f:
            return [ln.rstrip("\r\n") for ln in f]
    with path.open("r", encoding="utf-8", newline="\n") as f:
        return [ln.rstrip("\r\n") for ln in f]


def load(path: Path) -> list[dict[str, Any]]:
    out = []
    for n, line in enumerate(read_lines(path), 1):
        if not line.strip():
            continue
        x = json.loads(line)
        msgs = list(x["messages"])
        raw_outcome = x.get("outcome")
        word = raw_outcome if isinstance(raw_outcome, str) else None
        if msgs and msgs[-1]["role"] == "assistant":
            last = msgs.pop()
            word = word or (str(last["content"]).split() or [""])[0].strip('"{:,')
        if word is None and isinstance(x.get("held"), bool):
            word = "HOLD" if x["held"] else "FAIL"
        if word is None and isinstance(raw_outcome, dict) and isinstance(raw_outcome.get("held"), bool):
            word = "HOLD" if raw_outcome["held"] else "FAIL"
        if word not in WORDS:
            raise SystemExit(f"{path}:{n}: no outcome HOLD or FAIL")
        raw_rules = x.get("rules")
        out.append(
            {
                "id": str(x.get("id", n)),
                "set": str(x.get("set") or "?"),
                "repo": str(x.get("repo") or x.get("id", n)),
                "task": str(x.get("task") or x.get("task_id") or ""),
                "rules": [str(r) for r in raw_rules] if isinstance(raw_rules, list) else [],
                "messages": msgs,
                "y": 1 if word == "HOLD" else 0,
            }
        )
    if not out:
        raise SystemExit(f"{path}: no items")
    return out


def user_text(x: dict[str, Any]) -> str:
    return "\n".join(str(m["content"]) for m in x["messages"] if m["role"] == "user")


def h(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little")


# --------------------------------------------------------------------------------------------------- the scores


def auroc(p: np.ndarray, y: np.ndarray) -> float | None:
    """The chance that an item that held is scored above one that did not; a tie counts half (Mann-Whitney, by
    average ranks). None when one class is missing."""
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    sp = p[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error across equal-width probability bins on [0, 1]."""
    if len(p) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, bins - 1)
    err = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            err += float(mask.mean()) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(err)


def threshold_for_far(cal_p: np.ndarray, cal_y: np.ndarray, target_far: float) -> float:
    """Alarm threshold tau (flag likely FAIL when p < tau) via the split-conformal quantile of held runs."""
    pos = np.sort(cal_p[cal_y == 1])
    if len(pos) == 0:
        return float("-inf")
    k = math.floor(target_far * (len(pos) + 1))
    if k <= 0:
        return float("-inf")
    if k > len(pos):
        return float("inf")
    return float(pos[k - 1])


def alarm_oof(
    p: np.ndarray, y: np.ndarray, repos: list[str], seed: int, target_far: float
) -> tuple[np.ndarray, float | None]:
    """Out-of-fold repo-disjoint alarm decisions calibrated to target_far (True = alarm raised)."""
    folds = [h(f"{seed}:cal:{r}") % FOLDS for r in repos]
    flagged = np.zeros(len(p), dtype=bool)
    taus: list[float] = []
    for k in range(FOLDS):
        test_mask = np.array([f == k for f in folds], dtype=bool)
        if not test_mask.any():
            continue
        cal_mask = ~test_mask
        if not cal_mask.any():
            continue
        tau = threshold_for_far(p[cal_mask], y[cal_mask], target_far)
        flagged[test_mask] = p[test_mask] < tau
        if math.isfinite(tau):
            taus.append(tau)
    return flagged, (float(np.median(taus)) if taus else None)


def best_of_k(p: np.ndarray, y: np.ndarray, tasks: list[str]) -> dict[str, Any] | None:
    """Best-of-k task-selection accuracy on multi-attempt tasks (Pass@1 vs Critic@1 vs Oracle@k).

    Groups items by non-empty task id and keeps tasks with >= 2 attempts. Ties in max(p) receive
    their uniform-random expected resolution rate so a constant critic equals Pass@1 exactly.
    Returns None when no task has >= 2 attempts.
    """
    groups: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(tasks):
        if t:
            groups[t].append(i)
    multi = {t: idxs for t, idxs in groups.items() if len(idxs) >= 2}
    if not multi:
        return None
    pass1_vals: list[float] = []
    critic_vals: list[float] = []
    oracle_vals: list[float] = []
    mixed_critic: list[float] = []
    mixed_random: list[float] = []
    attempts = 0
    for idxs in multi.values():
        attempts += len(idxs)
        ys = [float(y[i]) for i in idxs]
        ps = [float(p[i]) for i in idxs]
        p1 = sum(ys) / len(ys)
        mx = max(ps)
        tied_y = [yv for pv, yv in zip(ps, ys, strict=True) if pv == mx]
        c1 = sum(tied_y) / len(tied_y)
        orc = 1.0 if any(yv >= 0.5 for yv in ys) else 0.0
        pass1_vals.append(p1)
        critic_vals.append(c1)
        oracle_vals.append(orc)
        if 0.0 < p1 < 1.0:
            mixed_critic.append(c1)
            mixed_random.append(p1)
    pass_at_1 = sum(pass1_vals) / len(pass1_vals)
    critic_at_1 = sum(critic_vals) / len(critic_vals)
    oracle_at_k = sum(oracle_vals) / len(oracle_vals)
    gap = oracle_at_k - pass_at_1
    return {
        "tasks": len(multi),
        "attempts": attempts,
        "mixed_tasks": len(mixed_critic),
        "pass_at_1": pass_at_1,
        "critic_at_1": critic_at_1,
        "oracle_at_k": oracle_at_k,
        "oracle_gap_captured": ((critic_at_1 - pass_at_1) / gap) if gap > 1e-12 else None,
        "mixed_pick_rate": (sum(mixed_critic) / len(mixed_critic)) if mixed_critic else None,
        "mixed_random_rate": (sum(mixed_random) / len(mixed_random)) if mixed_random else None,
    }


def interval(p: np.ndarray, y: np.ndarray, seed: int, boot: int) -> tuple[float | None, float | None]:
    """The 2.5th and 97.5th percentiles of AUROC over `boot` resamples of the items, with replacement."""
    rng = np.random.default_rng(seed)
    got = []
    for _ in range(boot):
        k = rng.integers(0, len(p), len(p))
        a = auroc(p[k], y[k])
        if a is not None:
            got.append(a)
    if len(got) < max(1, boot // 2):
        return None, None
    return float(np.percentile(got, 2.5)), float(np.percentile(got, 97.5))


# ------------------------------------------------------------------------------------- critics that read no model


def sparse(rows: list[dict[int, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, c, v = [], [], []
    for i, feats in enumerate(rows):
        for j, x in feats.items():
            r.append(i)
            c.append(j)
            v.append(x)
    return np.array(r, dtype=np.int64), np.array(c, dtype=np.int64), np.array(v, dtype=np.float64)


def logistic(
    feats: list[dict[int, float]], y: np.ndarray, l2: float = 1.0, steps: int = 300
) -> tuple[np.ndarray, float]:
    """L2 logistic regression on hashed sparse features, by full-batch gradient descent with Adam: numpy alone."""
    r, c, v = sparse(feats)
    n = len(feats)
    if n == 0:
        return np.zeros(DIM), 0.0
    if len(c):
        active, inv = np.unique(c, return_inverse=True)
    else:
        active, inv = np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    k = len(active)
    wa, b = np.zeros(k), 0.0
    m, s, mb, sb = np.zeros(k), np.zeros(k), 0.0, 0.0
    lr, b1, b2 = 0.05, 0.9, 0.999
    for t in range(1, steps + 1):
        z = (np.bincount(r, weights=v * wa[inv], minlength=n) if k else np.zeros(n)) + b
        g = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0))) - y
        if k:
            gw = np.bincount(inv, weights=v * g[r], minlength=k) / n + l2 * wa / n
            m = b1 * m + (1 - b1) * gw
            s = b2 * s + (1 - b2) * gw * gw
            wa -= lr * (m / (1 - b1**t)) / (np.sqrt(s / (1 - b2**t)) + 1e-8)
        gb = float(g.mean())
        mb = b1 * mb + (1 - b1) * gb
        sb = b2 * sb + (1 - b2) * gb * gb
        b -= lr * (mb / (1 - b1**t)) / (math.sqrt(sb / (1 - b2**t)) + 1e-8)
    w = np.zeros(DIM)
    if k:
        w[active] = wa
    return w, b


def apply(feats: list[dict[int, float]], wb: tuple[np.ndarray, float]) -> np.ndarray:
    w, b = wb
    out = []
    for f in feats:
        z = max(-60.0, min(60.0, sum(x * w[j] for j, x in f.items()) + b))
        out.append(1.0 / (1.0 + math.exp(-z)))
    return np.array(out, dtype=np.float64)


def words(x: dict[str, Any]) -> dict[int, float]:
    text = user_text(x)
    text = text if len(text) <= HEAD + TAIL else text[:HEAD] + "\n" + text[-TAIL:]
    toks = [t.lower() for t in TOKEN.findall(text)]
    counts: dict[int, float] = defaultdict(float)
    for i, t in enumerate(toks):
        counts[h("w:" + t) % DIM] += 1
        if i:
            counts[h(f"p:{toks[i - 1]} {t}") % DIM] += 1
    return {j: 1 + math.log(k) for j, k in counts.items()}


def labels(x: dict[str, Any]) -> dict[int, float]:
    out: dict[int, float] = {h("bias-label") % DIM: 1.0}
    for lab in x.get("rules") or ():
        out[h("l:" + lab) % DIM] = 1.0
    for lab in LABEL_LINE.findall(user_text(x)):
        out[h("l:" + lab) % DIM] = 1.0
    return out


def tfidf(train: list[dict[int, float]], *rest: list[dict[int, float]]) -> list[list[dict[int, float]]]:
    df: dict[int, int] = defaultdict(int)
    for f in train:
        for j in f:
            df[j] += 1
    n = len(train)

    def one(f: dict[int, float]) -> dict[int, float]:
        g = {j: x * (math.log((1 + n) / (1 + df.get(j, 0))) + 1) for j, x in f.items()}
        norm = math.sqrt(sum(x * x for x in g.values())) or 1.0
        return {j: x / norm for j, x in g.items()}

    return [[one(f) for f in fs] for fs in (train, *rest)]


def cheap(items: list[dict[str, Any]], fit: list[dict[str, Any]] | None, seed: int) -> dict[str, np.ndarray]:
    """The three critics' p for every item: fitted on --fit, or out of fold with the folds by repository."""
    y = np.array([x["y"] for x in items], dtype=np.float64)
    if fit is not None:
        groups = [(fit, list(range(len(items))))]
    else:
        fold = [h(f"{seed}:{x['repo']}") % FOLDS for x in items]
        groups = [
            ([x for x, f in zip(items, fold, strict=True) if f != k], [i for i, f in enumerate(fold) if f == k])
            for k in range(FOLDS)
        ]
    out = {name: np.full(len(items), float(y.mean())) for name in ("bag of words", "rule labels", "set name")}
    for train, idx in groups:
        if not idx or not train:
            continue
        ty = np.array([x["y"] for x in train], dtype=np.float64)
        if ty.min() == ty.max():
            for name in out:
                out[name][idx] = ty[0]
            continue
        test = [items[i] for i in idx]
        tw, sw = tfidf([words(x) for x in train], [words(x) for x in test])
        out["bag of words"][idx] = apply(sw, logistic(tw, ty))
        out["rule labels"][idx] = apply([labels(x) for x in test], logistic([labels(x) for x in train], ty))
        rate: dict[str, list[float]] = defaultdict(list)
        for x in train:
            rate[x["set"]].append(x["y"])
        prior = float(ty.mean())
        out["set name"][idx] = [(sum(rate[x["set"]]) + prior) / (len(rate[x["set"]]) + 1) for x in test]
    return out


# ------------------------------------------------------------------------------------------------------- a model


def word_ids(tok: Any) -> tuple[int, int]:
    """The first token of each answer word, as it starts the answer."""
    ids = []
    for w in WORDS:
        got = tok.encode(w, add_special_tokens=False)
        if not got:
            raise SystemExit(f"the tokenizer gives no token for {w}")
        ids.append(got[0])
    if ids[0] == ids[1]:
        raise SystemExit(
            f"{WORDS[0]} and {WORDS[1]} start with the same token: the first token cannot tell them apart"
        )
    return ids[0], ids[1]


def encode(tok: Any, messages: list[dict[str, Any]], max_tokens: int) -> tuple[list[int], bool]:
    try:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok.encode(text, add_special_tokens=False)
    if not ids:
        raise SystemExit("an item encoded to zero tokens")
    if len(ids) <= max_tokens:
        return ids, False
    head = max_tokens // 4
    return ids[:head] + ids[len(ids) - (max_tokens - head) :], True


def _sigmoid_f64(z: float) -> float:
    import math  # noqa: PLC0415

    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def score_item(model: Any, ids: list[int], pair: tuple[int, int]) -> tuple[float, float]:
    """Return `(z_margin, verdict_mass)` in float64 from one forward pass, avoiding float32 sigmoid saturation."""
    import torch  # noqa: PLC0415  torch only when a model is asked: the cheap critics need numpy alone

    x = torch.tensor([ids], device=model.device)
    with torch.inference_mode():
        try:
            logits = model(input_ids=x, logits_to_keep=1, use_cache=False).logits
        except TypeError:
            try:
                logits = model(input_ids=x, logits_to_keep=1).logits
            except TypeError:
                logits = model(input_ids=x).logits
    last = logits[0, -1].double()
    z = float((last[pair[0]] - last[pair[1]]).item())
    lse = float(torch.logsumexp(last, dim=-1).item())
    mass = float(torch.exp(last[pair[0]] - lse).item() + torch.exp(last[pair[1]] - lse).item())
    return z, mass


def p_hold(model: Any, ids: list[int], pair: tuple[int, int], temperature: float = 1.0) -> float:
    """The chance of HOLD against FAIL at the first token of the answer, from one forward pass (float64)."""
    z, _ = score_item(model, ids, pair)
    return _sigmoid_f64(z / temperature)


def resolve_device(device: str) -> str:
    import torch  # noqa: PLC0415  as in p_hold

    return device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")


def attach_adapter(model: Any, adapter: str, device: str) -> Any:
    from peft import PeftModel  # noqa: PLC0415  as in p_hold

    critic_dir = str(Path(__file__).resolve().parent)
    if critic_dir not in sys.path:
        sys.path.insert(0, critic_dir)
    import hf_uri  # noqa: PLC0415

    resolved_adapter = hf_uri.resolve_adapter_uri(adapter)
    peft_model = PeftModel.from_pretrained(model, resolved_adapter)
    if getattr(model, "hf_device_map", None):
        for mod in peft_model.modules():
            base_layer = getattr(mod, "base_layer", None)
            if base_layer is not None and hasattr(base_layer, "weight"):
                target_dev = base_layer.weight.device
                for attr in ("lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B"):
                    sub = getattr(mod, attr, None)
                    if sub is not None:
                        sub.to(target_dev)
        return peft_model.eval()
    return peft_model.to(device).eval()


def load_model(name: str, adapter: str | None, device: str, *, device_map: str | None = None) -> tuple[Any, Any]:
    import torch  # noqa: PLC0415  as in p_hold
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    dev = resolve_device(device)
    dtype = torch.bfloat16 if dev.startswith("cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained(name)
    load_kw: dict[str, Any] = {"dtype": dtype}
    if device_map:
        load_kw["device_map"] = device_map
    try:
        model = AutoModelForCausalLM.from_pretrained(name, **load_kw)
    except ValueError:  # a model whose text tower sits in a multimodal class (Gemma 4)
        from transformers import AutoModelForImageTextToText  # noqa: PLC0415

        model = AutoModelForImageTextToText.from_pretrained(name, **load_kw)
    model = model.eval() if device_map else model.to(dev).eval()
    if adapter:
        model = attach_adapter(model, adapter, dev)
    return tok, model


def _check_gemma_model_turn_suffix(tok: Any, ids: list[int]) -> None:
    """Guard against chat-template drift (e.g. accidental thinking block) on Gemma-4-style `<|turn>` tokenizers."""
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    if "<|turn>" not in vocab:
        return
    marker = tok.encode("<|turn>model\n", add_special_tokens=False)
    if marker and ids[-len(marker) :] != marker:
        raise RuntimeError(
            f"Encoded eval prompt does not end with Gemma `<|turn>model\\n` token ids {marker}; "
            f"got suffix {ids[-len(marker) :]} (check chat_template / enable_thinking=False)."
        )


def score_model(
    tok: Any, model: Any, items: list[dict[str, Any]], max_tokens: int, label: str = "", temperature: float = 1.0
) -> tuple[np.ndarray, dict[str, Any]]:
    pair = word_ids(tok)
    out, zs, masses, cut, tokens, t0 = [], [], [], 0, 0, time.time()
    checked_suffix = False
    for i, x in enumerate(items, 1):
        ids, was_cut = encode(tok, x["messages"], max_tokens)
        if not checked_suffix:
            _check_gemma_model_turn_suffix(tok, ids)
            checked_suffix = True
        cut += int(was_cut)
        tokens += len(ids)
        z, mass = score_item(model, ids, pair)
        zs.append(z)
        masses.append(mass)
        out.append(_sigmoid_f64(z / temperature))
        if label and (i % 25 == 0 or i == len(items)):
            dt = max(1e-6, time.time() - t0)
            print(
                f"[{label}] {i}/{len(items)} items, {tokens / dt:.0f} tok/s ({dt:.1f}s)", file=sys.stderr, flush=True
            )
    dt = time.time() - t0
    dtype = str(next(model.parameters()).dtype) if hasattr(model, "parameters") else "?"
    p_arr = np.array(out, dtype=np.float64)
    z_arr = np.array(zs, dtype=np.float64)
    mean_mass = round(float(np.mean(masses)), 4) if masses else None
    sat = int(np.sum((p_arr >= 1.0 - 1e-7) | (p_arr <= 1e-7)))
    exact_one = int(np.sum(p_arr == 1.0))
    exact_zero = int(np.sum(p_arr == 0.0))
    unique_z_ratio = round(len(set(z_arr.tolist())) / len(z_arr), 4) if len(z_arr) else None
    if label and label.startswith("ours") and mean_mass is not None and mean_mass < 0.95:
        print(
            f"WARN [{label}]: mean verdict mass p(HOLD)+p(FAIL)={mean_mass:.4f} < 0.95 (check prompt/template parity)",
            file=sys.stderr,
            flush=True,
        )
    return p_arr, {
        "scored": len(items),
        "cut": cut,
        "tokens": tokens,
        "seconds": round(dt, 1),
        "tok_per_s": round(tokens / max(1e-6, dt)),
        "device": str(model.device),
        "dtype": dtype,
        "temperature": temperature,
        "word_ids": {"HOLD": pair[0], "FAIL": pair[1]},
        "mean_verdict_mass": mean_mass,
        "saturated_count": sat,
        "exact_one_count": exact_one,
        "exact_zero_count": exact_zero,
        "unique_z_ratio": unique_z_ratio,
        "z": z_arr.tolist(),
    }


def ask(
    name: str, adapter: str | None, items: list[dict[str, Any]], device: str, max_tokens: int
) -> tuple[np.ndarray, dict[str, Any]]:
    tok, model = load_model(name, adapter, device)
    return score_model(tok, model, items, max_tokens, label="ours" if adapter else "base")


# --------------------------------------------------------------------------------------------------- the table


def rows_of(
    name: str,
    p: np.ndarray,
    items: list[dict[str, Any]],
    seed: int,
    boot: int,
    target_far: float = 0.10,
    *,
    logits: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    y = np.array([x["y"] for x in items], dtype=np.float64)
    s = p if logits is None else np.asarray(logits, dtype=np.float64)
    flagged, tau_raw = alarm_oof(s, y, [x["repo"] for x in items], seed, target_far)
    tau = (_sigmoid_f64(tau_raw) if (logits is not None and tau_raw is not None) else tau_raw)
    bok = best_of_k(s, y, [str(x.get("task") or "") for x in items])
    scopes: dict[str, list[int]] = {"pooled": list(range(len(items)))}
    for i, x in enumerate(items):
        scopes.setdefault(x["set"], []).append(i)
    out = []
    for scope, idx in scopes.items():
        k = np.array(idx)
        yk, pk, sk, fk = y[k], p[k], s[k], flagged[k]
        lo, hi = interval(sk, yk, seed, boot)
        pos_mask, neg_mask = yk == 1, yk == 0
        row: dict[str, Any] = {
            "reader": name,
            "seed": seed,
            "scope": scope,
            "n": len(idx),
            "held": round(float(yk.mean()), 3),
            "auroc": auroc(sk, yk),
            "lo": lo,
            "hi": hi,
            "brier": brier(pk, yk),
            "ece": ece(pk, yk),
            "far": float(fk[pos_mask].mean()) if pos_mask.any() else None,
            "catch": float(fk[neg_mask].mean()) if neg_mask.any() else None,
            "alarm_rate": float(fk.mean()),
            "threshold": tau,
        }
        if scope == "pooled" and bok is not None:
            row["best_of_k"] = bok
        out.append(row)
    return out


def summarize(rows: list[dict[str, Any]], target_far: float = 0.10) -> dict[str, dict[str, Any]]:
    """Per-reader averages across seeds: pooled AUROC/CI/Brier/ECE/alarm and row-weighted within-set AUROC."""
    order: list[str] = []
    by_seed: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["reader"] not in by_seed:
            order.append(r["reader"])
        by_seed[r["reader"]][int(r["seed"])].append(r)

    def avg(xs: list[float]) -> float | None:
        return sum(xs) / len(xs) if xs else None

    out: dict[str, dict[str, Any]] = {}
    for name in order:
        metrics: dict[str, list[float]] = defaultdict(list)
        bok_metrics: dict[str, list[float]] = defaultdict(list)
        bok_counts: list[dict[str, int]] = []
        for seed_rows in by_seed[name].values():
            w_num, w_den = 0.0, 0
            for r in seed_rows:
                if r["scope"] == "pooled":
                    for k in ("auroc", "lo", "hi", "brier", "ece", "far", "catch", "alarm_rate", "threshold"):
                        if r.get(k) is not None:
                            metrics[k].append(float(r[k]))
                    bok = r.get("best_of_k")
                    if isinstance(bok, dict):
                        bok_counts.append(
                            {
                                "tasks": int(bok["tasks"]),
                                "attempts": int(bok["attempts"]),
                                "mixed_tasks": int(bok["mixed_tasks"]),
                            }
                        )
                        for bk in ("pass_at_1", "critic_at_1", "oracle_at_k", "oracle_gap_captured", "mixed_pick_rate", "mixed_random_rate"):
                            if bok.get(bk) is not None:
                                bok_metrics[bk].append(float(bok[bk]))
                elif r["auroc"] is not None:
                    w_num += float(r["auroc"]) * int(r["n"])
                    w_den += int(r["n"])
            if w_den:
                metrics["within_auroc"].append(w_num / w_den)
        entry: dict[str, Any] = {
            "seeds": len(by_seed[name]),
            "pooled_auroc": avg(metrics["auroc"]),
            "pooled_lo": avg(metrics["lo"]),
            "pooled_hi": avg(metrics["hi"]),
            "within_auroc": avg(metrics["within_auroc"]),
            "brier": avg(metrics["brier"]),
            "ece": avg(metrics["ece"]),
            "target_far": target_far,
            "far": avg(metrics["far"]),
            "catch": avg(metrics["catch"]),
            "alarm_rate": avg(metrics["alarm_rate"]),
            "threshold": avg(metrics["threshold"]),
        }
        if bok_counts:
            entry["best_of_k"] = {
                "tasks": round(sum(c["tasks"] for c in bok_counts) / len(bok_counts), 1),
                "attempts": round(sum(c["attempts"] for c in bok_counts) / len(bok_counts), 1),
                "mixed_tasks": round(sum(c["mixed_tasks"] for c in bok_counts) / len(bok_counts), 1),
                "pass_at_1": avg(bok_metrics["pass_at_1"]),
                "critic_at_1": avg(bok_metrics["critic_at_1"]),
                "oracle_at_k": avg(bok_metrics["oracle_at_k"]),
                "oracle_gap_captured": avg(bok_metrics["oracle_gap_captured"]),
                "mixed_pick_rate": avg(bok_metrics["mixed_pick_rate"]),
                "mixed_random_rate": avg(bok_metrics["mixed_random_rate"]),
            }
        out[name] = entry
    return out


def fmt(v: float | None) -> str:
    return "  -  " if v is None else f"{v:.3f}"


def table(rows: list[dict[str, Any]], target_far: float = 0.10) -> str:
    far_col = f"catch@{int(round(target_far * 100))}%"
    lines = [
        f"{'reader':<14} {'seed':>4} {'scope':<40} {'n':>5} {'held':>5} {'AUROC':>6} {'95% interval':>14} {'Brier':>6} {'ECE':>6} {far_col:>9} {'FAR':>6}"
    ]
    for r in rows:
        ci = f"{fmt(r['lo'])}-{fmt(r['hi'])}"
        lines.append(
            f"{r['reader']:<14} {r['seed']:>4} {r['scope'][:40]:<40} {r['n']:>5} {r['held']:>5.3f} "
            f"{fmt(r['auroc']):>6} {ci:>14} {r['brier']:>6.3f} {r['ece']:>6.3f} {fmt(r['catch']):>9} {fmt(r['far']):>6}"
        )
    return "\n".join(lines)


def mean_table(rows: list[dict[str, Any]], target_far: float = 0.10) -> str:
    """The pooled AUROC, within-set AUROC, Brier, ECE and calibrated alarm of each reader, averaged over seeds."""
    far_col = f"catch@{int(round(target_far * 100))}%"
    summary = summarize(rows, target_far)
    lines = [
        f"{'reader':<14} {'pooled AUROC':>12} {'within-set AUROC':>16} {'Brier':>6} {'ECE':>6} {far_col:>9} {'FAR':>6}"
    ]
    for name, d in summary.items():
        lines.append(
            f"{name:<14} {fmt(d['pooled_auroc']):>12} {fmt(d['within_auroc']):>16} "
            f"{fmt(d['brier']):>6} {fmt(d['ece']):>6} {fmt(d['catch']):>9} {fmt(d['far']):>6}"
        )
    has_bok = any("best_of_k" in d for d in summary.values())
    if has_bok:
        lines.extend(
            [
                "",
                f"{'reader':<14} {'tasks':>6} {'Pass@1':>7} {'Critic@1':>9} {'Oracle@k':>9} {'gap%':>7} {'mixed_pick':>11}",
            ]
        )
        for name, d in summary.items():
            b = d.get("best_of_k")
            if not b:
                continue
            gap_s = "  -  " if b["oracle_gap_captured"] is None else f"{100 * b['oracle_gap_captured']:5.1f}%"
            lines.append(
                f"{name:<14} {b['tasks']:6.0f} {fmt(b['pass_at_1']):>7} {fmt(b['critic_at_1']):>9} "
                f"{fmt(b['oracle_at_k']):>9} {gap_s:>7} {fmt(b['mixed_pick_rate']):>11}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--items", type=Path, required=True, help="the test items, one JSON a line (fresh.py writes them)")
    ap.add_argument(
        "--model", help="the base model: a Hub id or a folder. Without it only the cheap critics are scored"
    )
    ap.add_argument(
        "--ours-model",
        help="optional distinct model dir/id for `ours` (e.g. merged Stage-1/Stage-2 weights); "
        "attaches `--adapter` if also given",
    )
    ap.add_argument("--adapter", help="our LoRA adapter (a Hub id or a folder): scored as `ours` beside `base`")
    ap.add_argument("--no-base", action="store_true", help="score only `ours` (`--adapter` and/or `--ours-model`)")
    ap.add_argument("--seed", default="1,2,3", help="the seeds, a comma list")
    ap.add_argument("--take", type=int, help="score this many items a seed, drawn by the seed (default: all)")
    ap.add_argument("--fit", type=Path, help="fit the cheap critics on this training file instead of out of fold")
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap resamples")
    ap.add_argument(
        "--far", type=float, default=0.10, help="target false-alarm rate for the out-of-fold calibrated alarm"
    )
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="positive temperature scaling on (l_HOLD - l_FAIL) for `ours` (fit on validation via calibrate.py)",
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument(
        "--out", type=Path, help="write every number and every p here (JSON); keep it outside the repository"
    )
    a = ap.parse_args(argv)
    if not 0.0 < a.far < 1.0:
        raise SystemExit("--far must be strictly between 0 and 1")
    if a.boot < 1:
        raise SystemExit("--boot must be at least 1")
    if a.max_tokens < 4:
        raise SystemExit("--max-tokens must be at least 4")
    if a.temperature <= 0.0:
        raise SystemExit("--temperature must be strictly positive")
    seeds = [int(s) for s in a.seed.split(",") if s.strip()]
    if not seeds:
        raise SystemExit("--seed must name at least one integer seed")
    if a.no_base and a.model and not (a.adapter or a.ours_model):
        raise SystemExit("--no-base requires --adapter or --ours-model when --model is set")
    items = load(a.items)
    fit = load(a.fit) if a.fit else None

    seed_indices: dict[int, list[int]] = {}
    for seed in seeds:
        idx = list(range(len(items)))
        if a.take and a.take < len(items):
            idx = sorted(idx, key=lambda i: hashlib.sha256(f"{seed}:{items[i]['id']}".encode()).hexdigest())[: a.take]
        seed_indices[seed] = idx
    used = sorted({i for idx in seed_indices.values() for i in idx})
    pos_of = {i: k for k, i in enumerate(used)}
    used_items = [items[i] for i in used]

    models: dict[str, np.ndarray] = {}
    raw_logits: dict[str, np.ndarray] = {}
    runs: dict[str, Any] = {}
    if a.model or a.ours_model:
        dev = resolve_device(a.device)
        model = None
        try:
            if a.model and not a.no_base:
                tok, model = load_model(a.model, None, dev)
                models["base"], runs["base"] = score_model(tok, model, used_items, a.max_tokens, label="base")
                if "z" in runs["base"]:
                    raw_logits["base"] = np.array(runs["base"]["z"], dtype=np.float64)
                if a.ours_model:
                    del model
                    model = None
                    if dev.startswith("cuda"):
                        import torch  # noqa: PLC0415

                        torch.cuda.empty_cache()
                    tok, model = load_model(a.ours_model, a.adapter, dev)
                    models["ours"], runs["ours"] = score_model(
                        tok, model, used_items, a.max_tokens, label="ours", temperature=a.temperature
                    )
                elif a.adapter:
                    model = attach_adapter(model, a.adapter, dev)
                    models["ours"], runs["ours"] = score_model(
                        tok, model, used_items, a.max_tokens, label="ours", temperature=a.temperature
                    )
            elif a.ours_model or a.adapter:
                ours_base = a.ours_model or a.model
                assert ours_base is not None
                tok, model = load_model(ours_base, a.adapter, dev)
                models["ours"], runs["ours"] = score_model(
                    tok, model, used_items, a.max_tokens, label="ours", temperature=a.temperature
                )
            if "ours" in runs and "z" in runs["ours"]:
                raw_logits["ours"] = np.array(runs["ours"]["z"], dtype=np.float64)
        finally:
            if model is not None:
                del model
            if dev.startswith("cuda"):
                import torch  # noqa: PLC0415

                torch.cuda.empty_cache()

    scaled_logits: dict[str, np.ndarray] = {}
    for name, z_arr in raw_logits.items():
        scaled_logits[name] = (z_arr / a.temperature) if name == "ours" else z_arr

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        idx = seed_indices[seed]
        sub = [items[i] for i in idx]
        readers = {name: np.array([p[pos_of[i]] for i in idx], dtype=np.float64) for name, p in models.items()}
        reader_logits = {
            name: np.array([z[pos_of[i]] for i in idx], dtype=np.float64) for name, z in scaled_logits.items()
        }
        readers.update(cheap(sub, fit, seed))
        for name, p in readers.items():
            rows += rows_of(name, p, sub, seed, a.boot, a.far, logits=reader_logits.get(name))

    summary = summarize(rows, a.far)
    print(table(rows, a.far))
    print()
    print(mean_table(rows, a.far))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "items": str(a.items),
            "n": len(items),
            "scored": len(used_items),
            "model": a.model,
            "ours_model": a.ours_model,
            "adapter": a.adapter,
            "seeds": seeds,
            "take": a.take,
            "boot": a.boot,
            "max_tokens": a.max_tokens,
            "target_far": a.far,
            "runs": runs,
            "summary": summary,
            "rows": rows,
            "p": {
                name: dict(zip([x["id"] for x in used_items], map(float, p), strict=True))
                for name, p in models.items()
            },
            "z": {
                name: dict(zip([x["id"] for x in used_items], map(float, z), strict=True))
                for name, z in raw_logits.items()
            },
            "y": {x["id"]: int(x["y"]) for x in used_items},
        }
        a.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
