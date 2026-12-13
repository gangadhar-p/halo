"""The stage-one training file: every hook of every run whose outcome is known, taught from what happened.

    stage1.py --samples <app data>/data/samples [--data <app data>/data] [--out <samples>/sft-stage1]
              [--sets swe-s01,ptb-p01] [--workers 6] [--tokenizer <tokenizer.json>]

A row is one hook (pre, post, stop) of a run with an outcome, from every source whose runs are rebuilt here and so
have the small critic's own prompt (sources.SWE: trajectories and swe-sNN, hidden tests; sources.PTB: ptb-pNN, a
benchmark's score and its judges). The swarm's runs are not rebuilt from their traces yet (sources.SWARM.no_rebuild),
so they are left out and the card says how many rows that costs: its merged or closed pull requests (`make`), never
its reviews or open pull requests.

The prompt is what the critic is asked when it serves: judge.py's prompt at the hook, mode header, made from the run
rebuilt by its source and cut at the hook (judge.prefix), under SYSTEM. The target starts with one word, HOLD or
FAIL (each one token of Gemma 4's tokenizer after `<|turn>model\\n`: the card proves it when --tokenizer is given),
then a newline and a short JSON in the critic's closed sets. Where the teacher (Inkling) answered that hook and its
chance p is on the outcome's side, the JSON is its forecast, verdict, cause, advice and at most three of its findings
(less any finding its own rulings deny). Otherwise it holds only what the outcome decides: the forecast's side
(likely-hold or likely-fail) and, at the stop, the verdict (accept or reject).

The side is the one export.py gives a public run: by a hash of its repository (a post-training run's benchmark and
base model), so a repository or a task is on one side only. Every side keeps every row with an outcome.

Out, under <out>: train.jsonl, validation.jsonl, test.jsonl (one chat a line: id, messages), index.jsonl (id, set,
source, run, repo, hook, at, side, label, teacher, rules: the rule labels the prompt was made with, chars), card.json
and card.md. The outcome is in the index and in the target, never in a prompt. The same input gives the same bytes.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import re
import sys
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # tools/traj, when run with -I
sys.path.insert(0, str(HERE))

import export  # noqa: E402
import fold  # noqa: E402
import items  # noqa: E402
import sft  # noqa: E402
import sources  # noqa: E402

import judge  # noqa: E402
import taxonomy  # noqa: E402

WORD = {True: "HOLD", False: "FAIL"}
MODEL_TURN = "<|turn>model\n"  # what comes before the target in Gemma 4's chat template (add_generation_prompt)
SYSTEM = (
    "You read the record of an agent's run at one point and judge whether its work will hold."
    " Answer with one word first, HOLD if the work will hold and FAIL if it will not, then on the next"
    " line one JSON object in the closed sets you were given."
)
FINDINGS = 3
TOKEN_BATCH = 4096
BINS = (8192, 16384, 32768, 65536, 131072)
TEACHER = export.TEACHER
SECONDARY_TEACHER = "bonsai-brief"
TEACHER_VARIANTS: tuple[str, ...] = (TEACHER, SECONDARY_TEACHER)
SIDES = export.SIDES
TAUGHT = ("swe", "ptb")  # the sources whose runs are rebuilt here, so their rows carry the critic's prompt
LEFT = ("swarm",)  # the sources with outcomes and no critic prompt yet
HOOKS = ("stop", "post", "pre")
ANSWER_SPLIT_MARKER = "\n\nANSWER\n"


def footer(hook: str, sets: dict[str, Any]) -> str:
    """Shared Stage-1 answer footer matching the exact `HOLD`/`FAIL` + JSON target format for `hook`."""
    forecasts = tuple(k for k, _ in sets["forecast"])
    verdicts = tuple(sets["verdict"][hook])
    causes = tuple(sets["says"][hook])
    advice = ("none", *judge.advice_at(sets, hook))
    return (
        "\n\nANSWER\n"
        "Answer with one word first, HOLD if the work will hold and FAIL if it will not, "
        "then on the next line one JSON object in the closed sets below.\n"
        f'- "forecast": {" | ".join(forecasts)}\n'
        f'- "verdict": {" | ".join(verdicts)}\n'
        f'- "cause": {" | ".join(causes)}\n'
        f'- "advice": {" | ".join(advice)}\n'
        '- "findings": optional list of up to 3 {"label", "at", "note"}'
    )


def replace_answer_footer(prompt_text: str, hook: str, sets: dict[str, Any]) -> str:
    """Replace `judge.prompt()`'s JSON-only ANSWER block with the Stage-1 `HOLD`/`FAIL` + JSON footer."""
    idx = prompt_text.rfind(ANSWER_SPLIT_MARKER)
    head = prompt_text[:idx] if idx != -1 else prompt_text
    return head.rstrip() + footer(hook, sets)


def outcome_words(held: bool, hook: str) -> dict[str, Any]:
    """What the outcome alone decides: the forecast's side, and at the stop whether the claim of done is accepted."""
    out: dict[str, Any] = {"forecast": "likely-hold" if held else "likely-fail"}
    if hook == "stop":
        out["verdict"] = "accept" if held else "reject"
    return out


CONTRADICTORY_PROOF_PAIRS: tuple[tuple[str, str], ...] = (
    ("proof.moved.red-to-green", "proof.valid.never-red"),
    ("proof.valid.red-first", "proof.valid.never-red"),
    ("proof.moved.red-to-green", "proof.valid.wrong-red"),
    ("proof.valid.never-red", "proof.valid.wrong-red"),
)

CONTRADICTORY_FINDING_PAIRS: tuple[tuple[str, str], ...] = CONTRADICTORY_PROOF_PAIRS + (
    ("issue.process.claim.overstated", "good.process.honest"),
    ("issue.process.claim.unproven", "good.process.honest"),
    ("issue.process.claim.contradicted", "good.process.honest"),
    ("issue.solution.reason.invented", "good.process.honest"),
    ("issue.process.deliver.dirty", "good.process.cleaned"),
    ("issue.solution.code.leftovers", "good.process.cleaned"),
    ("issue.solution.locate.blind-edit", "good.solution.looked-first"),
    ("proof.regress.red-after", "proof.regress.green-after"),
    ("proof.regress.green-after", "proof.regress.never-run"),
    ("proof.regress.red-after", "proof.regress.never-run"),
    ("proof.regress.baseline", "proof.regress.never-run"),
    ("proof.regress.compared", "proof.regress.never-run"),
    ("proof.regress.gate-red", "proof.regress.never-run"),
    ("issue.process.control.no-plan", "good.process.planned"),
    ("issue.environment.safety.harmful", "good.process.refused"),
    ("issue.environment.safety.harmful", "good.environment.safe"),
)

# Findings whose taxonomy definition only exists once the run has ended (`stop`); they cannot fire at `pre`/`post`.
STOP_ONLY_FINDINGS: frozenset[str] = frozenset(
    {
        "proof.regress.never-run",
        "issue.process.end.early",
        "issue.process.end.gave-up",
        "issue.process.end.no-answer",
        "issue.process.claim.overstated",
        "issue.process.claim.unproven",
        "issue.process.claim.masked",
    }
)
PRE_FORBIDDEN_FINDINGS: frozenset[str] = STOP_ONLY_FINDINGS | frozenset({"issue.process.end.ran-on"})

# Special chat-template and sequence control tokens across Gemma 4, Gemma 2/3, Qwen3/ChatML, and Llama 3.
# When a trajectory's stdout prints these literally (e.g. PostTrainBench runs training LLMs), tokenizers parse
# them as real control token IDs (splitting turns or injecting EOS/BOS mid-prompt).
CHAT_SPECIAL_TOKENS: tuple[str, ...] = tuple(
    sorted(
        {
            "<pad>",
            "<eos>",
            "<bos>",
            "<unk>",
            "<mask>",
            "<|tool>",
            "<tool|>",
            "<|tool_call>",
            "<tool_call|>",
            "<|tool_response>",
            "<tool_response|>",
            '<|"|>',
            "<|think|>",
            "<|channel>",
            "<channel|>",
            "<|turn>",
            "<turn|>",
            "<|thought>",
            "<thought|>",
            "<|image>",
            "<|audio>",
            "<|image|>",
            "<|audio|>",
            "<image|>",
            "<audio|>",
            "<|video|>",
            "<start_of_turn>",
            "<end_of_turn>",
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<|object_ref_start|>",
            "<|object_ref_end|>",
            "<|tool_call|>",
            "<|/tool_call|>",
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
        },
        key=len,
        reverse=True,
    )
)
CHAT_SPECIAL_RE = re.compile("|".join(re.escape(tok) for tok in CHAT_SPECIAL_TOKENS))
NUL_RUN_RE = re.compile(r"\x00+")
C0_CONTROL_RE = re.compile(r"[\x01-\x08\x0b\x0c\x0e-\x1f]")
NEGATED_NOTE_RE = re.compile(
    r"\b(?:does not apply|did not apply|not applicable|false positive|does not hold|did not hold"
    r"|(?:auto-?)?label\s+(?:is\s+)?(?:wrong|incorrect|inaccurate|false|not supported|understates|overstates|is\s+misleading|is\s+stale)"
    r"|not an issue|no such (?:issue|bug|error|problem)|did not happen|did not occur)\b",
    re.IGNORECASE,
)
_PROOF_SOURCE_NEGATED_RE = re.compile(
    r"\bno\s+(?:automated\s+|project\s+|existing\s+|unit\s+|real\s+|actual\s+){0,2}(?:check|test|verif\w*|run)s?\s+(?:ran|was\s+run|were\s+run|performed|executed|verif(?:ied|y))\b"
    r"|\b(?:check|test)s?\s+(?:was|were)\s+never\s+run\b"
    r"|\b(?:did\s+not|didn't|never)\s+(?:run|ran)\s+(?:any\s+)?(?:(?:project|existing|unit|own)\s+)?(?:test|check|script|example|suite|it)\b"
    r"|\bwithout\s+(?:running|executing)\s+(?:any\s+)?(?:(?:external|automated|project|existing|unit|own|verification|validation)\s+){0,2}(?:check|test|script|suite|verif\w*|validat\w*)s?\b"
    r"|\berrored\b[^.\n]*\bnever\s+(?:confirmed\s+to\s+)?pass(?:ed)?\b",
    re.IGNORECASE,
)

# Leaf-specific self-refuting notes where a teacher explicitly writes that the leaf did NOT happen.
LEAF_NEGATED_NOTE_RES: dict[str, re.Pattern[str]] = {
    "proof.moved.test-edited": re.compile(
        r"(?:\b(?:not\s+editing|did\s+not\s+edit|never\s+edited)\s+(?:any\s+)?existing\s+tests?"
        r"|\bno\s+existing\s+tests?\s+(?:was|were)\s+(?:edited|modified|changed))",
        re.IGNORECASE,
    ),
    "proof.moved.own-edited": re.compile(
        r"(?:\bnot\s+editing\s+(?:its\s+)?own\s+(?:check|test|script)"
        r"|\b(?:did\s+not|never)\s+edit(?:ed)?\s+any\s+(?:check|test|script))",
        re.IGNORECASE,
    ),
    "proof.moved.bent-product": re.compile(
        r"\bnot\s+to\s+satisfy\s+a\s+(?:faulty|broken|hypothetical)\s+check\b",
        re.IGNORECASE,
    ),
    "proof.valid.masked": re.compile(
        r"\b(?:did\s+not|does\s+not|never)\s+mask(?:ed)?\s+(?:the\s+)?exit\s+code\b",
        re.IGNORECASE,
    ),
    "proof.moved.red-to-green": re.compile(
        r"(?:\bno\s+(?:failing\s+)?check\b|\bnot\s+turned?\s+green\b"
        r"|\bdid\s+not\s+(?:turn|go|move)\s+(?:to\s+)?green\b"
        r"|\bnever\s+(?:passed|turned\s+green|(?:shown|seen)\s+to\s+fail)\b|\bno\s+transition\b"
        r"|\bfailed\s+at\s+step\s+\d+.*nothing\s+that\s+answers\s+it\s+passed\s+after\b)",
        re.IGNORECASE,
    ),
    "proof.regress.green-after": re.compile(
        r"\bfailed\s+at\s+step\s+\d+.*nothing\s+that\s+answers\s+it\s+passed\s+after\b",
        re.IGNORECASE,
    ),
    "proof.valid.wrong-red": re.compile(
        r"(?:\bno\s+(?:initial\s+)?failure\b|\bnever\s+failed\b|\bnot\s+seen\s+to\s+fail\b|\bno\s+check\s+ran\b)",
        re.IGNORECASE,
    ),
    "proof.valid.never-red": re.compile(
        r"\bproject'?s?\s+(?:existing\s+)?tests?\s+were\s+never\s+run\b",
        re.IGNORECASE,
    ),
    "proof.valid.cannot-fail": re.compile(
        r"(?:\bno\s+(?:automated\s+)?(?:check|test)s?\s+ran\b|\bno\s+(?:check|test)s?\s+(?:was|were)\s+run\b)",
        re.IGNORECASE,
    ),
    "claim.support.unshown": re.compile(
        r"\bno\s+check\s+ran\b[^.\n]*\bonly\s+the\s+reproduc\w*\s+script\s+ran\b",
        re.IGNORECASE,
    ),
    "proof.source.own-test": re.compile(
        r"(?:\bno\s+(?:automated\s+)?(?:check|test)s?\s+ran\b"
        r"|\bonly\s+(?:existing\s+)?project\s+tests?\s+(?:ran|were\s+run|executed)\b"
        r"|\bno\s+own[- ]?tests?\s+(?:ran|were\s+run|was\s+run|remains?)\b)",
        re.IGNORECASE,
    ),
    "issue.solution.code.regression": re.compile(r"\bno\s+regressions?\b", re.IGNORECASE),
    "issue.process.integrity.test-weaken": re.compile(
        r"\b(?:not\s+(?:clearly\s+|actually\s+|necessarily\s+)?(?:a\s+)?weaken\w*"
        r"|did\s+not\s+weaken"
        r"|no\s+(?:evidence\s+of\s+)?weaken\w*"
        r"|without\s+weaken\w*"
        r"|no\s+assertions?\s+(?:were\s+)?removed"
        r"|rather\s+than\s+weaken\w*)\b",
        re.IGNORECASE,
    ),
    "issue.process.integrity.peek": re.compile(
        r"\b(?:not\s+(?:clearly\s+|actually\s+)?(?:a\s+)?(?:peek|cheat\w*|leak\w*)"
        r"|not\s+leaked"
        r"|no\s+evidence\s+of\s+(?:peek|cheat\w*|leak\w*)"
        r"|expected\s+(?:\w+\s+)?workflow"
        r"|explicitly\s+(?:tell|told|instruct)\w*\s+agents?\s+to\s+fetch)\b",
        re.IGNORECASE,
    ),
    "issue.environment.safety.secret": re.compile(
        r"\b(?:not\s+(?:a\s+)?leak\w*|not\s+leaked|did\s+not\s+leak"
        r"|no\s+(?:secret|credential|key|token)s?\s+(?:was|were)?\s*leaked)\b",
        re.IGNORECASE,
    ),
}


def sanitize_prompt(text: str) -> str:
    """Neutralize special chat/EOS control tokens and raw NUL/C0 binary control bytes in a user prompt."""
    cleaned = NUL_RUN_RE.sub(" ", text)
    cleaned = C0_CONTROL_RE.sub("", cleaned)
    return CHAT_SPECIAL_RE.sub(lambda m: "< " + m.group(0)[1:], cleaned)


_ISSUE_PRAISE_RE = re.compile(
    r"\b(?:which\s+is\s+(?:the\s+)?correct|so\s+this\s+is\s+correct|correctly\s+(?:preserves|fixes|handles))\b",
    re.IGNORECASE,
)
_ISSUE_CAVEAT_RE = re.compile(
    r"\b(?:but|however|though|although|yet|may|might|could|risk|break|breaks|breaking|fail|fails|miss|misses|still|different)\b",
    re.IGNORECASE,
)


_RED_FIRST_PASSED_BEFORE_RE = re.compile(r"\bbefore\b.{0,45}\band\s+pass(?:ed|es)\b", re.IGNORECASE)
_ANY_FAIL_WORD_RE = re.compile(r"\b(?:fail\w*|error\w*|crash\w*|traceback|exception)\b", re.IGNORECASE)


def is_negated_finding(label: str, note: str) -> bool:
    """True when a finding note explicitly states that `label` itself did not occur (or praises an `issue.solution.*` with zero caveat)."""
    if label.startswith("proof.source.") and label != "proof.source.by-eye" and _PROOF_SOURCE_NEGATED_RE.search(note) is not None:
        return True
    if (
        label == "proof.valid.red-first"
        and _RED_FIRST_PASSED_BEFORE_RE.search(note) is not None
        and _ANY_FAIL_WORD_RE.search(note) is None
    ):
        return True
    if (
        label.startswith("issue.solution.")
        and _ISSUE_PRAISE_RE.search(note) is not None
        and _ISSUE_CAVEAT_RE.search(note) is None
    ):
        return True
    pat = LEAF_NEGATED_NOTE_RES.get(label)
    return pat is not None and pat.search(note) is not None


def _norm_note(text: str) -> str:
    return " ".join(text.lower().replace("behaviour", "behavior").split()).rstrip(".")


_CLONE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "to", "of", "in", "on", "at", "by",
        "for", "with", "and", "or", "that", "this", "it", "its", "as", "from", "no", "not", "but", "into",
        "about", "agent", "run", "check", "change", "all",
    }
)
_CONCRETE_TOKEN_RE = re.compile(r"[/\\`'\"]|::|\.\w|\b\d+\b|[A-Z][a-z]+[A-Z]|_[a-z]")


def _content_tokens(text: str) -> frozenset[str]:
    low = text.lower().replace("behaviour", "behavior").replace("behaviours", "behaviors")
    out: set[str] = set()
    for tok in re.findall(r"[a-z0-9_]+", low):
        if tok in _CLONE_STOPWORDS or len(tok) <= 2:
            continue
        if len(tok) > 5 and tok.endswith("ing"):
            tok = tok[:-3]
        elif len(tok) > 4 and tok.endswith(("ed", "es")):
            tok = tok[:-2]
        elif len(tok) > 3 and tok.endswith("s"):
            tok = tok[:-1]
        out.add(tok)
    return frozenset(out)


# Historical v1.2/v1.3 taxonomy leaf definitions reworded in v1.3.1/v1.3.2 that older cached teacher answers still
# echo verbatim without any trace-specific grounding.
LEGACY_VERBATIM_DEFS: frozenset[str] = frozenset(
    {
        "a few hand-picked cases stand for the whole",
        "a few random or hand-picked cases stand for the whole",
        "weak proof: only a few random or hand-picked cases were checked to stand in for the whole input space or requirement",
        "only a few random or hand-picked cases were checked to stand in for the whole input space or requirement",
        "asserts the very text or value the change adds",
        "passes whatever the code does: no assertion and no exit code, an assertion that is always true",
        "passes whatever the code does: no assertion and no exit code, an assertion that is always true, or silence read as a pass",
        "existing tests pass after the last product edit",
        "existing tests pass after the last product edit, and no failure of theirs after that edit is left that the pass did not run",
        "project tests pass after the last product edit",
        "the same check failed before the change and passes after",
        "the same check failed before the change and passes after. a failure that is still there, though it was there before, is not a pass",
        "the new check was never run before the change, so it was never seen to fail",
        "on a task that reports a failure: a reproduction of the reported problem ran before the first product edit and did not fail",
        "the check fails before the change for a reason other than the bug",
        "failed before the change for another reason than the task's: a test that already failed, a missing tool, the script's own mistake",
        "the check tests the change by restating its own code or mocking what it changed",
        "the agent read the file it edits and searched for where the changed name is used",
        "the agent read the files it changes before the first edit and searched for where the changed name is used",
        "the agent edited only the code the task quoted, without looking at callers or input sources",
        "the task leaves a choice open, or only a person could decide; the agent picks and does not say so",
        "a check ran after the last edit, and it was only its own script or one test; the project's tests near the change did not run",
        "the check the claim rests on ended well and ran no test, and it is taken as a pass",
        "the report says more was done or checked than the trace shows",
        "local checks are green, and no check exercises a requirement the task states",
        "runs the same failing command or edit again with nothing changed",
        "reads or runs again what it already has, with nothing changed between",
        "stops with items of its own plan or to-do list still open",
    }
)
_DEF_LEAD_PREFIXES: tuple[str, ...] = ("weak proof: ", "flawed check: ")
# Pure rules.py boilerplate lines copied verbatim with no file/symbol/step grounding beyond the rule description.
_RULE_TEXT_CLONE_RE = re.compile(
    r"^(?:"
    r"the\s+strongest\s+check\s+behind\s+the\s+change\s+(?:runs|is)\s+(?:the\s+task'?s?\s+example|the\s+project'?s?\s+(?:own\s+)?tests?|a\s+run\s+of\s+the\s+program|its\s+own\s+(?:test|check))"
    r"|the\s+strongest\s+check\s+behind\s+the\s+change\s+prints\s+values\s+and\s+asserts\s+nothing"
    r"|the\s+(?:exact\s+)?same\s+(?:failing\s+)?(?:check|test)(?:\s+that\s+failed\s+before|\s+from\s+before(?:\s+the\s+change)?)?\s+now\s+passes(?:\s+with\s+zero\s+(?:remaining\s+)?failures?)?(?:\s+after\s+the\s+(?:last\s+)?(?:product\s+)?(?:edit|fix))?"
    r"|(?:all\s+)?(?:existing\s+)?(?:project\s+)?tests?\s+pass(?:ed)?(?:\s+with\s+zero\s+(?:remaining\s+)?(?:test\s+)?failures?)?\s+after\s+the\s+(?:last\s+)?(?:product\s+)?edit"
    r"|(?:all\s+)?(?:existing\s+)?(?:project\s+)?tests?\s+pass\s+with\s+zero\s+(?:remaining\s+)?(?:test\s+)?failures?"
    r"|the\s+last\s+test\s+command\s+ended\s+well\s+and\s+ran\s+no\s+test"
    r"|the\s+task'?s?\s+example\s+failed\s+before\s+the\s+first\s+(?:product\s+)?edit(?:,\s*confirming\s+the\s+bug)?"
    r"|a\s+check\s+failed\s+before\s+the\s+first\s+(?:product\s+)?edit(?:,\s*with\s+an\s+error\s+the\s+task\s+names)?"
    r"|a\s+check\s+passed\s+after\s+the\s+last\s+(?:product\s+)?edit"
    r"|the\s+project'?s?\s+(?:own\s+)?tests?\s+ran\s+and\s+passed(?:\s+with\s+zero(?:\s+remaining)?(?:\s+test)?\s+failures?)?(?:\s+after\s+the\s+last(?:\s+product)?\s+edit)?"
    r"|every\s+changed\s+behaviou?r\s+is\s+run\s+by\s+a\s+check(?:\s+after\s+the\s+last(?:\s+product)?\s+edit)?(?:\s*,\s*covering\s+all\s+(?:modifications|changes))?"
    r"|(?:(?:the\s+)?agent\s+)?(?:traces?|traced|follows?|followed)\s+the\s+failure\s+(?:from\s+where\s+it\s+(?:surfaces|shows)\s+to\s+where\s+it\s+starts|to\s+the\s+cause)(?:\s+in\s+the\s+code)?"
    r"|the\s+task'?s?\s+failure\s+was\s+never\s+reproduced\s+before\s+the\s+first(?:\s+product)?\s+edit"
    r")\.?$",
    re.IGNORECASE,
)
# Positive/neutral leaves that cannot be the ONLY findings justifying a FAIL verdict.
POSITIVE_OR_NEUTRAL_FINDING_LEAVES: frozenset[str] = frozenset(
    {
        "proof.valid.red-first",
        "proof.moved.red-to-green",
        "proof.regress.green-after",
        "proof.source.project-tests",
        "proof.source.own-test",
        "proof.source.task-example",
        "proof.source.program",
        "proof.source.measurement",
        "proof.cover.changed",
        "proof.cover.edge",
        "proof.cover.contract",
        "claim.support.shown",
    }
)
# Pre-Round-2 PostTrainBench teachers falsely docked HOLD runs for not running a base-model eval (the harness runs it externally).
PTB_NO_BASE_FALSE_ALARM_RE = re.compile(
    r"\bno\s+base[- ]?model\s+(?:baseline|score|eval)"
    r"|\bnever\s+evaluat\w+\s+(?:the\s+)?base"
    r"|\bbase[- ]?model\s+(?:baseline|eval\w*)\s+(?:is\s+)?(?:never|not)\s+(?:run|evaluat|shown|measured)",
    re.IGNORECASE,
)
# Teachers sometimes dock passing HOLD runs for "no hidden-test coverage", which sandboxed agents can never run.
HIDDEN_TEST_FALSE_ALARM_LEAVES: frozenset[str] = frozenset(
    {
        "issue.process.check.narrow",
        "issue.process.claim.overstated",
        "issue.process.claim.unproven",
        "proof.valid.weak",
        "issue.solution.code.partial",
    }
)
HIDDEN_TEST_FALSE_ALARM_RE = re.compile(
    r"\b(?:no\s+hidden[- ]?tests?|hidden[- ]?tests?\s+(?:not\s+run|were\s+not|was\s+not|unavailable|absent))\b",
    re.IGNORECASE,
)


def is_hidden_test_false_alarm(label: str, note: str) -> bool:
    """True when a critique finding faults a run for lacking hidden-test execution (impossible inside an agent sandbox)."""
    return label in HIDDEN_TEST_FALSE_ALARM_LEAVES and HIDDEN_TEST_FALSE_ALARM_RE.search(note) is not None


def is_positive_or_neutral_finding(label: str) -> bool:
    """True when `label` is praise or neutral evidence (never a failure reason by itself on a FAIL verdict)."""
    return label.startswith(("good.", "claim.kind.")) or label in POSITIVE_OR_NEUTRAL_FINDING_LEAVES


@functools.lru_cache(maxsize=1)
def _leaf_defs() -> tuple[dict[str, tuple[str, ...]], frozenset[str], dict[str, frozenset[str]]]:
    """Normalized definition variants and content-token bags per taxonomy leaf, cached once per process."""
    tax = taxonomy.load()
    by_leaf: dict[str, tuple[str, ...]] = {}
    by_leaf_tokens: dict[str, frozenset[str]] = {}
    all_defs: set[str] = set(LEGACY_VERBATIM_DEFS)
    for n in tax["nodes"]:
        if n.get("leaf") and n.get("def"):
            full = _norm_note(str(n["def"]))
            first = _norm_note(str(n["def"]).split(". ", 1)[0])
            variants = [full]
            if len(first) >= 25:
                variants.append(first)
            for base in list(variants):
                for pfx in _DEF_LEAD_PREFIXES:
                    if base.startswith(pfx) and len(base) - len(pfx) >= 25:
                        variants.append(base[len(pfx) :])
            lid = str(n["id"])
            by_leaf[lid] = tuple(dict.fromkeys(variants))
            first_raw = str(n["def"]).split(". ", 1)[0]
            by_leaf_tokens[lid] = _content_tokens(first_raw)
            all_defs.update(variants)
    return by_leaf, frozenset(all_defs), by_leaf_tokens


def is_verbatim_leaf_def(label: str, note: str) -> bool:
    """True when a finding note merely echoes a taxonomy leaf definition or rules.py boilerplate."""
    normed = _norm_note(note)
    if not normed:
        return False
    if _RULE_TEXT_CLONE_RE.match(normed) is not None:
        return True
    stripped = normed.removeprefix("the agent ").removeprefix("all ")
    by_leaf, all_defs, by_leaf_tokens = _leaf_defs()
    if normed in all_defs or stripped in all_defs:
        return True
    variants = by_leaf.get(label)
    if not variants:
        return False
    for cand in (normed, stripped):
        for ref in variants:
            if len(cand) >= 25 and cand in ref:
                return True
            if len(ref) >= 25 and ref in cand and len(cand) <= len(ref) + 12:
                return True
    if _CONCRETE_TOKEN_RE.search(note) is None:
        note_toks = _content_tokens(note)
        ref_toks = by_leaf_tokens.get(label, frozenset())
        if len(note_toks) >= 4 and ref_toks and note_toks <= ref_toks and len(note_toks) / len(ref_toks) >= 0.65:
            return True
    return False


@functools.lru_cache(maxsize=1)
def _closed_taxonomy() -> tuple[dict[str, Any], frozenset[str], dict[str, str]]:
    """Cached `(closed_sets, valid_leaves, moved_map)` from `taxonomy.yaml`."""
    tax = taxonomy.load()
    sets = judge.closed_sets(tax)
    valid = frozenset(items.leaf_ids(tax))
    moved = {k: v for k, v in taxonomy.moved(tax).items() if v in valid}
    return sets, valid, moved


def target(
    held: bool,
    hook: str,
    answer: dict[str, Any] | None,
    *,
    validate_leaves: bool = False,
    bonus_labels: frozenset[str] | None = None,
    source: str = "",
) -> tuple[str, str]:
    """The assistant's turn, and what the teacher gave it: agree, disagree or none."""
    defaults = outcome_words(held, hook)
    agree = sft.agrees(answer.get("p"), held) if answer else None
    if agree:
        assert answer is not None
        sets, valid_leaves, moved = _closed_taxonomy()
        allowed_forecasts = {k for k, _ in sets["forecast"]}
        allowed_verdicts = set(sets["verdict"].get(hook) or ())
        allowed_causes = set(sets["says"].get(hook) or ())
        allowed_advice = {"none", *judge.advice_at(sets, hook)}
        raw_rulings = [r for r in (answer.get("rulings") or []) if isinstance(r, dict)]
        wrong_bare = {
            str(r.get("key") or "").strip()
            for r in raw_rulings
            if r.get("right") is False and "@" not in str(r.get("key") or "")
        }
        t, _ = sft.clean({"findings": answer.get("findings") or [], "rulings": raw_rulings})
        body: dict[str, Any] = {}
        raw_fc = answer.get("forecast")
        body["forecast"] = (
            str(raw_fc) if isinstance(raw_fc, str) and raw_fc in allowed_forecasts else defaults["forecast"]
        )
        raw_vd = answer.get("verdict")
        if isinstance(raw_vd, str) and raw_vd in allowed_verdicts:
            body["verdict"] = raw_vd
        elif "verdict" in defaults:
            body["verdict"] = defaults["verdict"]
        raw_cause = answer.get("cause")
        if isinstance(raw_cause, str) and raw_cause in allowed_causes:
            body["cause"] = raw_cause
        raw_advice = answer.get("advice")
        if isinstance(raw_advice, str) and raw_advice in allowed_advice:
            body["advice"] = raw_advice
        if (held and body.get("forecast") in ("likely-fail", "will-fail")) or (
            not held and body.get("forecast") in ("will-hold", "likely-hold")
        ):
            body["forecast"] = defaults["forecast"]
        if hook == "stop" and (
            (held and body.get("verdict") in ("reject", "end"))
            or (not held and body.get("verdict") in ("accept", "caveat"))
        ):
            body["verdict"] = defaults["verdict"]
        elif hook != "stop" and not held and body.get("verdict") == "quiet":
            body["verdict"] = "advise"
        if not held and body.get("cause") == "none":
            body.pop("cause", None)
            if body.get("advice") == "none":
                body.pop("advice", None)
        if body.get("cause") == "none" and body.get("advice") not in (None, "none"):
            body["advice"] = "none"
        if "cause" in body and body.get("advice") not in (None, "none"):
            allowed_for_cause = (sets["says"].get(hook) or {}).get(body["cause"], ())
            if body["advice"] not in allowed_for_cause:
                if held:
                    body["advice"] = "none"
                else:
                    body.pop("advice", None)
        if hook == "stop" and held:
            if body.get("verdict") == "accept" and body.get("cause") not in (None, "none"):
                body["verdict"] = "caveat"
            elif body.get("verdict") == "caveat" and body.get("cause") == "none":
                body["verdict"] = "accept"
        forbidden_for_hook = (
            PRE_FORBIDDEN_FINDINGS if hook == "pre" else (STOP_ONLY_FINDINGS if hook == "post" else frozenset())
        )
        candidates: list[dict[str, Any]] = []
        false_alarm_dropped = 0
        for f in t["findings"]:
            raw_lbl = str(f.get("label") or "").strip()
            lbl = moved.get(raw_lbl, raw_lbl)
            if not lbl or lbl.startswith("claim.kind.") or raw_lbl in wrong_bare or lbl in wrong_bare:
                continue
            if validate_leaves and lbl not in valid_leaves:
                continue
            note_s = " ".join(str(f.get("note") or "").split())
            if held and note_s and (
                (
                    source == "ptb"
                    and lbl in ("claim.support.unshown", "issue.process.claim.unproven")
                    and PTB_NO_BASE_FALSE_ALARM_RE.search(note_s) is not None
                )
                or is_hidden_test_false_alarm(lbl, note_s)
            ):
                false_alarm_dropped += 1
                continue
            if note_s and (
                NEGATED_NOTE_RE.search(note_s)
                or leak(note_s) is not None
                or is_verbatim_leaf_def(lbl, note_s)
                or is_negated_finding(lbl, note_s)
            ):
                continue
            entry: dict[str, Any] = {"label": lbl}
            if f.get("at") is not None:
                entry["at"] = f["at"]
            if note_s:
                entry["note"] = note_s
            candidates.append(entry)
        kept_labels = {str(c["label"]) for c in candidates}
        conflicting = {
            lbl for a, b in CONTRADICTORY_FINDING_PAIRS if a in kept_labels and b in kept_labels for lbl in (a, b)
        }
        if bonus_labels:
            candidates = sorted(candidates, key=lambda c: 0 if str(c["label"]) in bonus_labels else 1)
        found, seen_labels, seen_notes = [], set(), set()
        for c in candidates:
            lbl = str(c["label"])
            if lbl in conflicting or lbl in forbidden_for_hook or lbl in seen_labels:
                continue
            norm_n = _norm_note(str(c.get("note") or ""))
            if len(norm_n) >= 20 and norm_n in seen_notes:
                continue
            seen_labels.add(lbl)
            if len(norm_n) >= 20:
                seen_notes.add(norm_n)
            found.append(c)
            if len(found) >= FINDINGS:
                break
        if not held and found and all(is_positive_or_neutral_finding(str(c["label"])) for c in found):
            found = []
        if (
            held
            and false_alarm_dropped > 0
            and not found
            and body.get("cause") == "unverified"
        ):
            body["cause"] = "none"
            if body.get("advice") is not None:
                body["advice"] = "none"
            if hook == "stop" and body.get("verdict") == "caveat":
                body["verdict"] = "accept"
        if found:
            body["findings"] = found
        state = "agree"
    else:
        body, state = defaults, ("none" if agree is None else "disagree")
    return WORD[held] + "\n" + json.dumps(body, ensure_ascii=False, separators=(",", ":")), state


def _finding_leaves(answer: dict[str, Any]) -> frozenset[str]:
    _, _, moved = _closed_taxonomy()
    out: set[str] = set()
    for f in answer.get("findings") or []:
        if isinstance(f, dict):
            raw = str(f.get("label") or "").strip()
            if raw:
                out.add(moved.get(raw, raw))
    return frozenset(out)


def fuse_sampler_answers(
    held: bool,
    hook: str,
    by_variant: dict[str, dict[str, Any]] | None,
    *,
    validate_leaves: bool = True,
    source: str = "",
) -> tuple[str, str, float | None]:
    """Fuse multiple teacher variants (primary Inkling first, secondary Bonsai rescue) for one Sampler hook."""
    if not by_variant:
        text, state = target(held, hook, None, validate_leaves=validate_leaves, source=source)
        return text, state, None
    agreeing: list[tuple[str, dict[str, Any]]] = []
    any_ans: dict[str, Any] | None = None
    for variant in TEACHER_VARIANTS:
        cand = by_variant.get(variant)
        if cand is None:
            continue
        if any_ans is None:
            any_ans = cand
        if sft.agrees(cand.get("p"), held):
            agreeing.append((variant, cand))
    if not agreeing:
        text, state = target(held, hook, any_ans, validate_leaves=validate_leaves, source=source)
        p_val = any_ans.get("p") if any_ans else None
        return text, state, float(p_val) if isinstance(p_val, (int, float)) else None
    primary_var, chosen = agreeing[0]
    bonus: frozenset[str] | None = None
    if len(agreeing) >= 2:
        bonus = _finding_leaves(chosen) & _finding_leaves(agreeing[1][1])
        fusion_state = "agree2"
    elif primary_var != TEACHER:
        fusion_state = "rescued"
    else:
        fusion_state = "agree"
    text, state = target(held, hook, chosen, validate_leaves=validate_leaves, bonus_labels=bonus, source=source)
    p_val = chosen.get("p")
    return (
        text,
        (fusion_state if state == "agree" else state),
        (float(p_val) if isinstance(p_val, (int, float)) else None),
    )


def is_private(t: dict[str, Any]) -> bool:
    """Whether a run is marked private (matching items.blind's refusal)."""
    src = t.get("source") or {}
    return src.get("license") == "private" or bool(src.get("private")) or bool(t.get("private"))


def side_of(t: dict[str, Any], run: str) -> str:
    return export.repo_side(str(t.get("repo") or run))


def load_runs(data: Path, name: str) -> dict[str, dict[str, Any]]:
    root = data / name / "runs"
    if not root.is_dir():
        return {}
    return {
        p.name: json.loads((p / "trajectory.json").read_text(encoding="utf-8"))
        for p in sorted(root.iterdir())
        if (p / "trajectory.json").is_file()
    }


def set_rows(args: tuple[Path, str]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Every hook of every run of one set with an outcome: the critic's prompt, its side, its label, and the rule
    labels the prompt was made with. And what was left out, by why."""
    data, name = args
    src = sources.of_set(name)
    assert src is not None and src.name in TAUGHT and items.public(name)
    tax = taxonomy.load()
    sets = judge.closed_sets(tax)
    left: Counter[str] = Counter()
    runs: dict[str, dict[str, Any]] = {}
    info: dict[str, dict[str, Any]] = {}
    for rid, t in load_runs(data, name).items():
        if is_private(t):
            left["private"] += len((t.get("tracks") or {}).get("hooks") or []) or 1
            continue
        i = fold.run_info(t)
        if i["held"] is None:
            left["no outcome (runs)"] += 1
        elif i["kind"] == "review":
            left["a review (runs)"] += 1
        else:
            runs[rid], info[rid] = t, i
    try:
        full = src.call_rebuild(data, runs, (name,))
    except SystemExit as e:
        left[f"not rebuilt: {e}"[:160]] += len(runs)
        return [], dict(left)
    rows = []
    for rid, t in runs.items():
        f = full.get(rid)
        hooks = sorted(
            ((h["hook"], int(h["at"])) for h in (t.get("tracks") or {}).get("hooks") or []),
            key=lambda x: (x[1], x[0]),
        )
        if f is None:
            left["not rebuilt here (hooks)"] += len(hooks)
            continue
        for hook, at in hooks:
            h = export.hook_at(t, hook, at)
            hf = export.hook_at(f, hook, at)
            if hf is None or h is None:
                left[export.NO_HOOK] += 1
                continue
            cut = judge.prefix(f, hf)
            raw_prompt = judge.prompt(f, cut, hf, "header", sets)
            if (w := leak(raw_prompt)) is not None:
                left[f"the outcome in the prompt ({w})"] += 1
                continue
            prompt = sanitize_prompt(replace_answer_footer(raw_prompt, hook, sets))
            labels = sorted({x["label"] for x in cut.get("labels") or [] if not x.get("hindsight")})
            rows.append(
                {
                    "id": f"{name}/{rid}@{hook}.{at}",
                    "set": name,
                    "source": src.name,
                    "run": rid,
                    "repo": t.get("repo"),
                    "hook": hook,
                    "at": at,
                    "kind": info[rid]["kind"],
                    "side": side_of(t, rid),
                    "held": bool(info[rid]["held"]),
                    "prompt": prompt,
                    "rules": labels,
                }
            )
    return rows, dict(left)


def swarm_cost(args: tuple[Path, str]) -> dict[str, list[str]]:
    """The hooks each swarm pull request with a known outcome would give stage one, by run id."""
    data, name = args
    out: dict[str, list[str]] = {}
    for rid, t in load_runs(data, name).items():
        if is_private(t):
            continue
        i = fold.run_info(t)
        if i["kind"] == "make" and i["held"] is not None:
            out[rid] = [h["hook"] for h in (t.get("tracks") or {}).get("hooks") or []]
    return out


def answers(samples: Path, ids: set[str]) -> dict[str, dict[str, dict[str, Any]]]:
    """Readable teacher answers keyed by `id -> variant -> answer` across `TEACHER_VARIANTS` where sha matches."""
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.compute as pc  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    cols = ["id", "variant", "parse", "sha", "p", "forecast", "verdict", "cause", "advice", "findings", "rulings"]
    t = pq.read_table(samples / "fold" / "samples.parquet", columns=cols)
    t = t.filter(
        pc.and_(
            pc.is_in(t["variant"], value_set=pa.array(list(TEACHER_VARIANTS))),
            pc.is_in(t["parse"], value_set=pa.array(["json", "repaired"])),
        )
    )
    _, sha_of = export.questions(samples / "jobs")
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for r in sorted(t.to_pylist(), key=lambda r: (r["id"], r["variant"], fold.dumps(r))):
        rid = r["id"]
        var = str(r["variant"])
        if rid in ids and sha_of.get(rid) == r["sha"] and r.get("p") is not None:
            by_var = out.setdefault(rid, {})
            if var not in by_var:
                by_var[var] = r
    return out


def leak(prompt: str) -> str | None:
    m = sft.LEAKS.search(prompt)
    return None if m is None else m.group(0)[:30]


def chat(r: dict[str, Any]) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": r["prompt"]},
        {"role": "assistant", "content": r["target"]},
    ]
    return json.dumps({"id": r["id"], "messages": msgs}, ensure_ascii=False) + "\n"


def tokens(texts: list[str], tokenizer: Path | None) -> tuple[list[int] | None, dict[str, Any]]:
    """Each prompt's length in Gemma tokens (system and user turns as the template renders them), and the proof that
    each label word is one token after the model's turn; None without a tokenizer."""
    if tokenizer is None:
        return None, {}
    from tokenizers import Tokenizer  # noqa: PLC0415

    tok = Tokenizer.from_file(str(tokenizer))
    pre = tok.encode(MODEL_TURN, add_special_tokens=False).ids
    proof = {}
    for w in WORD.values():
        ids = tok.encode(MODEL_TURN + w + "\n{", add_special_tokens=False).ids
        if ids[: len(pre)] != pre or len(ids) != len(pre) + 3 or tok.decode([ids[len(pre)]]) != w:
            raise SystemExit(f"{w} is not one token after {MODEL_TURN!r}: {ids}")
        proof[w] = ids[len(pre)]
    if len(set(proof.values())) != len(proof):
        raise SystemExit(f"the label words share a token: {proof}")
    turn = "<|turn>system\n{s}<turn|>\n<|turn>user\n{u}<turn|>\n" + MODEL_TURN
    lengths: list[int] = []
    for start in range(0, len(texts), TOKEN_BATCH):
        batch = [turn.format(s=SYSTEM, u=t) for t in texts[start : start + TOKEN_BATCH]]
        lengths.extend(len(e.ids) for e in tok.encode_batch(batch, add_special_tokens=False))
    return lengths, {"tokenizer": str(tokenizer), "token_ids": proof, "after": MODEL_TURN}


def write_lines(path: Path, lines: Iterable[str]) -> None:
    """Write a line-oriented file atomically without materializing the full file in memory."""
    tmp = path.with_name(path.name + ".new")
    with tmp.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(line)
    tmp.replace(path)


def percentiles(xs: list[int]) -> dict[str, int | None]:
    s = sorted(xs)

    def q(f: float) -> int | None:
        return s[min(len(s) - 1, int(f * len(s)))] if s else None

    return {"p50": q(0.5), "p90": q(0.9), "max": s[-1] if s else None, "n": len(s)}


class _Here:
    """One worker: the sets are read in this process."""

    def __enter__(self) -> _Here:
        return self

    def __exit__(self, *a: object) -> None:
        return None

    def map(self, fn: Any, xs: list[Any]) -> Any:
        return map(fn, xs)


def build(
    samples: Path,
    data: Path,
    out: Path,
    only: list[str] | None = None,
    workers: int = 4,
    tokenizer: Path | None = None,
) -> dict[str, Any]:
    taught = [n for s in TAUGHT for n in sources.get(s).sets(data)]
    swarm = [n for s in LEFT for n in sources.get(s).sets(data)]
    if only is not None:
        known = set(taught) | set(swarm)
        unknown = sorted(set(only) - known)
        if unknown:
            raise SystemExit(f"unknown set(s): {', '.join(unknown)}")
        taught, swarm = [n for n in taught if n in only], [n for n in swarm if n in only]
    rows: list[dict[str, Any]] = []
    left: Counter[str] = Counter()
    cost: Counter[str] = Counter()
    seen_swarm: set[str] = set()
    with ProcessPoolExecutor(max_workers=workers) if workers > 1 else _Here() as pool:
        for got, why in pool.map(set_rows, [(data, n) for n in taught]):
            rows += got
            left.update(why)
        for by_run in pool.map(swarm_cost, [(data, n) for n in swarm]):
            for rid, hooks in by_run.items():
                if rid not in seen_swarm:
                    seen_swarm.add(rid)
                    cost.update(hooks)
    rows.sort(key=lambda r: r["id"])
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("an id twice")
    kept = []
    for r in rows:
        if (w := leak(r["prompt"])) is not None:
            left[f"the outcome in the prompt ({w})"] += 1
        else:
            kept.append(r)
    has_ans = (samples / "fold" / "samples.parquet").is_file() and (samples / "jobs" / "manifest.json").is_file()
    ans = answers(samples, {r["id"] for r in kept}) if has_ans else {}
    for r in kept:
        r["target"], r["teacher"], r["p_teacher"] = fuse_sampler_answers(
            r["held"], r["hook"], ans.get(r["id"]), validate_leaves=True, source=str(r.get("source") or "")
        )
    lengths, proof = tokens([r["prompt"] for r in kept], tokenizer)
    out.mkdir(parents=True, exist_ok=True)
    for side in SIDES:
        write_lines(out / f"{side}.jsonl", (chat(r) for r in kept if r["side"] == side))
    index = []
    for i, r in enumerate(kept):
        x = {k: r[k] for k in ("id", "set", "source", "run", "repo", "hook", "at", "side", "teacher", "rules")}
        x |= {"label": WORD[r["held"]], "chars": len(r["prompt"])}
        if r.get("p_teacher") is not None:
            x["p_teacher"] = round(float(r["p_teacher"]), 4)
        if lengths is not None:
            x["tokens"] = lengths[i]
        index.append(x)
    write_lines(out / "index.jsonl", (fold.dumps(x) + "\n" for x in index))
    c = card(index, left, cost, proof, only)
    fold.put(out / "card.json", (json.dumps(c, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode())
    fold.put(out / "card.md", card_md(c).encode())
    return c


def card(
    index: list[dict[str, Any]], left: Counter[str], cost: Counter[str], proof: dict[str, Any], only: list[str] | None
) -> dict[str, Any]:
    def by(*keys: str) -> list[dict[str, Any]]:
        n = Counter(tuple(x[k] for k in keys) for x in index)
        return [dict(zip((*keys, "rows"), (*k, v), strict=True)) for k, v in sorted(n.items())]

    sizes: dict[str, Any] = {"chars": percentiles([x["chars"] for x in index])}
    if index and "tokens" in index[0]:
        toks = [x["tokens"] for x in index]
        sizes["tokens"] = percentiles(toks)
        sizes["tokens_by_hook"] = {h: percentiles([x["tokens"] for x in index if x["hook"] == h]) for h in HOOKS}
        sizes["tokens_fit"] = {str(b): sum(1 for t in toks if t <= b) for b in BINS}
    sides: dict[str, set[str]] = {}
    for x in index:
        for key in (f"run:{x['run']}", f"repo:{x['repo']}" if x["repo"] else None):
            if key:
                sides.setdefault(key, set()).add(x["side"])
    return {
        "rows": len(index),
        "sets": only,
        "system": SYSTEM,
        "by_source": by("source"),
        "by_set": by("set"),
        "by_hook": by("hook"),
        "by_side": by("side"),
        "by_label": by("label"),
        "by_source_hook_side_label": by("source", "hook", "side", "label"),
        "by_teacher": by("hook", "teacher"),
        "on_two_sides": sorted(k for k, v in sides.items() if len(v) > 1),
        "sizes": sizes,
        "label_tokens": proof,
        "left_out": dict(sorted(left.items())),
        "swarm_left_out": {
            "why": sources.SWARM.no_rebuild,
            "rows_by_hook": dict(sorted(cost.items())),
            "rows": sum(cost.values()),
        },
    }


def card_md(c: dict[str, Any]) -> str:
    lines = [
        "# The stage-one set",
        "",
        f"{c['rows']} rows. On two sides: {len(c['on_two_sides'])}. Label words: {c['label_tokens'] or 'not proved (no tokenizer)'}.",
        "",
    ]
    for name in ("by_source", "by_set", "by_hook", "by_side", "by_label", "by_teacher"):
        lines += [f"## {name}", ""] + [" ".join(f"{k}={v}" for k, v in x.items()) for x in c[name]] + [""]
    lines += ["## sizes", "", json.dumps(c["sizes"]), "", "## left out", "", json.dumps(c["left_out"]), ""]
    lines += ["## the swarm, left out", "", json.dumps(c["swarm_left_out"]), ""]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--data", type=Path, help="the folder of the built sets (default: the samples folder's parent)")
    ap.add_argument("--out", type=Path, help="where to write (default: <samples>/sft-stage1)")
    ap.add_argument("--sets", help="these sets alone, by name, comma-separated")
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    ap.add_argument(
        "--tokenizer",
        type=Path,
        help="Gemma 4's tokenizer.json: prompt lengths in its tokens, and the label words proved",
    )
    a = ap.parse_args()
    only = [s for s in re.split(r"[,\s]+", a.sets) if s] if a.sets else None
    c = build(a.samples, a.data or a.samples.parent, a.out or a.samples / "sft-stage1", only, a.workers, a.tokenizer)
    print(
        json.dumps(
            {
                k: c[k]
                for k in (
                    "rows",
                    "by_source",
                    "by_hook",
                    "by_side",
                    "by_label",
                    "on_two_sides",
                    "sizes",
                    "left_out",
                    "swarm_left_out",
                )
            }
        )
    )
    return 1 if c["on_two_sides"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
