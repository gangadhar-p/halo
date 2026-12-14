"""The sources of runs the sampler asks about, each one thing: its name, its series' letter, its sets' names, how its
sets are listed, how the next batch is built, and how one of its runs is rebuilt whole for the training files.

    swarm  the public swarm of agents (pybot.py): sets pybot, pybot-wide (built by hand), pybot-wNN; series wNN
    swe    nvidia/Open-SWE-Traces (swe.py): sets trajectories (by hand), swe-sNN; series sNN
    ptb    aisa-group/PostTrainBench-Trajectories (ptb.py): sets ptb-pNN; series pNN
    shelf  shelf agent-trace datasets (shelf_traces.py): sets shelf-aNN; series aNN

feed.py, items.py, export.py, room.py and babysit.py ask this module and name no source of their own. A new source
is one `Source` here (or `register` in a test): its batches are built, asked, exported and moved to the bucket as
every other source's are.

A callable may be given as "module:function": it is imported when first called, so that this module stays light
(babysit.py and items.py read it) and no import goes in a circle (ptb.py imports room.py, which reads this).
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _late(ref: Any) -> Callable[..., Any]:
    if not isinstance(ref, str):
        return ref
    mod, fn = ref.split(":")
    return lambda *a, **k: getattr(importlib.import_module(mod), fn)(*a, **k)


@dataclass(frozen=True)
class Source:
    """One source of runs.

    name      what feed.py --source says
    letter    the first letter of its series: w02, s01, p01
    prefix    its batches' set names before the number: pybot-w, swe-s, ptb-p
    draw      the next batch: draw(data, take, dry, state, get, pull) -> (exit code or None, what was done); None
              when a set and its series were built (the dict names them: "set", "series")
    first     the sets built by hand before feed.py, oldest first: public, and never moved to the bucket
    start     the number the first batch takes (the swarm's wide sample was its first batch: it counts from 2)
    before    what is checked before any batch of the source is built or finished: before(data) -> dict; its keys
              without a leading _ go in feed.py's report, and the whole dict reaches draw as `state`
    rebuild   the runs as the critic reads them, rebuilt whole from the source: rebuild(data, stored, sets) ->
              {run id: trajectory}, for the stored runs it knows (export.py; the stored run is slimmed for the page)
    no_rebuild  why a run of a source without `rebuild` has no critic prompt
    split_sides  a run's side is its set's split.json (by author); else by a hash of its repo (export.repo_side)
    repo      the training row names the run's repo
    delivery  the outcome's delivery fields a training row of a made change carries
    shards    the folder under <data>/sets of the files a batch was built from, named by its shard.json, which
              leave with the batch (room.py); None when none leave
    """

    name: str
    letter: str
    prefix: str
    draw: Any
    first: tuple[str, ...] = ()
    start: int = 1
    before: Any = None
    rebuild: Any = None
    no_rebuild: str = "the run's source is not on this machine"
    split_sides: bool = False
    repo: bool = True
    delivery: tuple[str, ...] = ()
    shards: str | None = None
    pattern: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "pattern", re.compile(re.escape(self.prefix) + r"(\d{2,})"))

    def made(self, data: Path) -> list[str]:
        """The batches feed.py built of this source, by their number."""
        return sorted(p.name for p in data.iterdir() if p.is_dir() and self.pattern.fullmatch(p.name))

    def sets(self, data: Path) -> list[str]:
        """Every set of the source that is built, the oldest first."""
        return [n for n in self.first if (data / n).is_dir()] + self.made(data)

    def next_batch(self, data: Path) -> tuple[str, str, int]:
        """The next batch's set, its series and its number."""
        n = max([self.start - 1, *(int(m.group(1)) for p in data.iterdir() if (m := self.pattern.fullmatch(p.name)))]) + 1
        return f"{self.prefix}{n:02d}", f"{self.letter}{n:02d}", n

    def series_of(self, name: str) -> str | None:
        m = self.pattern.fullmatch(name)
        return f"{self.letter}{m.group(1)}" if m else None

    def set_of(self, series: str) -> str:
        return self.prefix + series[len(self.letter) :]

    def owns(self, name: str) -> bool:
        """Whether a set is this source's: one built by hand or one of its batches."""
        return name in self.first or bool(self.pattern.fullmatch(name))

    def call_draw(self, *a: Any, **k: Any) -> Any:
        return _late(self.draw)(*a, **k)

    def call_before(self, data: Path) -> dict[str, Any]:
        return _late(self.before)(data) if self.before else {}

    def call_rebuild(self, data: Path, stored: dict[str, dict[str, Any]], sets: tuple[str, ...]) -> dict[str, dict[str, Any]]:
        return _late(self.rebuild)(data, stored, sets) if self.rebuild else {}


SWARM = Source(
    name="swarm",
    letter="w",
    prefix="pybot-w",
    draw="feed:draw_swarm",
    first=("pybot", "pybot-wide"),
    start=2,
    before="feed:swarm_before",
    no_rebuild=(
        "a swarm episode: its stored run is slimmed for the page and a prompt made from it says no check ran where checks"
        " ran; it is not yet rebuilt from its traces"
    ),
    split_sides=True,
    repo=False,
    delivery=("first_approve", "first_changes"),
)
SWE = Source(
    name="swe",
    letter="s",
    prefix="swe-s",
    draw="feed:draw_swe",
    first=("trajectories",),
    rebuild="swe:rebuild",
    no_rebuild="the public run's source shard is not on this machine",
    shards="open-swe-traces",
)
PTB = Source(
    name="ptb",
    letter="p",
    prefix="ptb-p",
    draw="feed:draw_ptb",
    rebuild="ptb:rebuild",
    no_rebuild="the post-training run's trace is not on this machine",
)
SHELF = Source(
    name="shelf",
    letter="a",
    prefix="shelf-a",
    draw="feed:draw_shelf",
    rebuild="shelf_traces:rebuild",
    no_rebuild="the shelf agent-trace shard is not on this machine",
    shards="shelf-traces",
)

REGISTRY: dict[str, Source] = {s.name: s for s in (SWARM, SWE, PTB, SHELF)}


def register(src: Source) -> Source:
    """A source more. Its letter and its prefix are its own: no series or set can be two sources'."""
    for other in REGISTRY.values():
        if other.name != src.name and (other.letter == src.letter or other.prefix == src.prefix):
            raise ValueError(f"{src.name} takes {other.name}'s letter or prefix")
    REGISTRY[src.name] = src
    return src


def names() -> tuple[str, ...]:
    return tuple(REGISTRY)


def get(name: str) -> Source:
    if name not in REGISTRY:
        raise KeyError(f"no source named {name!r} (the sources: {', '.join(REGISTRY)})")
    return REGISTRY[name]


def of_set(name: str) -> Source | None:
    """The source a set is of, by its name."""
    return next((s for s in REGISTRY.values() if s.owns(name)), None)


def of_series(series: str) -> Source | None:
    """The source of a series feed.py made (w02, s01, p01, …); None for any other series (wide, the first ones)."""
    return next(
        (s for s in REGISTRY.values() if series.startswith(s.letter) and len(series) >= len(s.letter) + 2 and series[len(s.letter) :].isdigit()),
        None,
    )


def is_batch(name: str) -> bool:
    """Whether a set is a batch feed.py built (pybot-wNN, swe-sNN, ptb-pNN, …)."""
    return any(s.pattern.fullmatch(name) for s in REGISTRY.values())


class _Fed:
    """A series feed.py made, as a pattern is asked: FED.fullmatch("w02")."""

    def fullmatch(self, series: str) -> bool:
        return of_series(series) is not None


FED = _Fed()
