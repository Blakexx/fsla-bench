"""THE BENCH'S MQAR RECORDS: every cell's row, stored through `fsla_devtools.results` by its grid's store target
(`mqar/grids.bzl`'s `results_store`, at `@fsla_bench//mqar:<grid>[.<tier>]`): one sample a row, whose semantics are the
row's file and the digests of what produced it (the bench's package and specs, the fsla bundle's tree), so a cell is
stored once for the code that trained it and again when that code moves. A reading (`rows`) takes one bench config's
successful samples at every one of its labels (its tiers', its other architectures'), the newest ok row per run id.
"""
from __future__ import annotations

from pathlib import Path

from fsla_devtools.results import outputs

#: the MQAR grids' store targets' package
MQAR = "@fsla_bench//mqar:"


def grid_of(label: str) -> str:
    """The config a grid store's label names (`@fsla_bench//mqar:graph_grid.sm_90a.decoupling` -> graph_grid)."""
    return label.removeprefix(MQAR).split(".", 1)[0]


def rows(bench: str, config: str | None = None, root: Path | str | None = None) -> list[dict]:
    """Every completed cell of the MQAR `config` (every config when None): the newest ok row per run id, each naming its
    `run_id` (a refused cell's row is stored, and read by its record, not here). `bench` is "mqar", the one bench the
    graph trains."""
    if bench != "mqar":
        raise ValueError(f"no bench {bench!r}: the grids are MQAR's")
    found = []
    for sample, row in outputs(MQAR, root):
        if config is None or grid_of(sample["label"]) == config:
            found.append((sample["utc"], sample["run"], row))
    newest = {}
    for _utc, _run, row in sorted(found, key=lambda f: (f[0], f[1])):
        if row.get("ok") and row.get("run_id"):
            newest[row["run_id"]] = row
    return list(newest.values())


__all__ = ["MQAR", "grid_of", "rows"]
