"""THE CELL MANIFESTS: each spec's cells as the graph declares them, `experiments/<config>.cells.json`, written here and
held to the spec by the gate (`//:mqar_cells_test`). Bazel declares a target a cell before analysis, and the spec's
expansion (`build_configs`) builds zoology's configs over fsla's arms, which no repository rule can run; so the
expansion is written once, reviewed with the spec, and read by the `mqar_cells` extension (`bazel/private/mqar_cells.bzl`).

    bazel run //:mqar_cells -- write canonical [law_grid ...]   # (re)write the manifests of these specs
    bazel run //:mqar_cells -- write seed_confirm --base canonical --seeds 2024,777   # the stored winners, at more seeds
    bazel run //:mqar_cells -- check                           # every manifest is its spec's (the gate's `//:mqar_cells_test`)

A manifest names the spec, its graph settings (the `graph:` block: `archs`, the first the unsuffixed targets', the
others' `<config>.<arch>`; `exclusive`, the chunks' `gpu_exclusive`; `chunk_minutes`, a chunk's intended length, 45 by
default -- the training chain's rule, 30 to 60 min so a restart costs 1-2 % -- and `epoch_seconds`, an epoch's expected
seconds, else `epoch_estimate`'s), and each cell: its run_id, the first tier holding it, its epochs E, its epochs a chunk
e (`train.chunk_epochs`, else as many as fill `chunk_minutes`) and chunks K = ceil(E / e), its epoch's expected seconds,
and each chunk's timeout (`TIMEOUT_FACTOR` times the chunk's expected length, at least `TIMEOUT_FLOOR_S`): a real
timeout, which the action states and the router places it by. A tier the code cannot expand (an arm fsla no longer
spells) is `refused`, with fsla's error, and declares no cell: a grid degrades by its tiers, and the manifest says why. A
seed confirmation's (no spec of its own) names its base spec and, per cell, the winner it confirms and the seed: the
winners are read from the store when it is written (`fsla_bench.mqar.winners`), so the confirmed set is a reviewed file.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from fsla_bench.mqar.build_configs import EXPERIMENTS, build_configs, confirm, load_spec, spec_cells, spec_path

#: a spec's graph settings, when its `graph:` block leaves them out
DEFAULTS = {"archs": ["sm_90a"], "exclusive": False, "chunk_minutes": 45, "epoch_seconds": None}
#: a chunk's timeout: this many times its expected length, and never under the floor (a cell's set-up and data)
TIMEOUT_FACTOR = 2.0
TIMEOUT_FLOOR_S = 600
#: THE EPOCH ESTIMATE where a spec states none: seconds an optimizer step takes at L = 128, measured on the desk's card
#: (RTX 3080 Ti) on fsla's standalone engine, 2026-08-15 (7.7-8.2 ms at L = 64, 18.0-20.8 ms at L = 256), linear in L
SEC_PER_STEP_L128 = 0.0115
GRAPH_KEYS = frozenset(DEFAULTS)
#: the seed confirmation's manifest
SEED_CONFIRM = "seed_confirm"


def manifest_path(config: str) -> Path:
    return Path(EXPERIMENTS) / f"{config}.cells.json"


def graph_settings(spec: dict) -> dict:
    block = spec.get("graph") or {}
    unknown = sorted(set(block) - GRAPH_KEYS)
    if unknown:
        raise ValueError(f"spec {spec.get('project_name')!r}: its graph block names {unknown}; it holds {sorted(GRAPH_KEYS)}")
    return {**DEFAULTS, **block}


def epoch_estimate(cfg) -> float:
    """An epoch's expected seconds: its optimizer steps at `SEC_PER_STEP_L128`, scaled linearly in the train length."""
    batch = cfg.data.batch_size[0] if isinstance(cfg.data.batch_size, (list, tuple)) else cfg.data.batch_size
    steps = math.ceil(sum(c.num_examples for c in cfg.data.train_configs) / batch)
    return steps * SEC_PER_STEP_L128 * max(c.input_seq_len for c in cfg.data.train_configs) / 128.0


def _plan(cfg, per: int | None, graph: dict) -> dict:
    """A cell's chunks: `per` epochs each where the spec says, else as many as fill `chunk_minutes`; each chunk's
    timeout from its expected length."""
    epochs = cfg.max_epochs
    seconds = graph["epoch_seconds"] or epoch_estimate(cfg)
    per = min(per or max(1, int(graph["chunk_minutes"] * 60 // seconds)), epochs)
    return {"epochs": epochs, "chunk_epochs": per, "chunks": math.ceil(epochs / per),
            "epoch_seconds": round(seconds, 3), "timeout_s": max(TIMEOUT_FLOOR_S, math.ceil(TIMEOUT_FACTOR * per * seconds))}


def expand(config: str) -> dict:
    """A spec's manifest, from the spec."""
    spec = load_spec(spec_path(config))
    per, graph = spec["train"].get("chunk_epochs"), graph_settings(spec)
    found, tiers, refused = {}, {}, {}
    for tier in spec["tiers"]:
        try:
            configs, _envs = build_configs(spec, [tier])
        except Exception as ex:  # noqa: BLE001 -- a tier the code cannot expand is named, with why, and has no cell
            refused[tier] = f"{type(ex).__name__}: {ex}"
            tiers[tier] = []
            continue
        tiers[tier] = [c.run_id for c in configs]
        for c in configs:
            found.setdefault(c.run_id, {"tier": tier, **_plan(c, per, graph)})
    return {"config": config, "spec": config, "graph": graph, "tiers": tiers, "cells": found, "refused": refused}


def expand_confirmation(base: str, seeds: list[int], winners: set[str]) -> dict:
    """The seed confirmation's manifest: each winner of `base`'s cells at each of `seeds`."""
    spec = load_spec(spec_path(base))
    per, graph = spec["train"].get("chunk_epochs"), graph_settings(spec)
    tier_of, by_id = {}, {}
    for tier in spec["tiers"]:
        for c in build_configs(spec, [tier])[0]:
            tier_of.setdefault(c.run_id, tier)
            by_id.setdefault(c.run_id, c)
    missing = sorted(winners - set(by_id))
    if missing:
        raise ValueError(f"winners {missing[:3]} are no cells of {base!r}")
    found = {}
    for rid in sorted(winners):
        for seed in seeds:
            c = confirm(by_id[rid], seed)
            found[c.run_id] = {"tier": tier_of[rid], "base": rid, "seed": seed, **_plan(c, per, graph)}
    return {"config": SEED_CONFIRM, "spec": base, "graph": graph, "tiers": {"all": sorted(found)},
            "cells": found}


def write(manifest: dict) -> Path:
    path = manifest_path(manifest["config"])
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return path


def check() -> list[str]:
    """Every spec has a manifest equal to its expansion, and every seed confirmation's cell is its base's winner at its
    seed; the problems found."""
    problems = []
    specs = sorted(p.stem for p in Path(EXPERIMENTS).glob("*.yaml"))
    for config in specs:
        path = manifest_path(config)
        if not path.exists():
            problems.append(f"{config}: no manifest; `bazel run //:mqar_cells -- write {config}`")
        elif json.loads(path.read_text()) != expand(config):
            problems.append(f"{config}: its manifest is not its spec's expansion; `bazel run //:mqar_cells -- write {config}`")
    confirmation = manifest_path(SEED_CONFIRM)
    if confirmation.exists():
        held = json.loads(confirmation.read_text())
        want = expand_confirmation(held["spec"], sorted({c["seed"] for c in held["cells"].values()}),
                                   {c["base"] for c in held["cells"].values()})
        if held != want:
            problems.append(f"{SEED_CONFIRM}: its manifest is not its winners at its seeds; rewrite it")
    for path in Path(EXPERIMENTS).glob("*.cells.json"):
        name = path.name.removesuffix(".cells.json")
        if name not in specs and name != SEED_CONFIRM:
            problems.append(f"{path.name}: no spec of that name")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m fsla_bench.mqar.cells", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    w = sub.add_parser("write")
    w.add_argument("configs", nargs="+")
    w.add_argument("--base", help="seed_confirm: the spec whose stored winners it confirms")
    w.add_argument("--seeds", default="2024,777", help="seed_confirm: the seeds, a comma list")
    sub.add_parser("check")
    a = ap.parse_args(argv)
    if a.what == "check":
        problems = check()
        for p in problems:
            print(p, file=sys.stderr)
        print("cells: " + ("FAIL" if problems else "every manifest is its spec's"))
        return 1 if problems else 0
    for config in a.configs:
        if config == SEED_CONFIRM:
            if not a.base:
                ap.error("seed_confirm names its --base spec")
            from fsla_bench.mqar.winners import pick_winners

            base_ids = {c.run_id for c in spec_cells(a.base)[0]}
            manifest = expand_confirmation(a.base, [int(s) for s in a.seeds.split(",") if s], pick_winners(base_ids))
        else:
            manifest = expand(config)
        print(f"{write(manifest)}: {len(manifest['cells'])} cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())
