# fsla-bench

FSLA's benchmarks and its measurement suite, as Bazel targets. The benchmark (MQAR recall) is a declarative spec whose
cells train as graph actions: each a chain of chunk actions routed by the GPU its spec needs -- this machine's card, or a
rented one through fsla-devtools' router and its providers -- and stored on this machine. The measurement suite times
two fsla commits against each other and the attention reference, and diffs their surfaces. Every result goes through
fsla-devtools' store, `fsla_devtools.results`.

The documents are in [docs/](docs/README.md): guides (how to do a thing), specs (what something is, and why) and rules (what every
change must do).

## Layout

```
fsla_bench/
  models/fsla.py        the FSLA arms: wirings and cells, built through fla; state read off the layer
  mqar/                 build_configs.py (a spec's cells), cells.py (the cell manifests), chunk.py (a cell's chunk and
                        row), smoke.py, realized_state.py, winners.py, analysis/graph.py, experiments/*.yaml and their
                        *.cells.json
  measure/              the measurement suite's groups and attention reference (docs/specs/measure/sessions.md)
mqar/                   the grids' targets: every cell's chain of chunk actions, its row, each grid's store (grids.bzl)
measure/                the measurement suite's targets: sessions, memory passes and diffs over the bundles
tests/<area>/           one directory per area above
```

## Publishing

This repository is developed in public, with its whole history. The
commit and push hooks run fsla-devtools' tripwire over what a change adds, under `.github/declarations.json`.
