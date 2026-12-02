---
id: results/store
spec: Every result is stored through `fsla_devtools.results` at the label of the target that produced it, and nothing is written on a box.
applies-to:
  - "fsla_bench/results.py"
  - "measure/**"
  - "mqar/**"
guide: docs/guides/local-runs.md
---
## What

Every result is stored through `fsla_devtools.results` (fsla-devtools' store), in the data repository fsla-results (the
checkout the dev config's `store.root` names), at the label of the target that produced it: each grid's rows at its
store target's (`@fsla_bench//mqar:<config>`, `<config>.<tier>`, `<config>.<arch>...`: `fsla_bench/results.py`), one
sample a row whose semantics are its file and the digests of what produced it (the bench's package and specs, the
candidate's tree), stored once for that code; and the measurement suite at each storing target's own label
(`@fsla_bench//measure:session_<group>_<arms>`, `memory_<group>`, `store_diff_<surface>`). Failures are
samples too. The readers (`fsla_bench.mqar.analysis.graph`, the seed confirmation's winners) take every label of one
config, the newest ok row per run id. Nothing is written on a box: a row reaches this machine as a build output, and
the store target's run writes it.

## Why

Blake (2026-11-22): "i think thats a smart way to use fsla results, keeping packages generic when they should be and fsla bench handles that results recording durably for our own usage".
