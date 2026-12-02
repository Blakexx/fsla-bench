---
id: arms/fsla-arms
spec: A wiring is one routing level per entry and a cell is a wiring at a state count, built one way and read back off the layer.
applies-to:
  - "fsla_bench/models/fsla.py"
---
## What

A **wiring** is one routing level per entry, outermost first, each a write activation and a read entry of fsla's own
objects (`fsla.softmax()`, `fsla.entmax(alpha)`, or `fsla.tied()` where the read is the write side's routing on that
level). A **cell** is a wiring at a state count N per head: every level's width (the uniform factorization b**D = N
unless widths are given) and the route projection's `bias`, declared as one `fsla.Routing` with one read head, the
routing fsla's v1 layer takes (`fsla.FSLA(routing, hidden_size=, num_heads=, d_v=, layer_idx=)`). The canonical MQAR
slate is `fsla-arm1-densread-sparsewrite`, `fsla-arm3-levelsplit` and the one-level control `fsla-d1-dense`; the
variants are `fsla-arm3-levelsplit-a2w`, `fsla-d1-dense-tied` and `fsla-hybrid-tiedtop`.

Every bench builds a cell one way: `mixer_config` for zoology, or `layer` for a bare fla layer, both passing the
routing as its JSON (`fla.layers.fsla.encode`). It reads a built cell's state back off the layer (`state_floats`),
never from a formula. Whatever fsla refuses, every build refuses with fsla's own error: a cell fsla refuses is an `ok: false` row.

## Why

No why is stated beyond the what.
