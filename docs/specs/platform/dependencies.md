---
id: platform/dependencies
spec: fsla-bench is a library consumer: it builds FSLA through fla, never reaches into fsla's kernels, and reads fsla only as a bundle.
applies-to:
  - "MODULE.bazel"
  - "fsla_bench/models/fsla.py"
  - "fsla_bench/results.py"
---
## What

FSLA's benchmarks and its measurement suite, as Bazel targets. The benchmark (MQAR recall) is a declarative spec whose
cells train as graph actions: each a chain of chunk actions routed by the GPU its spec needs -- this machine's card, or a
rented one through fsla-devtools' router and its providers -- and stored on this machine. The measurement suite times
two fsla commits against each other and the attention reference, and diffs their surfaces. Every result goes through
fsla-devtools' store, `fsla_devtools.results`.

fsla-bench is a library consumer like any other. It builds FSLA only through fla (our fork of it), whose FSLA layer and HF model
are a thin wrapper over fsla. It never reaches into fsla's kernels:

```
fsla-bench ──▶ fla           the fork's fsla branch: the FSLA layer and HF model (over fsla), and the baseline layers
           ──▶ zoology       MQAR's model and baselines (the fork's fsla-pins); its FSLAMixer wraps fla's FSLA
           ──▶ chromatic-recall  the recall tasks (presence, graph, cue consistency) and the trainer MQAR runs through
           ──▶ fsla-devtools the graph's rules, the router and the GPU providers, and the result store's code
                             (`fsla_devtools.results`), writing into fsla-results, the data
           ──▶ fsla          as a bundle (`@candidate`), the fsla checkout a command names, built by its own pins
```

## Why

Blake (2026-11-22): "keeping packages generic when they should be and fsla bench handles that results recording durably for our own usage".
