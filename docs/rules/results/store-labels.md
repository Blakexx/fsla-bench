---
id: results/store-labels
rule: Every result is stored through `fsla_devtools.results` at the label of the target that produced it, and a session's or memory pass's label is one the store takes.
applies-to:
  - "fsla_bench/results.py"
  - "measure/**"
  - "mqar/**"
enforced-by: //tests/results:test_records (the records' readers and writers on a temporary store) and //tests/measure:test_sessions (every session's and memory pass's label held to the store's form)
guide: docs/guides/testing.md
---
A grid's rows are at its store target's label, a session at `session_<group>_<arms>`, a memory pass at `memory_<group>`,
a cross-commit verdict at `store_diff_<surface>`. Nothing is written on a box: a row reaches this machine as a build output
and the store target's run writes it.

## Good

```
@fsla_bench//measure:session_<group>_<arms>
```

## Bad

```
a result file written by hand into the data repository, or on a rented box
```
