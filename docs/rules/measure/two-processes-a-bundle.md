---
id: measure/two-processes-a-bundle
rule: Every comparison session runs each entry in two processes of its bundle, and the verdict refuses a difference between bundles no larger than the spread across them.
applies-to:
  - "measure/**"
  - "fsla_bench/measure/**"
enforced-by: //tests/measure:test_sessions (tests.measure.test_sessions holds every session the gate builds at two processes a bundle)
guide: docs/guides/testing.md
---
A process of a bundle can run its entries apart from another process of the same bundle, which a comparison would read as
a difference between the two codes. The session's `processes_per_bundle` is `PROCESSES` (2): the record holds each member's
pooled time and its spread across processes, and `within_spread` refuses a verdict smaller than that spread.

## Good

```
processes_per_bundle = PROCESSES
```

## Bad

```
processes_per_bundle = 1 on a session that compares two bundles
```
