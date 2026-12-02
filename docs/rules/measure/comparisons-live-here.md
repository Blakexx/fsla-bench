---
id: measure/comparisons-live-here
rule: A comparison against another system (FlashAttention, SDPA) is an entry of this repository's measurement suite, on the same cells as fsla's.
applies-to:
  - "measure/**"
  - "fsla_bench/measure/**"
enforced-by: review: whether a baseline sits outside this repository is not visible in this repository's tree
---
fsla's own repository holds the kernel's own rows; the bench measures fsla against the baselines on the same central cells,
so fsla takes no dependency on another attention library. The attention reference is `fsla_bench/measure/attention.py`.

## Good

```
`flash_<cell>`, an entry of the bench's own bundle, timed beside fsla's entries in one session
```

## Bad

```
a FlashAttention row stored by fsla's own lab
```
