---
id: measure/card-clocks
rule: A comparison session runs at the card's own clocks and records them; a locked clock is for isolation work, never for a claim about real-world performance.
applies-to:
  - "measure/**"
  - "fsla_bench/measure/**"
enforced-by: review: whether a session claims a real-world number from a locked clock is a reading, not a pattern
---
Two builds are compared in one interleaved session with each member's clock recorded. A session takes no clock lock; a
number measured under one attributes or targets a unit and is never reported as a real-world number.

## Good

```
a session whose needs are `sm_90a` and `gpu_exclusive`, no clock lock, the clocks it ran at in its record
```

## Bad

```
a session that locks the clock and reports its time as how the kernel performs
```
