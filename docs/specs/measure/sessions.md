---
id: measure/sessions
spec: Two fsla bundles and the attention reference are timed in one interleaved session at the card's own clocks, each entry in two processes of its bundle, and every result is stored.
applies-to:
  - "fsla_bench/measure/**"
  - "measure/**"
guide: docs/guides/local-runs.md
---
## What

The local measurement tier of fsla-bench. Its targets are `measure/` at the repository's root, over fsla-devtools'
measurement rules (`bazel/defs.bzl`): every session is fsla-devtools' session program (`fsla_devtools.timing`), and
every input is a central cell (`fsla_devtools.cells`). This package holds the groups (`groups.py`) and the attention
reference (`attention.py`); it defines no measurement of fsla's.

    bazel build //measure:session_<group>_<arms> --repo_env=FSLA_CANDIDATE=<fsla checkout> # one session, stored
    bazel build //measure:memory_<group> --repo_env=FSLA_CANDIDATE=<fsla checkout>         # each member alone
    bazel test //measure:diffs --repo_env=FSLA_CANDIDATE=<fsla checkout>                   # the verdicts across commits
    bazel query //measure:all --repo_env=FSLA_CANDIDATE=<fsla checkout>                    # every target

### The bundles

A timing compares only inside the session that interleaved it, so the two commits are entries of ONE run.
`MODULE.bazel` names two BUNDLES (fsla-devtools' `bundle` tag): `candidate`, the fsla checkout a run names
(`--repo_env=FSLA_CANDIDATE=PATH`: a module names no machine path), built in place with the machine's fsla-devtools, and
`reference`, a commit of fsla, checked out under the machine's store and built by its own pins; moving it is moving a
pin. Each fetch builds what the commit's `//measure:all` holds of timing entries, its clock reader and its diff sides,
and copies it into the repository: `@reference//:produce_<cell>` is fsla's entry of that commit, its bundle (its
Python, its library, its build record) the commit's own. A record names each member by that label, its bundle's digest
and its stamped commit. A commit older than fsla-devtools' `timing_entry` rule is no bundle.

`attention.py` is fsla-bench's own entry: `flash`, causal attention through torch's forced flash backend, a timing entry
on every QKV cell a group names (`flash_<cell>`, and each of a group's own arms, `flash@T=4096_<cell>`), in the bench's
bundle (`//measure:bundle`). On a rented card it is timed as every entry is: in a device session (below).

### Groups and sessions (`groups.py`, `measure/sessions.bzl`)

A GROUP is a selection of central cells and its relation, as code: what it holds (`L1024-N65536-dv64`: 1024 tokens,
value width 64, FSLA's state N = 65536, attention one bf16 head), the parameters its cells share, and the arm sets it
times together. `check` refuses a group whose cells break its claim; Bazel reads the groups through the bench's
`groups` extension (`bazel/private/groups.bzl`, `described()`), so a broken group fails the fetch. `GATE` names the groups whose
sessions' programs `//measure:gate` builds.

For each group and arm set, one SESSION (`session_<group>_<arms>`): every bundle's entry of those arms on the group's
cells and the attention reference's, the candidate's clock reader proving the clock. An FSLA arm is a LABEL: a group
that names an arm the candidate exports no entry of fails the analysis; a reference contributes the entries it exports,
since a commit may predate an arm. The session is fsla-devtools' interleaved session (docs/specs/measurement/timing.md there: its
barrier, warm-up, random order and resets), its worker holding the card to itself; an entry that cannot run on a cell
(a binary without the arm, a setup that does not fit) is that member's failure and the session goes on. The bench
compares two bundles, and a process of a bundle can run its entries apart from another process of the same bundle,
which a comparison would read as a difference between the two codes: so EVERY SESSION RUNS EACH ENTRY IN TWO PROCESSES
of its bundle (`processes_per_bundle = PROCESSES`, 2: Blake, 2026-11-30), the record holds each member's spread across
them, and the verdict refuses a difference between two bundles' members no larger than that spread (`within_spread`).
EACH ROUND IS AN ACTION OF ITS OWN (Blake, 2026-12-02: spot boxes stay, made resumable): fsla-devtools' `device_session` of
`rounds` above one is `<name>.round<i>` device actions, each one round of every entry interleaved in one set of processes
on one box and cached on its own, and the session's target assembles them (`fsla_devtools.timing.rounds`) and stores the one
sample at the session's label, so a box lost under a round reruns that round alone. The numbers keep their meaning: a
round's ratio between two members is a same-box ratio, and the verdict's median ratio and its spread across rounds are over
those. What the record says now: every sample's `round` is its round action's index; `per_round` names each round's run,
box (`host`), devices, seed, clock and split (so the rounds may be on different boxes, and the record has no one `seed`);
a member's `pooled` is over every round's calls and so mixes boxes -- it carries the spread across processes, never a
same-box time -- while its `by_round` holds each round's own; the provenance names `hosts`. Each round pays its own
set-up and warm-up.
One MEMORY pass a group (`memory_<group>`) takes each member alone. No session locks the clock: each runs at the
card's own clocks, which it records.

Each of them is a DEVICE SESSION (fsla-devtools' `device_session`, docs/specs/measurement/timing.md there): its needs are
`TIMING_NEEDS` (`measure/sessions.bzl`: `sm_90a` and `gpu_exclusive`, the measurements' rule -- no clock lock and no
counters), so `bazel build` measures it as an action on the first platform that serves them (a rented H100 through the
router, never this machine's card), its worker holding the card to itself, and its store step stores the sample at the
session's own label, once. A machine that serves no such platform, or mounts no store,
refuses it by name.

### The diffs

For each diff surface both bundles export (`side_oracle`, `side_producer`, ...) and this bench holds a rule for
(`RULES` in `measure/sessions.bzl`: the oracle bit-identical, the producer support-equal; the carry kernel's has none
until a commit states its reassociation), one verdict across the two commits (`diff_<surface>`), its gate
(`diff_<surface>_test`) and its store (`store_diff_<surface>`). They are manual -- a verdict produces both commits'
sides, the fp64 oracle's included -- and `//measure:diffs` runs every gate. A verdict over a side on the device declares
its `needs` (`DEVICE_SIDE_NEEDS`: `sm_90a`) and is a device action, built where a platform serves them and refused by name
where none does; the oracle's and the producer's sides are on the host.

### Records

Each target that stores keeps its samples at its own label (`records/fsla_bench/measure/<target>/<run>.json` in the data
repository): a session at `@fsla_bench//measure:session_<group>_<arms>`, a memory pass at `memory_<group>` (each stored by the session program), a cross-commit verdict at `store_diff_<surface>`, through
`fsla_devtools.results`. A
session's samples are raw and ordered (round, rep, position); which bundle is the reference for a ratio is chosen when
the records are read (`python -m fsla_devtools.results verdict --reference @reference`), within a session.

### Tests

The groups are checked against the central cells at every fetch of `@bench_groups`; fsla-devtools' own tests check the
session program, the bundle export and the diff (`test_session`, `test_export`, `test_diff`), and the bench's own
`//tests/measure:test_sessions` (`tests.measure.test_sessions`) holds every session the gate builds at two processes a bundle, and every
session's and memory pass's stored label to the store's form (`//measure:session_labels`).

## Why

Blake (2026-11-27): "Ok, we can retain clock locking for targeting isolation or stuff like that I guess? Not to make claims about real world performance".

Blake (2026-11-30): "so its not really a null gate, its a count of processes per bundle we distribute and average over. isnt that a better way? and you can just configure num_process 2,3, etc, default 1".

Blake (2026-11-29): comparisons against other systems live in fsla-bench, never in fsla: the bench measures fsla against baselines on the same cells, so fsla takes no dependency on another attention library.
