# fsla-bench

FSLA's benchmarks and its measurement suite, as Bazel targets. The benchmark (MQAR recall) is a declarative spec whose
cells train as graph actions: each a chain of chunk actions routed by the GPU its spec needs -- this machine's card, or a
rented one through fsla-devtools' router and its providers -- and stored on this machine. The measurement suite times
two fsla commits against each other and the attention reference, and diffs their surfaces. Every result goes through
fsla-devtools' store, `fsla_devtools.results`.

The language-modeling, layer-performance and similarity benchmarks are archived at the tag
`archive/pre-rebuild-2026-09-14`: layer performance is rebuilt on the measurement suite's timing sessions, and
language modeling and similarity return when FSLA trains.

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

## Layout

```
fsla_bench/
  models/fsla.py        the FSLA arms: wirings and cells, built through fla; state read off the layer
  mqar/                 build_configs.py (a spec's cells), cells.py (the cell manifests), chunk.py (a cell's chunk and
                        row), smoke.py, realized_state.py, winners.py, analysis/graph.py, experiments/*.yaml and their
                        *.cells.json
  measure/              the measurement suite's groups and attention reference (measure/README.md)
mqar/                   the grids' targets: every cell's chain of chunk actions, its row, each grid's store (grids.bzl)
measure/                the measurement suite's targets: sessions, memory passes and diffs over the bundles
tests/<area>/           one directory per area above
```

## The FSLA arms (`fsla_bench/models/fsla.py`)

A **wiring** is one routing level per entry, outermost first, each a write activation and a read entry of fsla's own
objects (`fsla.softmax()`, `fsla.entmax(alpha)`, or `fsla.tied()` where the read is the write side's routing on that
level). A **cell** is a wiring at a state count N per head: every level's width (the uniform factorization b**D = N
unless widths are given) and the route projection's `bias`, declared as one `fsla.Routing` with one read head, the
routing fsla's v1 layer takes (`fsla.FSLA(routing, hidden_size=, num_heads=, d_v=, layer_idx=)`). The canonical MQAR
slate is `fsla-arm1-densread-sparsewrite`, `fsla-arm3-levelsplit` and the one-level control `fsla-d1-dense`; the
variants are `fsla-arm3-levelsplit-a2w`, `fsla-d1-dense-tied` and `fsla-hybrid-tiedtop`.

Every bench builds a cell one way: `mixer_config` for zoology, or `layer` for a bare fla layer, both passing the
routing as its JSON (`fla.layers.fsla.encode`). It reads a built cell's state back off the layer (`state_floats`),
never from a formula. Whatever fsla refuses, every build refuses with fsla's own error. Today that is every prefill
(its carry is not built) and every gradient (its backward is not built), so every FSLA arm of every bench fails at its
first forward until fsla builds those passes; the cells expand, and the baseline arms run.

## <a id="the-grids"></a>The grids

An experiment is a spec, `fsla_bench/mqar/experiments/<config>.yaml`, its single source of truth: the grid, the
hyperparameters, its tiers and its `graph:` block. Bazel declares a target a cell before it analyses anything, and a
spec's expansion builds zoology's configs over fsla's arms, which no repository rule can run, so each spec's cells are a
checked-in MANIFEST, `<config>.cells.json`, written from the spec and held to it by the gate (`//:mqar_cells_test`):

```bash
bazel run //:mqar_cells -- write canonical --repo_env=FSLA_CANDIDATE=<fsla checkout>   # after a spec changes
bazel run //:mqar_cells -- write seed_confirm --base canonical --seeds 2024,777       # the stored winners, at more seeds
```

A manifest names each cell (its run_id, the first tier holding it), its epochs E and its CHUNKS: a cell trains as a
chain of K actions, chunk k training its epochs from the state chunk k-1 wrote (the model, AdamW's and the schedule's
state, every RNG's) -- bit for bit the weights one run of E epochs trains (`tests/mqar/test_chunk.py`) -- so a lost box
costs a chunk, not a cell. A chunk holds as many epochs as fill the spec's `graph.chunk_minutes` (45 by default: the
training chain's rule, 30 to 60 minutes so a restart costs 1-2 %) at the epoch's expected seconds (`graph.epoch_seconds`,
else the step model's: 11.5 ms a step at L = 128 on this machine's card, linear in L), unless `train.chunk_epochs` says;
and its timeout is twice that length, which the action states for the router. A tier the code cannot expand is
`refused` in the manifest, with the error, and declares no cell. A spec's `graph.archs` are the GPUs its cells run on
(`sm_90a` by default; the first names the unsuffixed targets, each other `<config>.<arch>`; `cpu` is Bazel's host
platform), and `graph.exclusive` gives its chunks the card to themselves.

For each grid (`mqar/grids.bzl`), every target manual:

| target | what it is |
|---|---|
| `//mqar:<config>/<run_id>.c<k>` | chunk k, a device action (fsla-devtools' `device_routing`): its needs `[arch]` (and `gpu_exclusive` where the spec asks), its stated timeout, routed by Bazel to the first platform that serves them |
| `//mqar:<config>/<run_id>` | the cell's row, from its last chunk, on the host platform |
| `//mqar:<config>`, `//mqar:<config>.<tier>` | `bazel build` trains what is not cached and stores every row through the store step (`results_store`, fsla-devtools' README.md#the-store-step) |
| `//mqar:<config>.best` | each cell's last state, its `best.pt` the best-by-validation model |

```bash
bazel build //mqar:canonical --repo_env=FSLA_CANDIDATE=<fsla checkout>             # the grid: train what is missing, store
bazel build //mqar:graph_grid.decoupling --repo_env=FSLA_CANDIDATE=<fsla checkout> # one tier (sm_86: this machine's card)
bazel build //mqar:chain_smoke --repo_env=FSLA_CANDIDATE=<fsla checkout>           # the graph's path end to end, on the CPU
bazel build //mqar:canonical.best --repo_env=FSLA_CANDIDATE=<fsla checkout>        # the best checkpoints
bazel run //:bench_python -- -m fsla_bench.mqar.analysis.graph --config graph_grid
```

A cell is done when its row's action is cached for its inputs -- the spec, the bench's package, the candidate's tree,
the platform -- so a new fsla commit trains the grid again and an unchanged one trains nothing. A cell fsla refuses (a
pass it lacks, an arm it no longer spells) is an `ok: false` row, cached and stored like any; a fault (the device lost,
out of memory, the chunk's own timeout) fails its action, so the same command trains it again. On this machine's card a
chunk takes the GPU lock and caps its share of the card (0.65); a rented card is held by its platform. Which provider
serves a platform is the machine config's (fsla-devtools' router); with none up, a GPU grid is refused by name.

| Spec | Measures |
|---|---|
| `canonical`, `law_grid`, `graph_grid`, `presence_grid`, `cue_consistency`, `ood_recall`, `separation`, `dmodel64`, `router_bias` | recall accuracy at matched realized state: FSLA's wirings against zoology's baselines across N, L, learning rates and seeds |
| `chain_smoke` | the graph's chain, the row and the store on the CPU: plumbing, never a result |

## Local runs

Everything runs through Bazel (`bazel run`, its arguments after `--`, in this checkout), on one of the workspace's two
environments. Each is composed in the graph (`MODULE.bazel`, fsla-devtools' `python` tag) from its lock's wheels --
one repository a wheel, fetched against the lock's hashes and held once in the shared repository cache -- and the
packages no index serves, pinned by their public commits' archives:

| Environment | Its stack | Its interpreter |
|---|---|---|
| `bench_env` | torch 2.14 (CUDA 13.0, fsla's), the fla fork's fsla branch, zoology, chromatic-recall, fsla_devtools (`requirements.lock`) | `bazel run //:bench_python -- <args>` |
| `research_env` | the baselines' stack: torch 2.6 (CUDA 12.4), flash-attn's release wheel, upstream fla 0.4.2, zoology, chromatic-recall (`research.lock`) | `bazel run //:research_python -- <args>` |

fsla is never installed: a run that imports it (the arms registry does, so the cells' chunks, the manifests' tool, the
smoke and the model tests) reads it from the candidate bundle's tree (`@candidate//:tree`, the fsla checkout a command
names with `--repo_env=FSLA_CANDIDATE=PATH`, built by its own pins), never a checkout on a path. The MQAR smoke builds
every arm on this machine's GPU and runs one step:

```bash
bazel run //:mqar_smoke --repo_env=FSLA_CANDIDATE=<fsla checkout>
```

The measurement suite is Bazel targets (`measure/`, over fsla-devtools' measurement rules): two fsla BUNDLES -- the
`candidate`, the fsla checkout a run names, and the `reference`, a commit `MODULE.bazel` pins -- each built in its own
workspace by its own pins through the front door, on this machine's config as it is: so the reference is a commit
whose own pinned fsla-devtools reads the router's config (fsla-devtools at 6890a4e or later, the router's owner key; an older commit is built by
hand through its own front door with a dev config of its era, never as the reference: fsla-devtools' README.md#the-router), kept by content in the machine's bundle cache and read here through
this checkout's pointer (fsla-devtools' `bundle` tag, its README's #bundles), each on an environment composed here from
the lock and packages its bundle ships (`candidate_env`, `reference_env`), their timing entries beside fsla-bench's
attention reference in one interleaved session per group of central cells and arm set, each entry's calls spread over
two processes of its bundle and pooled (the verdict refusing a difference under their spread), a memory pass a group, and the diffs of the surfaces both commits export; every result stored. Each session is a
device session, measured as an action on a platform its needs (`sm_90a`, `gpu_exclusive`) route it to, its worker
holding the card, and stored by its store step, the one action that writes into the store; a diff over a side on the device is a device action too (`needs`), its verdict a build output
on the platform its needs route it to. See [`fsla_bench/measure/README.md`](fsla_bench/measure/README.md). A command naming the candidate builds its bundle first;
the reference's is built on its first miss; the gate reads the bundles the checkout's pointers name:

```bash
bazel build //measure:session_layer-alt-entmax1.5-64x64-T2048_entmax_solve --repo_env=FSLA_CANDIDATE=<fsla checkout>
bazel --bundle candidate <fsla checkout>      # the candidate's bundle alone, and this checkout pointed at it
```

The bundles' wheels are this workspace's: their hubs (`candidate_pypi`, `reference_pypi`) read the locks the bundles
ship, so a bundle whose lock moved is a lock update here (`bazel mod deps --lockfile_mode=update`).

Numbers from this machine's card are engineering gates. Citable numbers come from rented cards, through the router.

## Results

Every result is stored through `fsla_devtools.results` (fsla-devtools' store), in the data repository fsla-results (the
checkout the dev config's `store.root` names), at the label of the target that produced it: each grid's rows at its
store target's (`@fsla_bench//mqar:<config>`, `<config>.<tier>`, `<config>.<arch>...`: `fsla_bench/results.py`), one
sample a row whose semantics are its file and the digests of what produced it (the bench's package and specs, the
candidate's tree), stored once for that code; and the measurement suite at each storing target's own label
(`@fsla_bench//measure:session_<group>_<arms>`, `memory_<group>`, `store_diff_<surface>`). Failures are
samples too. The readers (`fsla_bench.mqar.analysis.graph`, the seed confirmation's winners) take every label of one
config, the newest ok row per run id. Nothing is written on a box: a row reaches this machine as a build output, and
the store target's run writes it.

## Tests and the gate

Tests run per area, as test tiers on the candidate fsla bundle's tree (a tier is a target: its `needs` route it, as a
cell's chunk is routed):

```bash
bazel test //:tests_models --repo_env=FSLA_CANDIDATE=<fsla checkout>   # the model wrappers, with no device visible
bazel test //:tests_mqar   --repo_env=FSLA_CANDIDATE=<fsla checkout>   # the MQAR grid, chain and analysis, no device visible
bazel test //:tests_kernel --repo_env=FSLA_CANDIDATE=<fsla checkout>   # training on the CUDA op: a device tier, needs sm_90a
```

`//:tests_kernel` declares the architecture fsla's kernels are built for, so it runs on the first platform that has it
(a rented card, held by its platform) and a machine that serves none refuses it by name; `--test_filter` selects tests
within a tier.

The gate is `bazel test --config=gate //...` (the config fsla-devtools ships in `bazel/gate.bazelrc`, which its front door reads; this
repository's own need, the candidate, is named on the command: `--repo_env=FSLA_CANDIDATE=<fsla checkout>`), the whole graph less what needs a device, which
holds: ruff with fsla's rule set and its E30x spacing family over `fsla_bench` and `tests`,
the records' readers on a temporary store and the manifests' chunk plan (`tests.results.test_records`), every manifest
held to its spec (`//:mqar_cells_test`), every comparison session the gate builds at two processes a bundle and every
session's and memory pass's label one the store takes (`//:sessions`, `tests.measure.test_sessions` over `//measure:gate`'s
manifests and `//measure:session_labels`), the declaration check, and the doc
references (`//:docrefs`,
fsla-devtools' `fsla_devtools.docrefs`: every citation these docs make of the tree pinned in the lock beside each doc (`<doc>.refs`) and
read against its target), on the bench environment, and the hermetic check (`//:hermetic`, fsla-devtools'
`hermetic_test`: no machine path or machine tool in any action of the gate's checks, the runs, the CPU test tiers, the bench's bundle or the
gate's sessions, beyond fsla-devtools' allowlist, and every action on the router's workers, as `.bazelrc` says), and the
Starlark layout lint (`//:starlark_layout`). A change lands as a pull request: its submission (fsla-devtools'
`fsla_devtools.merge_queue`, `submit SUMMARY --task T`) opens it, the review workflow (`.github/workflows/review.yml`)
reviews it against Blake's standing rulings (fsla's CONSTITUTION) and this README and approves only a change with no
finding (else it posts the findings as a comment review; every PR is Blake's own, and he overrides the review by
his admin bypass), and the merge queue lands it once approved -- rebased onto the
default branch, this gate run on it (the whole graph less what needs a device), pushed by the queue's deploy key. The
commit hook (`.githooks/pre-commit`) runs only the content tripwire, and the push hook (`.githooks/pre-push`) refuses
a push to master that the queue did not make: a change lands by its submission, never by a push.

Bazel is the pinned bazelisk (`python3 bazel/bazel --bootstrap`, fsla-devtools' bootstrap, links it), and it runs through this
checkout's front door (`bazel/bazel`, fsla-devtools' stub byte for byte, which `//:stub` holds), which runs fsla-devtools' from the commit `MODULE.bazel` pins
(checked out once under the build cache; the dev config's `workspace.devtools` the explicit override).

## Publishing

This repository is developed in public, with its whole history. The
commit and push hooks run fsla-devtools' tripwire over what a change adds, under `.github/declarations.json`.
