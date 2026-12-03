# Local runs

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
`candidate`, the fsla checkout a run names, and the `baseline`, the fsla commit or checkout it names the same way (`--repo_env=FSLA_BASELINE=<fsla checkout or full commit sha>`), else the head of fsla's `master` -- each built in its own
workspace by its own pins through the front door, on this machine's config as it is: so the baseline is a commit
whose own pinned fsla-devtools reads the router's config (fsla-devtools' docs/specs/router/router.md), kept by content in the machine's bundle cache and read here through
this checkout's pointer (fsla-devtools' `bundle` tag, its docs/specs/measurement/bundles.md), each on an environment composed here from
the lock and packages its bundle ships (`candidate_env`, `baseline_env`), their timing entries beside fsla-bench's
attention reference in one interleaved session per group of central cells and arm set, each entry's calls spread over
two processes of its bundle and pooled (the verdict refusing a difference under their spread), a memory pass a group, and the diffs of the surfaces both commits export; every result stored. Each session is a
device session, measured as an action on a platform its needs (`sm_90a`, `gpu_exclusive`) route it to, its worker
holding the card, and stored by its store step, the one action that writes into the store; a diff over a side on the device is a device action too (`needs`), its verdict a build output
on the platform its needs route it to. See [the measurement suite](../specs/measure/sessions.md). A command naming the candidate builds its bundle first;
the baseline's is built on its first miss (a master head the machine has none of); the gate reads the bundles the checkout's pointers name:

```bash
bazel build //measure:session_layer-alt-entmax1.5-64x64-T2048_produce --repo_env=FSLA_CANDIDATE=<fsla checkout>
bazel --bundle candidate <fsla checkout>      # the candidate's bundle alone, and this checkout pointed at it
bazel --bundle baseline [<checkout or sha>]   # the baseline's, master's head when none is named
```

The bundles' wheels are this workspace's: their hubs (`candidate_pypi`, `baseline_pypi`) read the locks the bundles
ship, so a bundle whose lock moved is a lock update here (`bazel mod deps --lockfile_mode=update`).

Numbers from this machine's card are engineering gates. Citable numbers come from rented cards, through the router.
