"""fsla-bench's MQAR rules: a cell's CHUNK, a device action of its chain (`mqar_chunk`; `mqar_host_chunk`, the same on
Bazel's host platform for a grid with no device), and its ROW (`mqar_row`), from the last chunk's metrics, on the
host platform. The program is `fsla_bench.mqar.chunk`, on the bench environment with the bench's package and the fsla
bundle's tree (`@candidate//:tree`) on its path: fsla reaches a cell as an input, never a checkout. The grids' macro is
`mqar/grids.bzl`."""

load("@fsla_devtools//bazel:defs.bzl", "DEVICE", "DEVICE_EXEC_GROUPS", "VENV_ATTR", "device_backend", "environment")

MqarChunkInfo = provider(
    doc = "A chunk's outputs, the next chunk's and the row's inputs.",
    fields = {
        "state": "the state directory (the model, the optimizer's and the schedule's state, every RNG's, best.pt)",
        "metrics": "the cell's metrics so far (a JSON file)",
        "data": "the data directory chunk 1 made",
    },
)

def _path(ctx):
    """The program's import path: this repository's root (its package) and the fsla bundle's tree's root."""
    some = ctx.files.fsla[0].path
    return ".:" + some[:some.index("/tree/") + len("/tree/")] + "_main"

def _cell_args(ctx, what):
    args = ctx.actions.args()
    args.add_all(["-m", "fsla_bench.mqar.chunk", what, "--config", ctx.attr.config, "--run-id", ctx.attr.run_id,
                  "--tier", ctx.attr.tier])
    if ctx.attr.base:
        args.add_all(["--base", ctx.attr.base, "--seed", str(ctx.attr.seed)])
    return args

def _chunk_impl(ctx):
    env = environment(ctx)
    state = ctx.actions.declare_directory(ctx.label.name + ".state")
    metrics = ctx.actions.declare_file(ctx.label.name + ".metrics.json")
    args = _cell_args(ctx, "train")
    args.add_all(["--chunk", str(ctx.attr.chunk), "--of", str(ctx.attr.of), "--epochs-per-chunk", str(ctx.attr.per),
                  "--timeout", str(ctx.attr.timeout_s)])
    args.add("--out", state.path)
    args.add("--metrics", metrics)
    inputs = ctx.files.sources + ctx.files.fsla + [env.key]
    if ctx.attr.before:
        before = ctx.attr.before[MqarChunkInfo]
        data = before.data
        args.add("--data", data.path)
        args.add("--state", before.state.path)
        args.add("--metrics-in", before.metrics)
        inputs += [data, before.state, before.metrics]
    elif ctx.attr.of > 1:
        #: a chain's data, made once by its first chunk, is the later chunks' input; a one-chunk cell's stays in the
        #: action's own scratch, never an output written back (a canonical cell's data is hundreds of MB)
        data = ctx.actions.declare_directory(ctx.label.name + ".data")
        args.add("--data-out", data.path)
    else:
        data = None
    run_env = {"PYTHONPATH": _path(ctx), "PYTHONDONTWRITEBYTECODE": "1"}
    group = None
    if ctx.attr._device:
        own = device_backend(ctx)
        run_env.update(own.env)
        inputs += own.inputs
        group = DEVICE
    outputs = [state, metrics] + ([data] if data and not ctx.attr.before else [])
    ctx.actions.run(
        executable = env.tool,
        arguments = [args],
        inputs = inputs,
        outputs = outputs,
        env = run_env,
        exec_group = group,
        mnemonic = "MqarChunk",
        progress_message = "Training %{label}",
    )
    return [DefaultInfo(files = depset([metrics, state])), MqarChunkInfo(state = state, metrics = metrics, data = data)]

_CELL_ATTRS = {
    "config": attr.string(mandatory = True, doc = "the spec the cell is of (a seed confirmation's base spec)"),
    "run_id": attr.string(mandatory = True),
    "tier": attr.string(mandatory = True, doc = "a tier of the spec holding the cell"),
    "base": attr.string(doc = "a seed confirmation's base cell"),
    "seed": attr.int(doc = "a seed confirmation's seed"),
    "sources": attr.label_list(allow_files = True, doc = "the bench's package and specs"),
    "fsla": attr.label(mandatory = True, doc = "the fsla bundle's tree (`@candidate//:tree`)"),
    "venv": VENV_ATTR,
}

_CHUNK_ATTRS = _CELL_ATTRS | {
    "chunk": attr.int(mandatory = True, doc = "this chunk, from 1"),
    "of": attr.int(mandatory = True, doc = "the cell's chunks"),
    "per": attr.int(mandatory = True, doc = "epochs a chunk"),
    "before": attr.label(providers = [MqarChunkInfo], doc = "the chunk before (none for chunk 1)"),
    "timeout_s": attr.int(mandatory = True, doc = "the chunk's own timeout, seconds: its watchdog's (the action's stated " +
                                                    "one, its routing's, is a minute more)"),
}

mqar_chunk = rule(
    implementation = _chunk_impl,
    exec_groups = DEVICE_EXEC_GROUPS,
    attrs = _CHUNK_ATTRS | {"_device": attr.bool(default = True)},
    doc = "A chunk of an MQAR cell as a device action (routed by its needs: `device_routing`).",
)

mqar_host_chunk = rule(
    implementation = _chunk_impl,
    attrs = _CHUNK_ATTRS | {"_device": attr.bool(default = False)},
    doc = "A chunk of an MQAR cell on Bazel's host platform, for a grid with no device (`archs: [cpu]`).",
)

def _row_impl(ctx):
    env = environment(ctx)
    last = ctx.attr.last[MqarChunkInfo]
    row = ctx.actions.declare_file(ctx.label.name + ".json")
    args = _cell_args(ctx, "row")
    args.add("--metrics", last.metrics)
    args.add("--out", row)
    ctx.actions.run(
        executable = env.tool,
        arguments = [args],
        inputs = ctx.files.sources + ctx.files.fsla + [env.key, last.metrics],
        outputs = [row],
        env = {"PYTHONPATH": _path(ctx), "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""},
        mnemonic = "MqarRow",
        progress_message = "Writing %{label}'s row",
    )
    return [DefaultInfo(files = depset([row]))]

mqar_row = rule(
    implementation = _row_impl,
    attrs = _CELL_ATTRS | {"last": attr.label(mandatory = True, providers = [MqarChunkInfo], doc = "the cell's last chunk")},
    doc = "An MQAR cell's row, from its last chunk's metrics, on Bazel's host platform.",
)
