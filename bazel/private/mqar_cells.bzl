"""THE CELL MANIFESTS AS STARLARK: fsla-bench's module extension whose one repository (`@mqar_cells//:cells.bzl`) holds
every MQAR grid's manifest (`fsla_bench/mqar/experiments/<config>.cells.json`, written and checked by
`fsla_bench.mqar.cells`) by its config, for the grids' macro (`mqar/grids.bzl`). Each manifest is read as JSON, no
program run: a manifest that is not its spec's fails the gate (`//:mqar_cells_test`), never the fetch.

    mqar_cells = use_extension("//bazel:private/mqar_cells.bzl", "mqar_cells")
    use_repo(mqar_cells, "mqar_cells")
"""

_CELLS_BZL = """\
\"\"\"GENERATED from fsla_bench/mqar/experiments/*.cells.json: every MQAR grid's manifest, by its config.\"\"\"

GRIDS = {grids}
"""

_SUFFIX = ".cells.json"

def _mqar_cells_impl(rctx):
    experiments = rctx.path(rctx.attr._anchor).dirname.get_child("fsla_bench").get_child("mqar").get_child("experiments")
    #: re-read when a manifest is added, removed or moved
    rctx.watch_tree(experiments)
    grids = {}
    for f in sorted(experiments.readdir(), key = lambda p: p.basename):
        if not f.basename.endswith(_SUFFIX):
            continue
        manifest = json.decode(rctx.read(f))
        if manifest["config"] + _SUFFIX != f.basename:
            fail("%s names config %r" % (f, manifest["config"]))
        grids[manifest["config"]] = manifest
    rctx.file("cells.bzl", _CELLS_BZL.format(grids = repr(grids)))
    rctx.file("BUILD.bazel", 'exports_files(["cells.bzl"], visibility = ["//visibility:public"])\n')

_mqar_cells_repo = repository_rule(
    implementation = _mqar_cells_impl,
    attrs = {
        "_anchor": attr.label(default = "//:MODULE.bazel"),
    },
    doc = "fsla-bench's MQAR cell manifests as Starlark.",
)

def _mqar_cells_ext_impl(_mctx):
    _mqar_cells_repo(name = "mqar_cells")

mqar_cells = module_extension(
    implementation = _mqar_cells_ext_impl,
    doc = "fsla-bench's MQAR cell manifests (`@mqar_cells//:cells.bzl`).",
)
