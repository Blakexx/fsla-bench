"""THE MQAR GRIDS AS TARGETS, declared from their manifests (`@mqar_cells//:cells.bzl`, `fsla_bench/mqar/cells.py`).

For each grid (a spec, or the seed confirmation) and each architecture its `graph.archs` names -- the first the
unsuffixed targets', each other's `<config>.<arch>` -- and each cell (its run_id):

    <grid>/<run_id>.c<k>   chunk k of the cell's K, a device action routed by its needs ([arch], with gpu_exclusive
                           where the spec asks) with its timeout (the manifest's, from the chunk's expected length),
                           chunk k-1 its input; `cpu` is Bazel's host platform, no device
    <grid>/<run_id>        the cell's row, from its last chunk
and for the grid and each of its tiers:
    <grid>[.<tier>]        `bazel build` trains what is not cached and stores every row at its own label (results_store,
                           through the store step)
    <grid>[.<tier>].rows   the rows alone (`bazel build`)
    <grid>.best            each cell's last state, its best.pt the best-by-validation model

Every target is manual: a grid is trained on purpose, never by a pattern.
"""

load("@mqar_cells//:cells.bzl", "GRIDS")
load("//bazel:defs.bzl", "mqar_chunk", "mqar_row", "results_store")

#: the architecture of a grid with no device: its chunks run on Bazel's host platform
CPU = "cpu"

def _grid(name, manifest, arch):
    graph = manifest["graph"]
    needs = [] if arch == CPU else [arch] + (["gpu_exclusive"] if graph["exclusive"] else [])
    rows, lasts = {}, []
    for run_id, cell in sorted(manifest["cells"].items()):
        common = {"config": manifest["spec"], "run_id": run_id, "tier": cell["tier"], "base": cell.get("base", ""),
                  "seed": cell.get("seed", 0), "tags": ["manual"]}
        before = None
        for k in range(1, cell["chunks"] + 1):
            chunk = "%s/%s.c%d" % (name, run_id, k)
            mqar_chunk(name = chunk, needs = needs, chunk = k, of = cell["chunks"], per = cell["chunk_epochs"],
                       before = before, timeout_s = cell["timeout_s"], **common)
            before = ":" + chunk
        mqar_row(name = "%s/%s" % (name, run_id), last = before, **common)
        rows[run_id] = ":%s/%s" % (name, run_id)
        lasts.append(before)
    groups = {name: sorted(rows.values())}
    for tier, ids in manifest["tiers"].items():
        groups["%s.%s" % (name, tier)] = [rows[i] for i in ids if i in rows]
    for group, members in sorted(groups.items()):
        if not members:
            continue  #: a tier the manifest refused declares no cell, so no store
        #: the root package's hermetic check reads a grid's rows (its store target is compatible only where a store is)
        native.filegroup(name = group + ".rows", srcs = members, tags = ["manual"], visibility = ["//:__pkg__"])
        results_store(name = group, src = ":%s.rows" % group, inputs = ["//:mqar_package", "@candidate//:tree"],
                      tags = ["manual"], visibility = ["//:__pkg__"])
    native.filegroup(name = name + ".best", srcs = lasts, tags = ["manual"])

def grids():
    """Every grid's targets, at each architecture its manifest names."""
    for config, manifest in sorted(GRIDS.items()):
        for i, arch in enumerate(manifest["graph"]["archs"]):
            _grid(config if i == 0 else "%s.%s" % (config, arch), manifest, arch)
