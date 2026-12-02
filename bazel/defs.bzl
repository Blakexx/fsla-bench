"""fsla-bench's rules: fsla-devtools' generic and measurement rules, each handed this workspace's environment
(`bench_env`) and tracked tree, the doc references (`docrefs_test`), and the runs on its two environments
(`bench_python`, `research_python`, whose rule is `private/python_run.bzl`'s), and the MQAR cells' chunks and rows
(`private/mqar.bzl`), each on the bench environment over the bench's package and the candidate fsla bundle, and the test
tiers (`pytest_tier`). This file defines no rule (fsla-devtools' layout lint)."""

load("@bench_env//:flags.bzl", "VENV")
load("@bench_tree//:tree.bzl", "TRACKED")
load(
    "@fsla_devtools//bazel:defs.bzl",
    _device_routing = "device_routing",
    _device_session = "device_session",
    _diff_test = "diff_test",
    _diff_verdict = "diff_verdict",
    _docrefs_test = "docrefs_test",
    _pytest_tier = "pytest_tier",
    _results_store = "results_store",
    _timing_bundle = "timing_bundle",
    _timing_entry = "timing_entry",
    _tree_part = "tree_part",
    _tree_test = "tree_test",
)
load("@research_env//:flags.bzl", RESEARCH_VENV = "VENV")
load(":private/mqar.bzl", "mqar_host_chunk", _mqar_chunk = "mqar_chunk", _mqar_row = "mqar_row")
load(":private/python_run.bzl", "python_run")

def tree_test(**kwargs):
    """A check over the tree's tracked files, the bench environment's tools on PATH."""
    _tree_test(venv = VENV, **kwargs)

def tree_part(parts = {}):
    """This package's part of the tree: `tracked` and `tracked_python`."""
    _tree_part(TRACKED, parts)

def docrefs_test(**kwargs):
    """The doc references (fsla-devtools' `fsla_devtools.docrefs`), on the bench environment's interpreter, in the
    checkout."""
    _docrefs_test(python = Label("@bench_env//:python"), tool = Label("@docrefs//:docrefs.py"),
                  anchor = Label("//:MODULE.bazel"), **kwargs)

#: THE MEASUREMENT RULES (fsla-devtools' `bazel/defs.bzl`) on the bench environment: the bench's own bundle (the
#: attention reference), its entries, the sessions over its and the fsla bundles' entries, the diffs across commits

def timing_bundle(name, **kwargs):
    """A bundle of this tree, on the bench environment."""
    _timing_bundle(name = name, venv = VENV, python = Label("@bench_env//:python"), **kwargs)

def timing_entry(name, **kwargs):
    """A timing entry of this tree, in its bundle (`//measure:bundle`)."""
    _timing_entry(name = name, bundle = Label("//measure:bundle"), **kwargs)

def device_session(name, **kwargs):
    """A session or a memory pass as a device action on the bench environment, routed by its needs and
    stored by its store step at its own label (`bazel build`)."""
    _device_session(name = name, workspace = native.module_name(), venv = VENV, **kwargs)

def diff_verdict(name, **kwargs):
    """Two diff sides compared on the bench environment."""
    _diff_verdict(name = name, venv = VENV, **kwargs)

def diff_test(name, **kwargs):
    """A diff verdict's gate."""
    _diff_test(name = name, venv = VENV, **kwargs)

def results_store(name, **kwargs):
    """A build output's record, on the bench environment: `bazel build` stores it at this target's label through the
    store step (fsla-devtools' README.md#the-store-step), unless the store holds it."""
    _results_store(name = name, workspace = native.module_name(), venv = VENV, python = Label("@bench_env//:python"),
                   **kwargs)

def pytest_tier(name, data = None, candidate = True, **kwargs):
    """A test file of the bench's (fsla-devtools' `pytest_tier`) on the bench environment, over `data` (what it reads; the whole tree where
    none is given), the candidate fsla bundle's tree after its own on the import path where the file imports fsla (`candidate`); `needs` makes
    it a device test, routed by them."""
    _pytest_tier(name = name, venv = VENV, data = data or [Label("//:tree")],
                 pythonpath = {Label("@candidate//:tree"): "tree/_main"} if candidate else {}, **kwargs)

def bench_python(**kwargs):
    """A run on the bench environment (the fork's stack)."""
    python_run(venv = VENV, **kwargs)

def research_python(**kwargs):
    """A run on the research environment (the baselines' stack)."""
    python_run(venv = RESEARCH_VENV, **kwargs)

#: THE MQAR CELLS (`private/mqar.bzl`): over the bench's package and specs, and the candidate fsla bundle's tree
_CELL = {"sources": [Label("//:mqar_package")], "fsla": Label("@candidate//:tree"), "venv": VENV}

def mqar_chunk(name, needs, timeout_s, **kwargs):
    """A cell's chunk: a device action routed by its `needs`, its stated timeout a minute past its own watchdog's
    (`timeout_s`), or on Bazel's host platform where it has none."""
    kwargs["timeout_s"] = timeout_s
    if needs:
        _mqar_chunk(name = name, **(_device_routing(name, needs, timeout_s + 60) | _CELL | kwargs))
    else:
        mqar_host_chunk(name = name, **(_CELL | kwargs))

def mqar_row(name, **kwargs):
    """A cell's row, from its last chunk."""
    _mqar_row(name = name, **(_CELL | kwargs))
