"""fsla-bench's own rule: a run on an environment's interpreter in the checkout (`bench_python`, `research_python`,
defs.bzl)."""

load("@bazel_skylib//lib:shell.bzl", "shell")
load("@fsla_devtools//bazel:defs.bzl", "VENV_ATTR", "environment", "venv_line")

_PYTHON_RUN = """\
#!/bin/bash
# an environment's interpreter, in the checkout (fsla-bench's python_run){fsla_note}
set -euo pipefail
checkout="${{BUILD_WORKSPACE_DIRECTORY:?run through bazel run}}"
{venv}{fsla}cd "$checkout"
export PYTHONPATH="$checkout{pythonpath}"
exec "$venv/bin/python" {module} "$@"
"""

#: the fsla bundle's tree the run imports fsla from (`@candidate//:tree`): its root in the runfiles, never a checkout
_FSLA = 'fsla="$(cd ../{root} && pwd)"\n'

def _python_run_impl(ctx):
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    env = environment(ctx)
    ctx.actions.write(script, _PYTHON_RUN.format(
        fsla_note = ": fsla from the candidate bundle's tree" if ctx.attr.fsla else "",
        fsla = _FSLA.format(root = _tree_root(ctx)) if ctx.attr.fsla else "",
        pythonpath = ":$fsla" if ctx.attr.fsla else "",
        venv = venv_line(env),
        module = ("-m " + shell.quote(ctx.attr.module)) if ctx.attr.module else "",
    ), is_executable = True)
    runfiles = env.runfiles.merge(ctx.runfiles(files = ctx.files._fsla)) if ctx.attr.fsla else env.runfiles
    return [DefaultInfo(executable = script, runfiles = runfiles)]

def _tree_root(ctx):
    """The bundle tree's root in the runfiles (`<repository>/tree/_main`), from one of its files' short path."""
    some = ctx.files._fsla[0].short_path.removeprefix("../")
    return some[:some.index("/tree/") + len("/tree/")] + "_main"

python_run = rule(
    implementation = _python_run_impl,
    executable = True,
    attrs = {
        "venv": VENV_ATTR,
        "module": attr.string(doc = "the module it runs; none runs the interpreter on the run's arguments"),
        "fsla": attr.bool(doc = "the run imports fsla: the candidate bundle's tree, on the path after this one"),
        "_fsla": attr.label(default = "@candidate//:tree"),
    },
    doc = "A run on an environment's interpreter in the checkout (`bazel run`; its arguments follow `--`), the checkout " +
          "importable, and the candidate fsla bundle's tree after it where the run imports fsla.",
)
