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

#: the run's first argument: the fsla checkout it imports, its library built (`bazel run //:library` there)
_FSLA = """fsla="${1:?the fsla checkout this run imports, its library built (bazel run //:library there)}"
shift
fsla="$(cd "${BUILD_WORKING_DIRECTORY:-.}" && cd "$fsla" && pwd)"
"""

def _python_run_impl(ctx):
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    env = environment(ctx)
    ctx.actions.write(script, _PYTHON_RUN.format(
        fsla_note = ": its first argument the fsla checkout it imports" if ctx.attr.fsla else "",
        fsla = _FSLA if ctx.attr.fsla else "",
        pythonpath = ":$fsla" if ctx.attr.fsla else "",
        venv = venv_line(env),
        module = ("-m " + shell.quote(ctx.attr.module)) if ctx.attr.module else "",
    ), is_executable = True)
    return [DefaultInfo(executable = script, runfiles = env.runfiles)]

python_run = rule(
    implementation = _python_run_impl,
    executable = True,
    attrs = {
        "venv": VENV_ATTR,
        "module": attr.string(doc = "the module it runs; none runs the interpreter on the run's arguments"),
        "fsla": attr.bool(doc = "the run imports fsla: its first argument is the fsla checkout, on the path after this " +
                                "one (both hold a `declare.py`)"),
    },
    doc = "A run on an environment's interpreter in the checkout (`bazel run`; its arguments follow `--`), the checkout " +
          "importable, and a fsla checkout after it where the run imports fsla.",
)
