"""THE BENCH'S MEASUREMENTS, declared from its groups (`@bench_groups//:groups.bzl`, `fsla_bench/measure/groups.py`) over
the fsla bundles (`@candidate`, `@reference`: fsla-devtools' `bundle` tag) and the bench's own attention reference.

Each session and memory pass is a DEVICE SESSION (fsla-devtools' `device_session`): `bazel build` of it
measures it on the platform its needs (`TIMING_NEEDS`) route it to, its worker holding what they name, and its store step
stores it at its own label.

For each group and each arm set it times together, ONE SESSION (`session_<group>_<arms>`) over every bundle's entry of
those arms on the group's cells and the attention reference's, the candidate's clock reader proving the clock, each
entry's calls spread over `PROCESSES` processes of its bundle and pooled, so every pair the session compares carries
its members' spread across processes and the verdict refuses a difference under it; one MEMORY pass a group
(`memory_<group>`). An FSLA arm is a label: an arm the candidate does not export
fails this package's analysis (audit D4); a reference contributes the entries it exports, since a commit may predate an
arm. For each diff surface both bundles export and this bench holds a rule for (`RULES`), one verdict across the two
commits (`diff_<surface>`), its gate and its store; they are manual, run on purpose (`bazel test //measure:diffs`),
since a verdict produces both commits' sides. A verdict over a side on the device is a DEVICE ACTION (`DEVICE_SIDE_NEEDS`),
built on the platform those needs route it to. Which bundle is the reference for a ratio is chosen when the records are
read (`python -m fsla_devtools.results verdict --reference @reference`).
"""

load("@bench_groups//:groups.bzl", "GATE", "GROUPS")
load("@candidate//:exports.bzl", CANDIDATE = "ENTRIES")
load("@fsla_cells//:cells.bzl", "CELLS")
load("@reference//:exports.bzl", REFERENCE = "ENTRIES")
load("//bazel:defs.bzl", "device_session", "diff_test", "diff_verdict", "results_store", "timing_entry")

#: WHAT A SESSION NEEDS of its platform (Blake, 2026-11-29: measurements declare their needs like tests): a timing
#: session and a memory pass the timing architecture and the device to themselves. None needs a clock lock
#: (each runs at the card's own clocks, which it records), and none reads the counters
TIMING_NEEDS = ["sm_90a", "gpu_exclusive"]

#: THE PROCESSES A COMPARISON SPREADS EACH ENTRY'S CALLS OVER (Blake, 2026-11-30: the bench's 2 and more): each bundle's
#: entries run in this many processes of it, their calls pooled, and a cross-bundle difference no larger than the
#: members' spread across those processes is refused by the verdict (fsla-devtools' `processes_per_bundle`)
PROCESSES = 2

#: THE ROUNDS OF A SESSION and the ACTIONS they run in (fsla-devtools' `device_session`: one action times `ROUNDS` rounds x
#: `REPS` reps of every member interleaved on one box, its setup paid once; Blake, 2026-12-03: one action): the verdict's
#: per-round ratios are over the rounds. `ACTIONS = k` would split them over k independent actions, k setups
ROUNDS = 8
REPS = 11
ACTIONS = 1

#: WHAT A VERDICT OVER A SIDE ON THE DEVICE NEEDS of its platform (fsla-devtools' `diff_verdict(needs)`: a device action,
#: routed as a device test is): the architecture fsla builds its kernels for, the hopper's alone
DEVICE_SIDE_NEEDS = ["sm_90a"]

#: the fsla bundles a session holds, by their repositories
BUNDLES = {"@candidate": CANDIDATE, "@reference": REFERENCE}

#: THE RULES A SURFACE IS COMPARED UNDER ACROSS COMMITS. The oracle is BIT-IDENTICAL: both commits run fp64 on identical
#: inputs, so a rewrite that only nearly reproduces the old one has changed the definition. The producer is
#: SUPPORT-EQUAL: its declared purpose was to replace a bisection with a closed form, so agreement to 1e-13 is the result
#: and the support set is the claim with teeth. The carry kernel's is per slot at twice the reassociation its commit
#: measured, which no commit states yet: it has no rule here until one does.
RULES = {
    "oracle": ("bit-identical", {}),
    "producer": ("support-equal", {"rtol": 0.0, "atol": 1e-13}),
}

def _qkv(group):
    return [c for c in group["cells"] if CELLS[c]["kind"] == "qkv"]

def _flash_arms(group):
    """The attention reference's arms a group times: `flash`, and the group's own (`flash@T=...`), with parameters."""
    return dict([("flash", {})] + [(arm, params) for arm, params in group["flash_arms"]])

def flash_entries():
    """The attention reference on every QKV cell a group names it on, an entry an arm and a cell."""
    declared = {}
    for group in GROUPS.values():
        for arm, params in _flash_arms(group).items():
            for cell in _qkv(group):
                declared["%s_%s" % (arm, cell)] = (arm, params, cell)
    for name, (_arm, params, cell) in sorted(declared.items()):
        timing_entry(
            name = name,
            cells = ["@fsla_cells//:" + cell],
            executor = "fsla_bench.measure.attention:flash",
            params = params,
        )

def _fsla_members(bundle, entries, arm, cells):
    return ["%s//:%s" % (bundle, name) for name, e in sorted(entries.items())
            if e["kind"] == "timed" and e["params"].get("arm") == arm and e["cells"][0] in cells]

def _members(group, arms):
    flash, members = _flash_arms(group), []
    for arm in arms:
        if arm in flash:
            members += [":%s_%s" % (arm, cell) for cell in _qkv(group)]
            continue
        if not [e for e in CANDIDATE.values() if e["params"].get("arm") == arm]:
            fail("group %s times %s, which the candidate exports no entry of" % (group["name"], arm))
        for bundle, entries in BUNDLES.items():
            members += _fsla_members(bundle, entries, arm, group["cells"])
    return members

def sessions():
    """Each group's sessions and its memory pass; `gate`, the gate's groups' sessions; `session_labels`, the label every
    session and memory pass is stored at."""
    gate, labels = [], []
    for name, group in sorted(GROUPS.items()):
        everyone = []
        for arms in group["together"]:
            members = _members(group, arms)
            if not members:
                continue
            target = "%s_%s" % (name, "+".join(arms))
            device_session(
                name = "session_" + target,
                clock = "@candidate//:clock",
                entries = members,
                needs = TIMING_NEEDS,
                processes_per_bundle = PROCESSES,
                rounds = ROUNDS,
                reps = REPS,
                actions = ACTIONS,
            )
            labels.append("session_" + target)
            everyone += [m for m in members if m not in everyone]
            if name in GATE:
                #: the session's action programs, every bundle built (its measurement is the device actions', never the gate's)
                gate += [":session_%s%s.program" % (target, ".action%d" % i if ACTIONS > 1 else "") for i in range(ACTIONS)]
        if everyone:
            device_session(
                name = "memory_" + name,
                entries = everyone,
                memory = True,
                needs = TIMING_NEEDS,
            )
            labels.append("memory_" + name)
    native.filegroup(
        name = "gate",
        srcs = gate,
    )

    #: THE STORED LABELS, every session's and memory pass's (`@<workspace>//measure:<name>`), which a test holds to the
    #: store's form: a group's arm with parameters is part of its session's name
    native.genrule(
        name = "session_labels",
        outs = ["session_labels.json"],
        cmd = "cat > $@ <<'EOF'\n%s\nEOF" % json.encode(["@%s//%s:%s" % (native.module_name(), native.package_name(), n)
                                                              for n in labels]),
    )

def diffs():
    """Each surface both bundles export a side of, compared under `RULES`: its verdict, its gate and its store."""
    tests = []
    for name, side in sorted(CANDIDATE.items()):
        surface = name.removeprefix("side_")
        if side["kind"] != "side" or surface not in RULES or name not in REFERENCE:
            continue
        strategy, params = RULES[surface]
        diff_verdict(
            name = "diff_" + surface,
            left = "@candidate//:" + name,
            minimum = len(side["cells"]),
            needs = DEVICE_SIDE_NEEDS if side["device"] else [],
            params = params,
            right = "@reference//:" + name,
            strategy = strategy,
            tags = ["manual"],
        )
        diff_test(
            name = "diff_%s_test" % surface,
            tags = ["manual"],
            verdict = ":diff_" + surface,
        )
        results_store(
            name = "store_diff_" + surface,
            src = ":diff_" + surface,
            tags = ["manual"],
        )
        tests.append(":diff_%s_test" % surface)
    native.test_suite(
        name = "diffs",
        tags = ["manual"],
        tests = tests,
    )
