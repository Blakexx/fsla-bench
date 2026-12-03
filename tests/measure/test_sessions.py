"""The bench's comparison sessions as the gate builds them (`//measure:gate`, the gate groups' session programs): every
session's manifest spreads each entry's calls over two processes of its bundle (`processes_per_bundle`, Blake
2026-11-30), so the verdict reads each pair beside its members' spread across processes, and each is stored at a label
the store takes (a session's name holds its arms' parameters: `flash@decode,h=256x4`).
`python -m unittest tests.measure.test_sessions` with `SESSIONS` and `LABELS` the runfiles root holding the manifests and
the labels' list (`//measure:session_labels`)."""
from __future__ import annotations

import json
import os
import re
import unittest
from pathlib import Path

from fsla_devtools.results.store import label_path


class Sessions(unittest.TestCase):
    def test_the_baseline_is_named_per_run_and_no_commit_is_pinned_for_it(self):
        """T410 (Blake 2026-12-03): no reference fsla commit is pinned to move; a run names its baseline
        (`FSLA_BASELINE`: a checkout or a full sha), and none is the head of fsla's master."""
        module = (Path(__file__).resolve().parents[2] / "MODULE.bazel").read_text()
        bundles = {name: call for name, call in re.findall(r'environment\.bundle\(\s*name = "(\w+)",(.*?)\n\)', module, re.S)}
        self.assertEqual(sorted(bundles), ["baseline", "candidate"])
        self.assertIn('worktree_env = "FSLA_BASELINE"', bundles["baseline"])
        self.assertIn('ref = "master"', bundles["baseline"])
        self.assertNotIn("commit =", bundles["baseline"])

    def test_every_comparison_session_spreads_its_entries_over_two_processes_of_each_bundle(self):
        manifests = sorted(Path(os.environ["SESSIONS"]).glob("*/measure/session_*.session.json"))
        self.assertTrue(manifests, "the gate builds no session program")
        for path in manifests:
            manifest = json.loads(path.read_text())
            self.assertEqual((manifest["mode"], manifest["processes_per_bundle"]), ("session", 2), path.name)
            named = path.name.removesuffix(".program.session.json")
            self.assertEqual(label_path(manifest["label"]).name, named)

    def test_every_session_is_one_action_of_eight_rounds(self):
        """A session is one action (`actions = 1`: one setup) timing 8 rounds x 11 reps (Blake, 2026-12-03)."""
        for path in sorted(Path(os.environ["SESSIONS"]).glob("*/measure/session_*.session.json")):
            manifest = json.loads(path.read_text())
            self.assertNotRegex(path.name, r"\.action\d+\.", "a session is not split over actions")
            self.assertEqual((manifest["rounds"], manifest["reps"], manifest["first_round"]), (8, 11, 0), path.name)

    def test_every_session_and_memory_pass_is_stored_at_a_label_the_store_takes(self):
        labels = json.loads((Path(os.environ["LABELS"]) / "_main" / "measure" / "session_labels.json").read_text())
        self.assertTrue(any("@" in label.rpartition(":")[2] for label in labels), "no session over an arm with parameters")
        for label in labels:
            label_path(label)


if __name__ == "__main__":
    unittest.main()
