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
    def test_every_comparison_session_spreads_its_entries_over_two_processes_of_each_bundle(self):
        manifests = sorted(Path(os.environ["SESSIONS"]).glob("*/measure/session_*.session.json"))
        self.assertTrue(manifests, "the gate builds no session program")
        for path in manifests:
            manifest = json.loads(path.read_text())
            self.assertEqual((manifest["mode"], manifest["processes_per_bundle"]), ("session", 2), path.name)
            named = re.sub(r"\.round\d+$", "", path.name.removesuffix(".program.session.json"))
            self.assertEqual(label_path(manifest["label"]).name, named)

    def test_every_round_of_a_session_is_a_program_of_its_own_and_the_rounds_are_all_there(self):
        """A session is its rounds' actions (`<session>.round<i>`, one round each, `first_round` its index), so a box lost
        under a round reruns that round alone; the session's rounds are numbered from 0 with none missing."""
        by_session: dict[str, list[int]] = {}
        for path in sorted(Path(os.environ["SESSIONS"]).glob("*/measure/session_*.session.json")):
            manifest = json.loads(path.read_text())
            name = path.name.removesuffix(".program.session.json")
            found = re.fullmatch(r"(.*)\.round(\d+)", name)
            self.assertIsNotNone(found, f"{name} is one action: a session is its rounds' actions")
            self.assertEqual((manifest["rounds"], manifest["first_round"]), (1, int(found.group(2))), name)
            by_session.setdefault(found.group(1), []).append(int(found.group(2)))
        for session, rounds in by_session.items():
            self.assertEqual(sorted(rounds), list(range(len(rounds))), session)
            self.assertGreater(len(rounds), 1, session)

    def test_every_session_and_memory_pass_is_stored_at_a_label_the_store_takes(self):
        labels = json.loads((Path(os.environ["LABELS"]) / "_main" / "measure" / "session_labels.json").read_text())
        self.assertTrue(any("@" in label.rpartition(":")[2] for label in labels), "no session over an arm with parameters")
        for label in labels:
            label_path(label)


if __name__ == "__main__":
    unittest.main()
