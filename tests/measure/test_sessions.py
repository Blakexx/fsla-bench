"""The bench's comparison sessions as the gate builds them (`//measure:gate`, the gate groups' session programs): every
session's manifest spreads each entry's calls over two processes of its bundle (`processes_per_bundle`, Blake
2026-11-30), so the verdict reads each pair beside its members' spread across processes, and none is a null gate.
`python -m unittest tests.measure.test_sessions` with `SESSIONS` the runfiles root holding the manifests."""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path


class Sessions(unittest.TestCase):
    def test_every_comparison_session_spreads_its_entries_over_two_processes_of_each_bundle(self):
        manifests = sorted(Path(os.environ["SESSIONS"]).glob("*/measure/session_*.session.json"))
        self.assertTrue(manifests, "the gate builds no session program")
        for path in manifests:
            manifest = json.loads(path.read_text())
            self.assertEqual((manifest["mode"], manifest["processes_per_bundle"]), ("session", 2), path.name)


if __name__ == "__main__":
    unittest.main()
