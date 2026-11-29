"""The bench's MQAR records (`fsla_bench.results`) on a temporary store root, and the manifests' chunk plan
(`fsla_bench.mqar.cells`). A grid's store target keeps one sample a row at its label (`@fsla_bench//mqar:<grid>`,
`<grid>.<tier>`, `<grid>.<arch>...`); the readers (`fsla_bench.mqar.analysis.graph._load_rows`, and
`fsla_bench.mqar.winners.pick_winners`, the winners the seed confirmation's manifest takes) read every label of one
config, the newest ok row per run id, and never a refused cell's. A chunk holds as many epochs as fill the spec's chunk
length at its expected epoch, and its timeout is twice its expected length, never under the floor.
`python -m unittest tests.results.test_records`"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from fsla_devtools.results import Store

from fsla_bench.mqar import cells
from fsla_bench.mqar.analysis.graph import _load_rows
from fsla_bench.mqar.winners import pick_winners
from fsla_bench.results import MQAR, grid_of

RID = "grid-routed-dense-nc64_L128_st100_lr1e-3_s0-base"


class Records(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "records"

    def put(self, label: str, row: dict, inputs: str = "a") -> None:
        path = Path(self._tmp.name) / f"{row['run_id']}.json"
        path.write_text(json.dumps(row))
        Store(MQAR + label, self.root).put({"source": f"//mqar:{label}.rows", "file": path.name, "inputs": {"x": inputs}},
                                          output_file=path, provenance={"run": "r"})

    def plant(self):
        self.put("graph_grid", {"run_id": RID, "ok": True, "max_acc": 0.25})
        self.put("graph_grid.sm_90a.decoupling", {"run_id": RID, "ok": True, "max_acc": 0.75}, inputs="b")  #: newer
        self.put("graph_grid.reuse", {"run_id": "grid-routed-x-nc8_L64_st8_lr1e-3_s0-base", "ok": False,
                                      "error": "AttributeError: fsla spells no split_routing"})
        self.put("canonical", {"run_id": "grid-mha-y", "ok": True, "max_acc": 0.5})

    def test_a_label_names_its_grid(self):
        self.assertEqual(grid_of(MQAR + "graph_grid.sm_90a.decoupling"), "graph_grid")
        self.assertEqual(grid_of(MQAR + "canonical"), "canonical")

    def test_the_graph_reads_every_label_of_its_config_the_newest_ok_row_per_run_id(self):
        self.plant()
        self.assertEqual(_load_rows("graph_grid", self.root), [{"run_id": RID, "ok": True, "max_acc": 0.75}])
        self.assertEqual(_load_rows("presence_grid", self.root), [])

    def test_the_seed_confirmation_reads_every_mqar_config(self):
        self.plant()
        self.assertEqual(pick_winners(root=self.root), {RID, "grid-mha-y"})
        self.assertEqual(pick_winners({"grid-mha-y"}, root=self.root), {"grid-mha-y"})


class ChunkPlan(unittest.TestCase):
    @staticmethod
    def cell(epochs=40, examples=20_000, batch=64, length=128):
        data = SimpleNamespace(batch_size=batch, train_configs=[SimpleNamespace(num_examples=examples,
                                                                                input_seq_len=length)])
        return SimpleNamespace(max_epochs=epochs, data=data)

    def test_a_chunk_fills_the_chunk_length_and_its_timeout_is_twice_its_expected_length(self):
        graph = {**cells.DEFAULTS, "epoch_seconds": 300}
        plan = cells._plan(self.cell(), None, graph)
        self.assertEqual((plan["chunk_epochs"], plan["chunks"], plan["timeout_s"]), (9, 5, 2 * 9 * 300))

    def test_a_spec_s_chunk_epochs_win_and_a_short_cell_is_one_chunk_under_the_floor(self):
        plan = cells._plan(self.cell(epochs=4), 2, {**cells.DEFAULTS, "epoch_seconds": 1.0})
        self.assertEqual((plan["chunk_epochs"], plan["chunks"], plan["timeout_s"]), (2, 2, cells.TIMEOUT_FLOOR_S))
        whole = cells._plan(self.cell(examples=640), None, cells.DEFAULTS)
        self.assertEqual((whole["chunks"], whole["epoch_seconds"]), (1, round(10 * cells.SEC_PER_STEP_L128, 3)))

    def test_a_graph_block_naming_another_setting_is_refused(self):
        with self.assertRaisesRegex(ValueError, "timeout_s"):
            cells.graph_settings({"project_name": "x", "graph": {"timeout_s": 3300}})


if __name__ == "__main__":
    unittest.main()
