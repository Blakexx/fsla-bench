"""A cell's chain of chunks (`fsla_bench.mqar.chunk`) on the chain smoke's cell, on the CPU.

- Two chunks of two epochs train the weights one chunk of four does, bit for bit, with the same metrics: the state a
  chunk hands on (the model, AdamW's and the schedule's state, every RNG's) is the whole of the run.
- A cell that raises is refused: its metrics say why, a later chunk passes the refusal on, and its row is `ok: false`.
- The CPU's intra-op threads are one: a CPU reduction's bits are the thread count's (probed: whole and chained runs
  at 8 and 4 threads differ in 9 weights, at 8 and 8 in none), and a CI runner's count is not the bit-for-bit claim's
  to depend on (CI run 46800343626, whole and chained differing in 12 weights, passed on its rerun).
- A fault (the device lost) is no refusal: it is raised, so the chunk exits non-zero and nothing is cached.
`bazel test //:tests_mqar --repo_env=FSLA_CANDIDATE=PATH --test_filter=test_chunk`"""
from __future__ import annotations

import copy
import json

import pytest
import torch

from fsla_bench.mqar import chunk
from fsla_bench.mqar.build_configs import spec_cells


@pytest.fixture(autouse=True)
def one_intra_op_thread():
    """The bits a CPU reduction returns follow the thread count it is split by: one thread, the same bits in every run."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def cfg():
    configs, _ = spec_cells("chain_smoke")
    return configs[0]


def _train(cfg, tmp, name, k, of, per, before=None, data=None):
    return chunk.train_chunk(copy.deepcopy(cfg), chunk=k, of=of, per=per, out=tmp / name, metrics_out=tmp / f"{name}.json",
                             data=data or tmp / f"{name}.data", state_in=before and tmp / before,
                             metrics_in=before and tmp / f"{before}.json")


def test_two_chunks_train_the_weights_one_does_bit_for_bit(cfg, tmp_path):
    one = _train(cfg, tmp_path, "one", 1, 1, 4)
    _train(cfg, tmp_path, "a", 1, 2, 2)
    two = _train(cfg, tmp_path, "b", 2, 2, 2, before="a", data=tmp_path / "a.data")
    assert one["refused"] is None and two["refused"] is None
    whole = torch.load(tmp_path / "one" / "state.pt", weights_only=False)
    chained = torch.load(tmp_path / "b" / "state.pt", weights_only=False)
    assert whole["model"].keys() == chained["model"].keys()
    assert [k for k in whole["model"] if not torch.equal(whole["model"][k], chained["model"][k])] == []
    assert [e["metrics"] for e in one["epochs"]] == [e["metrics"] for e in two["epochs"]]
    assert [e["epoch"] for e in two["epochs"]] == [0, 1, 2, 3]
    assert one["best"] == two["best"]


def test_a_refusal_is_the_cells_outcome_and_a_fault_is_raised(cfg, tmp_path, monkeypatch):
    def refuse(*_args, **_kwargs):
        raise NotImplementedError("fsla builds no backward here")

    monkeypatch.setattr(chunk, "_train", refuse)
    first = _train(cfg, tmp_path, "a", 1, 2, 2)
    assert first["refused"] == "NotImplementedError: fsla builds no backward here"
    second = _train(cfg, tmp_path, "b", 2, 2, 2, before="a", data=tmp_path / "a.data")
    assert second["refused"] == first["refused"] and len(second["chunks"]) == 2
    row = chunk.row(cfg, cfg.run_id, json.loads((tmp_path / "b.json").read_text()))
    assert (row["ok"], row["error"]) == (False, first["refused"])

    def lose(*_args, **_kwargs):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    monkeypatch.setattr(chunk, "_train", lose)
    with pytest.raises(RuntimeError, match="CUDA error"):
        _train(cfg, tmp_path, "c", 1, 1, 4)
