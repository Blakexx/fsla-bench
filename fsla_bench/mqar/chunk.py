"""ONE CHUNK OF ONE MQAR CELL, a device action of the cell's chain (`bazel/private/mqar.bzl`), and the cell's ROW.

A cell (one `run_id` of a spec) trains as K chunks: chunk k trains epochs [(k-1)e, min(ke, E)) of the cell's E, from the
state chunk k-1 wrote -- the model, AdamW's and the cosine schedule's state, the epoch, the early stop, the best
accuracy and its model, and every RNG's state -- and writes the next state and the cell's metrics so far. Chunk 1
builds the cell as `chromatic_recall.launch.train` does (the seed, the model, its stats and forward FLOPs, the data) and,
in a chain, writes the data it generated as an output the later chunks read, so a dataset is made once, where the cell
trains; a one-chunk cell makes its data in its own scratch, so no dataset is ever written back. A
chain of K chunks trains the same weights as one run of E epochs (`tests/mqar/test_chunk.py`).

    python -m fsla_bench.mqar.chunk train --config C --run-id R --tier T --chunk k --of K --epochs-per-chunk e \\
        --out STATE --metrics METRICS [--data-out DATA | --data DATA --state STATE_IN --metrics-in METRICS_IN] \\
        [--timeout S]
    python -m fsla_bench.mqar.chunk row --config C --run-id R --tier T --metrics METRICS --out ROW

A REFUSAL -- an exception the cell raises building or training (fsla's own refusal of a pass it lacks, a config it
refuses) -- is the cell's outcome: the chunk exits 0 with the error in its metrics, every later chunk passes it on, and
the row says `ok: false`. A FAULT -- the device lost or out of memory, the chunk's own timeout -- exits non-zero, so
nothing is cached and the same command trains it again. On this machine's own platform a chunk takes the GPU lock
exclusive and caps its share of the card (`MEMORY_FRACTION`), since the card is shared with an interactive session;
where the platform holds the device (`FSLA_GPU_LOCK_HELD=platform`) it takes neither.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import sys
import tempfile
import threading
import time
from pathlib import Path

#: where the platform holds the device (an executor's backend sets it); else this machine's own platform
HELD = "FSLA_GPU_LOCK_HELD"
#: the share of this machine's card a chunk takes on its own platform
MEMORY_FRACTION = 0.65
#: what a fault is: the device lost or out of memory (an exit, never a cached outcome); any other exception is a refusal
FAULTS = ("CUDA error", "CUDA out of memory", "out of memory", "device-side assert", "NCCL")


class _Quiet:
    """The trainer's logger: the metrics are this program's output, never a service's."""

    def log(self, *_args, **_kwargs):
        return None


def _fault(ex: BaseException) -> bool:
    import torch

    return isinstance(ex, torch.cuda.OutOfMemoryError) or any(f in str(ex) for f in FAULTS)


def _where(ex: BaseException) -> list[str]:
    """Where a refusal was raised: its last frames, each `file:line in function`, paths inside the action's tree."""
    import traceback

    return [f"{f.filename.split('/tree/_main/')[-1].split('/site-packages/')[-1]}:{f.lineno} in {f.name}"
            for f in traceback.extract_tb(ex.__traceback__)[-6:]]


def _rng() -> dict:
    import numpy as np
    import torch

    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.random.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng(state: dict) -> None:
    import numpy as np
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    #: a generator's state is a CPU byte tensor whatever device the state was loaded onto
    torch.random.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def _device_held() -> contextlib.AbstractContextManager:
    """This machine's GPU lock exclusive and the memory cap, on this machine's own platform with a device; nothing where
    the platform holds the device or there is none."""
    import torch

    if os.environ.get(HELD) == "platform" or not torch.cuda.is_available():
        return contextlib.nullcontext()
    from fsla_devtools.locks.gpu import gpu_lock

    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
    return gpu_lock(mode="exclusive")


def _watchdog(seconds: int | None) -> None:
    """A fault past `seconds`: the chunk exits 124, nothing written counts."""
    if not seconds:
        return
    timer = threading.Timer(seconds, lambda: (print(f"CHUNK TIMEOUT after {seconds} s", file=sys.stderr, flush=True),
                                              os._exit(124)))
    timer.daemon = True
    timer.start()


def _model(language_model, cfg, device):
    """The cell's model, built on `device`: zoology's token embeddings default to `device="cuda"` (LMBackbone passes
    none), so a cell on a platform with no device builds them on the CPU, and nothing else of the model moves."""
    import zoology.model as zm

    if device == "cuda":
        return language_model(cfg.model)
    held = zm.TokenEmbeddings
    zm.TokenEmbeddings = lambda *args, **kwargs: held(*args, **{"device": device, **kwargs})
    try:
        return language_model(cfg.model)
    finally:
        zm.TokenEmbeddings = held


def _trainer(cfg, model, train_dl, test_dl, device):
    from chromatic_recall.launch import RecallTrainer

    return RecallTrainer(model=model, train_dataloader=train_dl, test_dataloader=test_dl, input_type=cfg.input_type,
                         max_epochs=cfg.max_epochs, learning_rate=cfg.learning_rate, weight_decay=cfg.weight_decay,
                         early_stopping_metric=cfg.early_stopping_metric,
                         early_stopping_threshold=cfg.early_stopping_threshold, slice_keys=cfg.slice_keys,
                         loss_type=cfg.loss_type, device=device, logger=_Quiet())


def train_chunk(cfg, *, chunk: int, of: int, per: int, out: Path, metrics_out: Path, data: Path,
                state_in: Path | None = None, metrics_in: Path | None = None) -> dict:
    """Train chunk `chunk` of `of` (`per` epochs each) of the cell `cfg`, its data in `data` (made there by chunk 1),
    from `state_in`; write the state into `out` and the metrics so far into `metrics_out`; return the metrics."""
    import torch
    from torch import nn, optim

    out.mkdir(parents=True, exist_ok=True)
    first, last = (chunk - 1) * per, min(chunk * per, cfg.max_epochs)
    metrics = json.loads(metrics_in.read_text()) if metrics_in else {"epochs": [], "chunks": [], "refused": None,
                                                                     "stopped": False, "best": None}
    began = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    done = metrics["refused"] or metrics["stopped"]
    if not done:
        try:
            _train(cfg, chunk=chunk, first=first, last=last, out=out, data=data, state_in=state_in, metrics=metrics,
                   device=device, nn=nn, optim=optim)
        except Exception as ex:  # noqa: BLE001 -- a refusal is the cell's outcome; a fault is re-raised
            if _fault(ex):
                raise
            metrics["refused"] = f"{type(ex).__name__}: {ex}"
            metrics["refused_at"] = _where(ex)
    if done and state_in is not None:
        for f in state_in.iterdir():
            (out / f.name).write_bytes(f.read_bytes())
    metrics["chunks"].append({"chunk": chunk, "of": of, "epochs": [first, last], "seconds": round(time.time() - began, 3),
                              "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                              "peak_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
                              "state_bytes": sum(f.stat().st_size for f in out.iterdir())})
    metrics_out.write_text(json.dumps(metrics, sort_keys=True))
    return metrics


def _train(cfg, *, chunk, first, last, out, data, state_in, metrics, device, nn, optim):
    import torch
    from chromatic_recall.launch import forward_flops, model_stats
    from zoology.data.utils import prepare_data
    from zoology.model import LanguageModel
    from zoology.utils import set_determinism

    cfg.data.cache_dir = str(data)
    set_determinism(cfg.seed)
    model = _model(LanguageModel, cfg, device)
    if chunk == 1:
        metrics["model_stats"] = model_stats(model, cfg)
        try:
            metrics["flops"] = forward_flops(model, cfg)
        except Exception as ex:  # noqa: BLE001 -- the profiler's failure is reported, never the cell's
            metrics["flops"] = {"forward_flops": None, "error": f"{type(ex).__name__}: {str(ex)[:200]}"}
    train_dl, test_dl = prepare_data(cfg.data)
    trainer = _trainer(cfg, model, train_dl, test_dl, device)
    model.to(device)
    trainer.loss_fn = nn.CrossEntropyLoss()
    trainer.optimizer = optim.AdamW(model.parameters(), lr=trainer.learning_rate, weight_decay=trainer.weight_decay)
    trainer.scheduler = optim.lr_scheduler.CosineAnnealingLR(trainer.optimizer, T_max=trainer.max_epochs, eta_min=0.0)
    best = metrics["best"]
    if state_in is not None:
        state = torch.load(state_in / "state.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        trainer.optimizer.load_state_dict(state["optimizer"])
        trainer.scheduler.load_state_dict(state["scheduler"])
        if (state_in / "best.pt").exists():
            (out / "best.pt").write_bytes((state_in / "best.pt").read_bytes())
        _set_rng(state["rng"])
    for epoch in range(first, last):
        t0 = time.time()
        trainer.train_epoch(epoch)
        t1 = time.time()
        got = trainer.test(epoch)
        metrics["epochs"].append({"epoch": epoch, "metrics": got, "train_seconds": round(t1 - t0, 3),
                                  "eval_seconds": round(time.time() - t1, 3)})
        acc = float(got.get("valid/accuracy", 0.0))
        if best is None or acc > best["accuracy"]:
            best = {"accuracy": acc, "epoch": epoch}
            torch.save({"model": model.state_dict(), "epoch": epoch, "valid_accuracy": acc}, out / "best.pt")
        if trainer.early_stopping_metric is not None and got[trainer.early_stopping_metric] > \
                trainer.early_stopping_threshold:
            metrics["stopped"] = True
            break
        trainer.scheduler.step()
    metrics["best"] = best
    torch.save({"model": model.state_dict(), "optimizer": trainer.optimizer.state_dict(),
                "scheduler": trainer.scheduler.state_dict(), "rng": _rng()}, out / "state.pt")


def row(cfg, run_id: str, metrics: dict) -> dict:
    """The cell's row from its last chunk's metrics: the fields the analysis reads (`analysis/graph.py`, the winners)."""
    from fsla_bench.mqar.build_configs import cell_state

    curve = []
    for e in metrics["epochs"]:
        m = e["metrics"]
        slices = {int(k.rsplit("-", 1)[1]): v for k, v in m.items() if k.startswith("valid/num_kv_pairs/accuracy-")}
        curve.append({"epoch": e["epoch"], "overall": m["valid/accuracy"], "slices": slices})
    pairs = [(e["epoch"], e["overall"]) for e in curve]
    best = max(curve, key=lambda e: e["overall"], default=None)
    slice_accs: dict = {}
    for e in curve:
        for kv, acc in e["slices"].items():
            slice_accs[kv] = max(slice_accs.get(kv, 0), acc)
    stats, flops = metrics.get("model_stats") or {}, metrics.get("flops") or {}
    out = {
        "run_id": run_id, "ok": metrics["refused"] is None, "error": metrics["refused"],
        "elapsed": round(sum(c["seconds"] for c in metrics["chunks"]), 3), "chunks": metrics["chunks"],
        **cell_state(cfg),
        "max_acc": max((a for _, a in pairs), default=0.0), "grok_ep": next((ep for ep, a in pairs if a >= 0.99), None),
        "epochs_run": max((ep for ep, _ in pairs), default=0), "stopped_early": metrics["stopped"],
        "valid_acc_curve": pairs, "epoch_curve": curve, "slice_accs": slice_accs,
        "slice_accs_final": curve[-1]["slices"] if curve else {}, "slice_accs_best": best["slices"] if best else {},
        "final_overall": curve[-1]["overall"] if curve else 0.0, "best_overall": best["overall"] if best else 0.0,
        "best_ep_idx": best["epoch"] if best else None,
        "n_params": stats.get("num_parameters"), "model_state_total": stats.get("state_size"),
        "fwd_flops": flops.get("forward_flops"), "flops_by_op": flops.get("flops_by_op"), "flops_batch": flops.get("batch"),
        "flops_seq": flops.get("seq_len"), "flops_error": flops.get("error"),
        "epoch_seconds": [e["train_seconds"] + e["eval_seconds"] for e in metrics["epochs"]],
    }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m fsla_bench.mqar.chunk", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("train", "row"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--tier", required=True, help="a tier of the spec the cell is in")
    ap.add_argument("--base", help="a seed confirmation's base cell (its manifest's), with --seed")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--chunk", type=int, default=1)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--epochs-per-chunk", type=int)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, required=True, help="train: the metrics it writes; row: the last chunk's")
    ap.add_argument("--data-out", type=Path, help="chunk 1: where it makes the cell's data")
    ap.add_argument("--data", type=Path, help="a later chunk: the data chunk 1 made")
    ap.add_argument("--state", type=Path, help="a later chunk: the state the chunk before wrote")
    ap.add_argument("--metrics-in", type=Path, help="a later chunk: the metrics the chunk before wrote")
    ap.add_argument("--timeout", type=int, help="seconds: past them the chunk exits 124")
    a = ap.parse_args(argv)
    from fsla_bench.mqar.build_configs import spec_cell

    cfg = spec_cell(a.config, a.run_id, a.tier, base=a.base, seed=a.seed)
    if a.what == "row":
        a.out.write_text(json.dumps(row(cfg, a.run_id, json.loads(a.metrics.read_text())), sort_keys=True))
        return 0
    if (a.chunk == 1 and a.of > 1) != (a.data_out is not None) or (a.chunk > 1) != (a.state is not None):
        ap.error("a chain's chunk 1 makes the data (--data-out); a later chunk reads it with the state before (--data, "
                 "--state); a one-chunk cell makes its data in its own scratch")
    _watchdog(a.timeout)
    with _device_held(), tempfile.TemporaryDirectory(prefix="mqar-data-") as scratch:
        got = train_chunk(cfg, chunk=a.chunk, of=a.of, per=a.epochs_per_chunk or cfg.max_epochs, out=a.out,
                          metrics_out=a.metrics, data=a.data_out or a.data or Path(scratch), state_in=a.state,
                          metrics_in=a.metrics_in)
    print(f"{a.run_id} chunk {a.chunk}/{a.of}: " + (f"refused -- {got['refused']}" if got["refused"] else
                                                   f"{len(got['epochs'])} epochs so far, best {got['best']}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
