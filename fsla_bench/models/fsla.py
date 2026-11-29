"""THE FSLA ARMS: every FSLA cell fsla-bench measures, as fsla's own declaration, built only through fla.

A WIRING is one routing level per entry, outermost first, each a `(write, read)` pair of fsla's own objects: the write
side's activation (`fsla.softmax()`, `fsla.entmax(alpha)`) and the read side's, or `fsla.tied()` where the read IS the
write side's routing on that level (one solve). A CELL is a wiring at a state count N: every level's width (the uniform
factorization b**D = N unless widths are given) and the route projection's `bias`, declared as one
`fsla.Routing(topology=widths, write=..., read=(...,), bias=...)` with one read head: the routing `fsla.FSLA`'s v1 layer
takes, beside hidden_size, num_heads, d_v and layer_idx. Every bench builds a cell one way -- `mixer_config` for
zoology's MQAR model, `layer` for a bare fla layer -- and reads a built cell's state back off the layer
(`state_floats`), never from a formula.

What fsla refuses (a configuration outside its built envelope, a prefill before its carry is built, training before its
backward) refuses through every one of these builds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

#: The wirings, by name to their depth (levels, outermost first). The first three are the canonical MQAR slate; the rest
#: are the variants a grid axis asks for (the alpha-2 write split, the tied spelling, the depth hybrid). Each is spelled
#: in fsla's objects only when a cell is built (`levels`), so a grid with no FSLA arm imports no fsla object.
WIRINGS: dict[str, int] = {
    "fsla-arm1-densread-sparsewrite": 2,
    "fsla-arm3-levelsplit": 2,
    "fsla-d1-dense": 1,
    "fsla-arm3-levelsplit-a2w": 2,
    "fsla-d1-dense-tied": 1,
    "fsla-hybrid-tiedtop": 2,
}


def levels(wiring: str) -> tuple[tuple[object, object], ...]:
    """The wiring's levels, outermost first, each `(write activation, read entry)` in fsla's own objects."""
    import fsla

    def sparse_write(alpha):
        return fsla.entmax(alpha), fsla.softmax()

    sparse_read = (fsla.softmax(), fsla.entmax(1.5))
    dense = (fsla.softmax(), fsla.softmax())
    return {
        "fsla-arm1-densread-sparsewrite": (sparse_write(1.5), dense),
        "fsla-arm3-levelsplit": (sparse_write(1.5), sparse_read),
        "fsla-d1-dense": (dense,),
        "fsla-arm3-levelsplit-a2w": (sparse_write(2.0), sparse_read),
        "fsla-d1-dense-tied": ((fsla.softmax(), fsla.tied()),),
        "fsla-hybrid-tiedtop": ((fsla.entmax(1.5), fsla.tied()), sparse_write(1.5)),
    }[wiring]


CANONICAL_WIRINGS = ("fsla-arm1-densread-sparsewrite", "fsla-arm3-levelsplit", "fsla-d1-dense")


class NoSpelling(ValueError):
    """A wiring has no spelling at this state count (a D-level wiring at an N with no uniform b**D = N)."""


def uniform_widths(depth: int, n: int) -> tuple[int, ...]:
    """The widths (b,) * depth with b**depth == n, or NoSpelling."""
    b = round(n ** (1.0 / depth))
    for candidate in (b - 1, b, b + 1):
        if candidate >= 2 and candidate ** depth == n:
            return (candidate,) * depth
    raise NoSpelling(f"N={n} has no uniform {depth}-level factorization b**{depth}")


@dataclass(frozen=True)
class Cell:
    """A wiring at concrete widths, with the route projection's bias: its `routing`, the `fsla.Routing` it declares."""

    wiring: str
    widths: tuple[int, ...]
    bias: bool = True
    routing: object = field(init=False)

    def __post_init__(self) -> None:
        if self.wiring not in WIRINGS:
            raise ValueError(f"unknown FSLA wiring {self.wiring!r}; expected one of {sorted(WIRINGS)}")
        if len(self.widths) != WIRINGS[self.wiring]:
            raise ValueError(f"{self.wiring} has {WIRINGS[self.wiring]} level(s); widths {self.widths} have "
                             f"{len(self.widths)}")
        import fsla

        write, read = zip(*levels(self.wiring), strict=True)
        object.__setattr__(self, "routing", fsla.Routing(topology=tuple(int(w) for w in self.widths), write=write,
                                                         read=(read,), bias=self.bias))

    @property
    def n(self) -> int:
        return math.prod(self.widths)

    def layer_kwargs(self) -> dict:
        """fla.layers.FSLA's routing argument, fsla's declaration as its JSON so a config can carry it."""
        from fla.layers.fsla import encode

        return {"routing": encode(self.routing)}


def cell(wiring: str, n: int, *, widths=None, bias: bool = True) -> Cell:
    """`wiring` at state count `n`: the given widths (which must multiply to n) or the uniform factorization."""
    depth = WIRINGS.get(wiring, 0)
    if widths is None:
        widths = (int(n),) if depth == 1 else uniform_widths(depth, int(n))
    elif math.prod(widths) != int(n):
        raise ValueError(f"widths {list(widths)} multiply to {math.prod(widths)}, not N={n}")
    return Cell(wiring, tuple(int(w) for w in widths), bias=bias)


def layer(c: Cell, *, hidden_size: int, num_heads: int, d_v: int, layer_idx: int = 0):
    """The cell as a bare fla FSLA layer."""
    from fla.layers.fsla import FSLA

    return FSLA(hidden_size=hidden_size, num_heads=num_heads, d_v=d_v, layer_idx=layer_idx, **c.layer_kwargs())


def mixer_config(c: Cell, *, n_heads: int, d_v: int) -> dict:
    """The cell as zoology's sequence-mixer config (`zoology.mixers.fsla.FSLAMixer` over fla)."""
    return {"name": "zoology.mixers.fsla.FSLAMixer", "kwargs": {"n_heads": n_heads, "d_v": d_v, **c.layer_kwargs()}}


def state_floats(module) -> tuple[int, int]:
    """(content, overhead) recurrent floats per layer, read off a built FSLA layer or mixer: content is H * N * d_v,
    the matched capacity axis; overhead is the rest (the mass column), reported beside it."""
    stats = module.get_stats() if hasattr(module, "get_stats") else module.layer.get_stats()
    content = stats["n_heads"] * stats["num_chunks"] * stats["d_v"]
    return content, stats["state_floats"] - content
