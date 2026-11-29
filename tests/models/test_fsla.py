"""The FSLA arms registry (`fsla_bench.models.fsla`): every build of a cell is the same layer, built only through
fla, and its state is read back off that layer. CPU only."""
from __future__ import annotations

import pytest
import torch

from fsla_bench.models import fsla as cells


def _params(module):
    return dict(module.named_parameters())


@pytest.mark.parametrize("wiring", sorted(cells.WIRINGS))
def test_the_mixer_and_the_bare_layer_are_the_same_layer(wiring):
    """zoology's mixer config and the bare fla layer build bit-identical parameters from one cell."""
    from zoology.mixers.fsla import FSLAMixer

    c = cells.cell(wiring, 64)
    torch.manual_seed(0)
    layer = cells.layer(c, hidden_size=128, num_heads=2, d_v=64)
    torch.manual_seed(0)
    config = cells.mixer_config(c, n_heads=2, d_v=64)
    mixer = FSLAMixer(d_model=128, layer_idx=0, **config["kwargs"])
    a, b = _params(layer), _params(mixer.layer)
    assert sorted(a) == sorted(b) and all(torch.equal(a[k], b[k]) for k in a)
    assert config["name"] == "zoology.mixers.fsla.FSLAMixer"


def test_a_cell_is_fslas_own_layer_with_the_wirings_routing():
    import fsla

    c = cells.cell("fsla-arm1-densread-sparsewrite", 256)
    layer = cells.layer(c, hidden_size=128, num_heads=2, d_v=64)
    assert type(layer.layer) is fsla.FSLA
    assert layer.topology.widths == (16, 16)
    assert layer.routing == c.routing == fsla.Routing(topology=(16, 16), write=(fsla.entmax(1.5), fsla.softmax()),
                                                      read=((fsla.softmax(), fsla.softmax()),), bias=True)


#: EACH ARM'S DOCUMENTED DEFINITION, stated apart from the registry's spelling: its levels outermost first, each
#: (write, read), the read `tied` where it IS the write side's routing on that level (one solve). These are the
#: definitions the arms were registered with in fsla's earlier level spellings (fsla 9d4763a9^,
#: fsla/routing/producer.py): `split_routing(alpha, sparse_duty="write")` is entmax(alpha) on the write and softmax on
#: the read, `sparse_duty="read"` the reverse; `dense_routing` softmax on both, untied; `tied_routing(activation)` the
#: activation's one solve, the read the write.
DEFINITIONS = {
    "fsla-arm1-densread-sparsewrite": [("entmax-1.5", "softmax"), ("softmax", "softmax")],
    "fsla-arm3-levelsplit": [("entmax-1.5", "softmax"), ("softmax", "entmax-1.5")],
    "fsla-d1-dense": [("softmax", "softmax")],
    "fsla-arm3-levelsplit-a2w": [("entmax-2", "softmax"), ("softmax", "entmax-1.5")],
    "fsla-d1-dense-tied": [("softmax", "tied")],
    "fsla-hybrid-tiedtop": [("entmax-1.5", "tied"), ("entmax-1.5", "softmax")],
}


def _named(entry) -> str:
    import fsla

    if type(entry) is type(fsla.tied()):
        return "tied"
    if isinstance(entry, fsla.SoftmaxActivation):
        return "softmax"
    assert isinstance(entry, fsla.EntmaxActivation), entry
    return f"entmax-{entry.alpha:g}"


def test_every_wiring_has_a_documented_definition():
    assert sorted(DEFINITIONS) == sorted(cells.WIRINGS)
    assert all(len(DEFINITIONS[w]) == depth for w, depth in cells.WIRINGS.items())


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("wiring", sorted(cells.WIRINGS))
def test_each_arms_routing_is_its_documented_definition(wiring, bias):
    """The built layer's routing, read off the layer: the widths, each level's write and read (split, dense or tied),
    one read head a write head, the projection's bias, and the projection's columns a write head -- every write level's
    width, every untied read level's, then the write gain's."""
    widths = (8, 8) if cells.WIRINGS[wiring] == 2 else (64,)
    built = cells.layer(cells.cell(wiring, 64, bias=bias), hidden_size=128, num_heads=2, d_v=64)
    topology = built.routing.topology
    assert topology.widths == widths and topology.G == 1
    assert [(_named(w), _named(r)) for w, r in zip(topology.write, topology.read[0], strict=True)] == DEFINITIONS[wiring]
    assert built.routing.bias is bias and (built.layer.route_bias is not None) is bias
    assert built.routing.gain is True and built.routing.gain_bias_init is None
    untied = sum(width for width, (_w, r) in zip(widths, DEFINITIONS[wiring], strict=True) if r != "tied")
    assert built.layer.route_W.shape == (2, sum(widths) + untied + built.routing.gain_columns, 128)
    assert built.layer.query_heads == 2 and built.layer.decay is None


def test_state_is_read_off_the_built_layer():
    for n in (16, 64, 256):
        layer = cells.layer(cells.cell("fsla-arm1-densread-sparsewrite", n), hidden_size=128, num_heads=4, d_v=64)
        assert cells.state_floats(layer) == (4 * n * 64, 4 * n)


def test_an_unknown_wiring_or_a_mismatched_width_is_refused():
    with pytest.raises(ValueError, match="wiring"):
        cells.Cell("fsla-arm9", (16,))
    with pytest.raises(ValueError, match="level"):
        cells.Cell("fsla-d1-dense", (8, 8))
