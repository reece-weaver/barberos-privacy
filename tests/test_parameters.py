"""Catalogue invariants."""
from authoring_engine.parameters.catalogue import PARAMETERS, by_category, by_id, count, CATEGORIES
from authoring_engine.parameters.connections import build_connection_graph


def test_catalogue_size_meets_minimum():
    assert count() >= 800
    assert count() == len(PARAMETERS)


def test_unique_ids():
    ids = [p.id for p in PARAMETERS]
    assert len(ids) == len(set(ids))


def test_every_parameter_has_description():
    for p in PARAMETERS:
        assert p.description, f"empty description for {p.id}"


def test_every_parameter_validates_its_default():
    for p in PARAMETERS:
        if p.value_type == "string":
            assert isinstance(p.default, str)
            continue
        if p.value_type == "list":
            assert isinstance(p.default, (list, tuple))
            continue
        assert p.validate(p.default), f"{p.id}: default {p.default!r} fails own validation"


def test_categories_are_organized():
    assert len(CATEGORIES) >= 18
    for c in CATEGORIES:
        assert by_category(c), f"empty category: {c}"


def test_by_id_round_trip():
    sample = PARAMETERS[0]
    assert by_id(sample.id) is sample


def test_connection_graph_builds():
    g = build_connection_graph(PARAMETERS)
    # Sanity: each parameter touches >= 1 neighbor on average across the graph.
    assert g.edge_count() >= count()


def test_connection_graph_includes_explicit_implications():
    g = build_connection_graph(PARAMETERS)
    nbrs = dict(g.neighbors("structure.pov"))
    assert "structure.pov_distance" in nbrs
    assert nbrs["structure.pov_distance"] >= 0.85
