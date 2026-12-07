"""coerce_vectors — defensive normalization of stored embedding blobs.

Guards the malformed-scalar rows that crash naive centroid/cohesion math
('cannot get array length of a scalar') seen on the live review queue.
"""

from __future__ import annotations

from legtrack_media.speakers.embeddings import EMBEDDING_DIM, coerce_vectors


def _vec(val: float = 0.1) -> list[float]:
    return [val] * EMBEDDING_DIM


def test_none_and_scalar_return_empty() -> None:
    assert coerce_vectors(None) == []
    assert coerce_vectors(3.14) == []      # the live malformed-scalar row
    assert coerce_vectors("nope") == []
    assert coerce_vectors({}) == []


def test_single_flat_vector_is_wrapped() -> None:
    out = coerce_vectors(_vec(0.5))
    assert len(out) == 1
    assert len(out[0]) == EMBEDDING_DIM
    assert out[0][0] == 0.5


def test_list_of_vectors_passes_through() -> None:
    assert len(coerce_vectors([_vec(0.1), _vec(0.2)])) == 2


def test_wrong_dimension_dropped() -> None:
    assert coerce_vectors([[1.0, 2.0, 3.0]]) == []
    assert coerce_vectors([_vec(), [1.0, 2.0]]) == [_vec()]


def test_non_finite_dropped() -> None:
    nan_vec = _vec()
    nan_vec[0] = float("nan")
    inf_vec = _vec()
    inf_vec[1] = float("inf")
    assert coerce_vectors([nan_vec, inf_vec]) == []
    good = _vec(0.3)
    assert coerce_vectors([nan_vec, good]) == [good]


def test_ints_coerced_to_floats() -> None:
    out = coerce_vectors([[1] * EMBEDDING_DIM])
    assert out == [[1.0] * EMBEDDING_DIM]
    assert isinstance(out[0][0], float)
