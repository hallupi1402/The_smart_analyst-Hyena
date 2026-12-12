from backend.app.core.retrieval.sparse_vector import encode_sparse


def test_sparse_vector_preserves_vietnamese_and_financial_values() -> None:
    vector = encode_sparse("Doanh thu công nghệ tăng 13,7% trong năm 2025")

    assert vector is not None
    assert len(vector.indices) == len(vector.values)
    assert len(set(vector.indices)) == len(vector.indices)
    assert all(value > 0 for value in vector.values)


def test_sparse_vector_is_stable_and_empty_for_empty_text() -> None:
    first = encode_sparse("Lợi nhuận sau thuế 2025")
    second = encode_sparse("Lợi nhuận sau thuế 2025")

    assert first == second
    assert encode_sparse("") is None
