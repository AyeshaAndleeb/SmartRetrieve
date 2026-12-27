import pytest

pytest.importorskip("huggingface_hub")
from smartretrieve.data import make_splits


def rows(n, source="any"):
    return [{"id": f"{source}-{i}", "group": str(i // 2), "source": source} for i in range(n)]


SIZES = {"train": 20, "validation": 10, "test": 20}


def test_splits_are_disjoint_by_id_and_group():
    splits = make_splits(rows(200), SIZES, seed=1)
    assert {k: len(v) for k, v in splits.items()} == SIZES
    for key in ("id", "group"):
        sets = [{r[key] for r in split} for split in splits.values()]
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])


def test_same_seed_same_splits_and_input_order_is_irrelevant():
    data = rows(200)
    assert make_splits(data, SIZES, 1) == make_splits(data[::-1], SIZES, 1)
    assert make_splits(data, SIZES, 1) != make_splits(data, SIZES, 2)


def test_test_set_does_not_depend_on_train_size():
    small = make_splits(rows(200), SIZES, 1)
    large = make_splits(rows(200), {**SIZES, "train": 40}, 1)
    assert small["test"] == large["test"]


def test_official_validation_questions_only_reach_our_test_split():
    splits = make_splits(rows(100, "train") + rows(100, "validation"), SIZES, 1)
    assert {r["source"] for r in splits["test"]} == {"validation"}
    assert {r["source"] for r in splits["train"] + splits["validation"]} == {"train"}


def test_too_few_rows_is_an_error():
    with pytest.raises(ValueError):
        make_splits(rows(10), SIZES, 1)
