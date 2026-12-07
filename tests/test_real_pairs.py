"""reid.train real-pair loading (E3): nested subsets per seed, all crops of the exit and its entrance passages."""
import json

from PIL import Image

from reid.real_pairs import comparisons, conditions
from reid.train import real_items, real_pairs


def make_run(tmp_path, n=10):
    labels, passages = {}, []
    for i in range(n):
        q, e = f"out_{i:02d}", f"in_{i:02d}"
        labels[q] = {"label": "match", "match": [e]}
        for pid in (q, e):
            d = tmp_path / "crops" / pid
            d.mkdir(parents=True)
            Image.new("RGB", (20, 10)).save(d / "D_0.jpg")
            passages.append({"id": pid, "crops": {"D": [f"{pid}/D_0.jpg"], "A": []}})
    labels["out_x"] = {"label": "none", "match": None}
    (tmp_path / "matches.json").write_text(json.dumps(labels))
    (tmp_path / "passages.json").write_text(json.dumps(passages))
    return tmp_path


def test_subsets_nested_and_seeded(tmp_path):
    run = make_run(tmp_path)
    small, big = real_pairs(run, 3, 0), real_pairs(run, 7, 0)
    assert small == big[:3]
    assert real_pairs(run, 7, 0) == big
    assert [q for q, _ in real_pairs(run, 10, 1)] != [q for q, _ in real_pairs(run, 10, 0)]
    assert all(q.startswith("out_") and q != "out_x" for q, _ in real_pairs(run, 10, 0))


def test_items_cover_exit_and_entrance(tmp_path):
    run = make_run(tmp_path)
    items = real_items(run, real_pairs(run, 2, 0), "D")
    assert len(items) == 4
    assert {uid for uid, _, _ in items} == {q for q, _ in real_pairs(run, 2, 0)}
    assert all(box == (0, 0, 20, 10) for _, _, box in items)


def test_plan_conditions(tmp_path):
    c = conditions(tmp_path)
    assert len(c) == 8 and all(len(v) == 5 for k, v in c.items() if k != "M1 (no training)")
    assert len(comparisons()) == 7
