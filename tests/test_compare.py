import json

from rcpaper.compare import compare


def _dump(tmp_path, name, obj):
    p = tmp_path / name
    p.write_text(json.dumps(obj))
    return p


def test_identical(tmp_path):
    a = _dump(tmp_path, "a.json", {"x": [1.0, 2.0], "ok": True})
    d = compare(a, a)
    assert d.within(0, 0) and d.leaves == 3


def test_tolerance_is_elementwise(tmp_path):
    a = _dump(tmp_path, "a.json", {"big": 1000.0, "small": 1e-9})
    b = _dump(tmp_path, "b.json", {"big": 1000.001, "small": 2e-9})
    d = compare(a, b)
    assert d.within(1e-6, 1e-5)
    assert not d.within(0, 1e-7)


def test_verdict_change_is_a_mismatch(tmp_path):
    a = _dump(tmp_path, "a.json", {"H1": True, "v": 1.0})
    b = _dump(tmp_path, "b.json", {"H1": False, "v": 1.0})
    d = compare(a, b)
    assert d.mismatches == ["/H1: True vs False"] and not d.within(1, 1)


def test_structure_change_is_a_mismatch(tmp_path):
    a = _dump(tmp_path, "a.json", {"rows": [1, 2]})
    b = _dump(tmp_path, "b.json", {"rows": [1, 2, 3], "extra": 0})
    d = compare(a, b)
    assert len(d.mismatches) == 2


def test_jsonl(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text('{"a": 1}\n\n{"a": 2}\n')
    assert compare(p, p).leaves == 2


def test_redacted_hash_strings_match_through_aliases(tmp_path):
    old, new = "a" * 64, "b" * 64
    (tmp_path / "s.json").write_text(json.dumps({"hashes": {"f": old}, "x": 1.0}))
    (tmp_path / "r.json").write_text(json.dumps({"hashes": {"f": new}, "x": 1.0}))
    assert not compare(tmp_path / "s.json", tmp_path / "r.json").within(0, 0)
    assert compare(tmp_path / "s.json", tmp_path / "r.json", aliases={old: new}).within(0, 0)
