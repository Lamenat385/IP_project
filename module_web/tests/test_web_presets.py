from __future__ import annotations

import json

import pytest

from source.web.presets import PresetStore


def test_preset_store_lifecycle(tmp_path):
    path = tmp_path / "data" / "presets.json"
    store = PresetStore(path)
    assert store.list("searcher") == {}

    saved = store.save("searcher", "мой пресет", {"batch_min": 3, "dry_run": True})
    assert saved == {"мой пресет": {"batch_min": 3, "dry_run": True}}
    store.save("searcher", "второй", {"batch_min": 5})
    store.save("kb", "дерево", {"leaf_cap": 30})
    assert set(store.list("searcher")) == {"мой пресет", "второй"}
    assert store.list("kb") == {"дерево": {"leaf_cap": 30}}

    # overwrite existing preset with the same name
    store.save("searcher", "мой пресет", {"batch_min": 7})
    assert store.list("searcher")["мой пресет"] == {"batch_min": 7}

    # persisted to JSON and survives reload
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["searcher"]["мой пресет"]["batch_min"] == 7
    reloaded = PresetStore(path)
    assert reloaded.list("searcher") == store.list("searcher")
    assert reloaded.list("kb") == {"дерево": {"leaf_cap": 30}}

    assert store.delete("searcher", "второй") is True
    assert store.delete("searcher", "второй") is False
    assert set(store.list("searcher")) == {"мой пресет"}
    assert "второй" not in PresetStore(path).list("searcher")


def test_preset_store_validation_and_bad_file(tmp_path):
    path = tmp_path / "presets.json"
    path.write_text("{not json", encoding="utf-8")
    store = PresetStore(path)
    assert store.list("searcher") == {}

    with pytest.raises(ValueError):
        store.list("unknown")
    with pytest.raises(ValueError):
        store.save("unknown", "x", {})
    with pytest.raises(ValueError):
        store.save("searcher", "   ", {})
    with pytest.raises(ValueError):
        store.save("searcher", "x" * 100, {})
    with pytest.raises(ValueError):
        store.save("searcher", "ok", ["not", "a", "dict"])
    assert store.save("searcher", "  trimmed  ", {}) == {"trimmed": {}}
    assert store.list("searcher") == {"trimmed": {}}
    assert store.delete("searcher", "missing") is False

    # unknown scopes in a hand-edited file are ignored
    path.write_text(
        json.dumps({"searcher": {"ok": {"a": 1}, "bad": "x"}, "bogus": {"x": {}}}),
        encoding="utf-8",
    )
    reloaded = PresetStore(path)
    assert reloaded.list("searcher") == {"ok": {"a": 1}}
