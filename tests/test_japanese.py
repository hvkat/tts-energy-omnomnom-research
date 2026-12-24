import pytest

from omnomnom.evaluators.text import error_rates, pooled
from omnomnom.japanese import package_item, reading, split_text
from omnomnom.runner.evaluate import reference_for


@pytest.mark.parametrize("text", [
    "短い文。", "終わりの句点がない文", "本当！？はい。「そうです。」と言った。",
    "長い文が続きます。" * 50, "読点だけの、" * 60, "あ" * 400, "Hello。改行\nあり。"])
def test_split_text_keeps_everything(text):
    parts = split_text(text, 130)
    assert "".join(parts) == text
    assert all(0 < len(p) <= 130 for p in parts)


def test_split_text_prefers_sentence_ends():
    assert split_text("一つ目。二つ目。三つ目。", 8) == ["一つ目。二つ目。", "三つ目。"]


def test_no_wer_without_word_spaces():
    r = error_rates("アイウエ", "アイエ", words=False)
    assert r["wer"] is None and r["cer"] == 0.25
    assert pooled([r, r]) == {"wer": None, "cer": 0.25}


def test_reference_has_no_spaces():
    by_id = {"a": {"text": "はい。"}, "b": {"text": "いいえ。"}}
    row = {"prompt_ids": ["a", "b"], "language": "ja", "scenario": "concat", "chars": 7}
    assert reference_for(row, by_id) == "はい。いいえ。"


def test_package_item():
    assert package_item(("json", ("no_such_module_x", "re")))["cached"]
    it = package_item(("json", "no_such_module_x"))
    assert not it["cached"] and "no_such_module_x" in it["name"]


def test_reading_ignores_spelling():
    pytest.importorskip("pyopenjtalk")
    assert reading("三つの会議、九時に。") == reading("3つの会議 9時に") == reading("みっつの会議くじに") != ""
    assert reading("灯台です。") != reading("洞窟です。")
