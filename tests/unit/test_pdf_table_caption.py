"""A table caption above the table body is kept (no PDF and no MinerU install needed)."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from curatorkit.connectors.pdf import PDFReader


@pytest.fixture
def fake_mineru(monkeypatch):
    """Just enough of MinerU's import surface for PDFReader._mineru_to_blocks."""
    names = {
        "mineru": types.ModuleType("mineru"),
        "mineru.backend": types.ModuleType("mineru.backend"),
        "mineru.backend.pipeline": types.ModuleType("mineru.backend.pipeline"),
        "mineru.backend.pipeline.pipeline_middle_json_mkcontent": types.ModuleType("m"),
        "mineru.utils": types.ModuleType("mineru.utils"),
        "mineru.utils.enum_class": types.ModuleType("e"),
    }
    names["mineru.backend.pipeline.pipeline_middle_json_mkcontent"].merge_para_with_text = (
        lambda block: block["text"]
    )
    names["mineru.utils.enum_class"].BlockType = SimpleNamespace(
        TITLE="title", TEXT="text", TABLE="table", TABLE_BODY="table_body",
        TABLE_CAPTION="table_caption", TABLE_FOOTNOTE="table_footnote",
    )
    names["mineru.utils.enum_class"].ContentType = SimpleNamespace(TABLE="table")
    for name, mod in names.items():
        monkeypatch.setitem(sys.modules, name, mod)


def test_table_caption_above_the_body_is_kept(fake_mineru):
    table = {
        "type": "table",
        "blocks": [
            {"type": "table_caption", "text": "Table 1: results"},  # before the body
            {
                "type": "table_body",
                "lines": [{"spans": [{"type": "table", "text": "a | b", "html": "<table/>"}]}],
            },
            {"type": "table_footnote", "text": "* p < 0.05"},
        ],
    }
    blocks = PDFReader._mineru_to_blocks(object(), [{"para_blocks": [table]}])
    assert blocks[0]["text"] == "a | b Table 1: results * p < 0.05"
