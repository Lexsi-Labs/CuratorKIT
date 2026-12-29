"""`fixed` chunking ends at the window that reaches the end of the text."""

from __future__ import annotations

from curatorkit.connectors.pdf import PDFChunker


def test_fixed_chunks_end_at_the_window_that_reaches_the_end():
    # 5 words, windows of 5 with 2 overlap: the first window already holds everything.
    # A second chunk would hold only "d e", words the first chunk already has.
    blocks = [{"type": "paragraph", "text": "a b c d e", "page": 1}]
    chunks = PDFChunker(strategy="fixed", max_tokens=5, overlap_tokens=2).chunk(blocks)
    assert [c["text"] for c in chunks] == ["a b c d e"]


def test_fixed_chunks_keep_overlap_between_windows():
    blocks = [{"type": "paragraph", "text": "a b c d e f g", "page": 1}]
    chunks = PDFChunker(strategy="fixed", max_tokens=5, overlap_tokens=2).chunk(blocks)
    assert [c["text"] for c in chunks] == ["a b c d e", "d e f g"]
