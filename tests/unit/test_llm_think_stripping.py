"""Thinking-block stripping in LiteLLMBackend._postprocess."""

import warnings

import pytest

from curatorkit.llm.litellm import LiteLLMBackend


@pytest.fixture
def post():
    backend = LiteLLMBackend.__new__(LiteLLMBackend)
    backend.model = "test/model"
    backend._thinking_warned = True  # the warning is not under test
    return backend._postprocess


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("plain answer", "plain answer"),
        ('<think>plan</think>\n{"a": 1}', '{"a": 1}'),
        ('<think>{"a": 1}</think>', '{"a": 1}'),  # answer only inside the block
        ('plan with no opening tag</think>\n{"a": 1}', '{"a": 1}'),
        ('{"a": 1}</think>', '{"a": 1}'),  # close-only, answer only inside
        ("answer first <think>late</think> tail", "answer first tail"),
        # LFM2.5 shape: reasoning, then the closing tag ending its line.
        ('The user wants JSON.\n</think>\n\n{"a": 1}', '{"a": 1}'),
        # A mention of the tag mid-line is answer text, not a thinking block.
        (
            '{"text": "close the block with </think> then answer"}',
            '{"text": "close the block with </think> then answer"}',
        ),
        (
            "Use the </think> token to end reasoning. Answer: 42",
            "Use the </think> token to end reasoning. Answer: 42",
        ),
    ],
)
def test_postprocess(post, text, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert post(text) == expected
