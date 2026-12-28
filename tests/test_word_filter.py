"""Readout word filter: tokens with no letter or digit are left out of the ranking (J++ Lens rule)."""

import pytest
import torch

from vibecheck import word_filter


def test_only_tokens_without_a_letter_or_digit_are_hidden(tiny_tokenizer):
    mask = word_filter.non_word_mask(tiny_tokenizer, 128)
    hidden = {tiny_tokenizer.decode([i]) for i in range(100) if mask[i]}
    assert {",", ".", " ", "\n"} <= hidden
    ids = tiny_tokenizer("aZ7", add_special_tokens=False)["input_ids"]
    assert not mask[ids].any()
    assert mask[110:].all()  # output rows with no token behind them


def test_letters_of_any_script_are_words():
    class Tok:
        words = ["\u597d", "\u00e9t\u00e9", "\u3002", " ,", "7", ""]

        def __len__(self):
            return len(self.words)

        def decode(self, ids):
            return self.words[ids[0]]

    assert word_filter.non_word_mask(Tok(), 7).tolist() == [False, False, True, True, False, True, True]


def test_hidden_tokens_give_up_their_places_and_the_input_is_not_changed():
    logits = torch.tensor([[5.0, 4.0, 3.0, 2.0]])
    out = word_filter.words_only(logits, torch.tensor([True, True, False, False]))
    assert out.topk(2).indices.tolist() == [[2, 3]]
    assert logits.tolist() == [[5.0, 4.0, 3.0, 2.0]]


def test_a_looked_for_token_may_not_be_hidden():
    with pytest.raises(ValueError, match="hidden"):
        word_filter.require_visible([0, 2], torch.tensor([False, False, True]))
