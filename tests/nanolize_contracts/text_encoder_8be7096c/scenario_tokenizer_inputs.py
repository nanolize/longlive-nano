"""Inputs of HuggingfaceTokenizer whose results are recorded on the original."""
import os
from pathlib import Path

from wan.modules import HuggingfaceTokenizer

REPO = Path(__file__).resolve().parents[3]
WAN_MODELS = Path(os.environ.get("LONGLIVE_WAN_MODELS", REPO / "wan_models")).expanduser().resolve()

PATH = str(WAN_MODELS / "Wan2.1-T2V-1.3B" / "google" / "umt5-xxl")


def both(tok, text, **kwargs):
    ids, mask = tok(text, return_mask=True, **kwargs)
    return [ids.tolist(), mask.tolist()]


def scenario_whitespace_clean_tabs_and_newlines():
    return both(HuggingfaceTokenizer(PATH, seq_len=8, clean="whitespace"), "\ta dog\n\n runs\tfast  ")


def scenario_whitespace_clean_doubly_escaped_html():
    return both(HuggingfaceTokenizer(PATH, seq_len=8, clean="whitespace"), "cats &amp;lt; dogs")


def scenario_lower_clean_mixed_case_batch():
    return both(HuggingfaceTokenizer(PATH, seq_len=5, clean="lower"), ["A CAT", "Hello Big World And More"])


def scenario_canonicalize_punctuation_and_underscores():
    return both(HuggingfaceTokenizer(PATH, seq_len=8, clean="canonicalize"), "It's_a (big) DOG -- really?!")


def scenario_canonicalize_only_punctuation():
    return both(HuggingfaceTokenizer(PATH, seq_len=3, clean="canonicalize"), "?!...")


def scenario_no_seq_len_batch_of_equal_lengths():
    return both(HuggingfaceTokenizer(PATH), ["a cat", "a dog"])


def scenario_no_seq_len_empty_string_without_special_tokens():
    return HuggingfaceTokenizer(PATH)("", add_special_tokens=False).tolist()


def scenario_seq_len_two_long_text_then_short_text():
    tok = HuggingfaceTokenizer(PATH, seq_len=2)
    return [tok("hello big world").tolist(), tok("a").tolist(), tok("hello big world").tolist()]


def scenario_clean_mode_not_in_the_list():
    return HuggingfaceTokenizer(PATH, clean="strip")
