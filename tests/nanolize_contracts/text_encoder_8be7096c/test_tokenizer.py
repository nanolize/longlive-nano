"""HuggingfaceTokenizer with the umT5 tokenizer files of the Wan weights."""
import pytest
import torch

from wan.modules import HuggingfaceTokenizer
from wan.modules.tokenizers import HuggingfaceTokenizer as HuggingfaceTokenizerDirect

PATH = ("/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/shyang/nanolize-work/weights/wan_models/"
        "Wan2.1-T2V-1.3B/google/umt5-xxl")


def test_package_and_module_export_the_same_class():
    assert HuggingfaceTokenizer == HuggingfaceTokenizerDirect


def test_plain_tokenizer_returns_ids_with_end_token():
    tok = HuggingfaceTokenizer(PATH)
    ids = tok("a cat")
    assert isinstance(ids, torch.Tensor)
    assert ids.dtype == torch.int64
    assert ids.tolist() == [[289, 6283, 1]]
    assert tok("hello world").tolist() == [[154424, 3914, 1]]
    assert tok(["hello world"]).tolist() == [[154424, 3914, 1]]
    assert tok("").tolist() == [[1]]
    assert tok("你好，世界").tolist() == [[273, 4635, 2199, 356, 4503, 1]]
    # the same call again gives the same ids
    assert tok("a cat").tolist() == [[289, 6283, 1]]


def test_without_clean_text_is_tokenized_as_given():
    tok = HuggingfaceTokenizer(PATH)
    assert tok("  a   cat \n").tolist() == [[289, 6283, 273, 3, 1]]
    assert tok("A Cat &amp; a dog").tolist() == [[320, 8313, 579, 4996, 338, 289, 6833, 1]]
    assert tok("Hello, World_Foo!").tolist() == [[23231, 275, 3435, 359, 49357, 304, 332, 1]]


def test_return_mask_and_keyword_arguments_reach_the_tokenizer():
    tok = HuggingfaceTokenizer(PATH)
    result = tok(["a cat", "hello big world"], padding=True, return_mask=True)
    assert len(result) == 2
    ids, mask = result
    assert ids.tolist() == [[289, 6283, 1, 0], [154424, 6075, 3914, 1]]
    assert mask.tolist() == [[1, 1, 1, 0], [1, 1, 1, 1]]
    assert mask.dtype == torch.int64
    assert tok("a cat", add_special_tokens=False).tolist() == [[289, 6283]]
    assert tok("a cat", return_tensors=None) == [[289, 6283, 1]]
    assert tok("a cat", return_mask=False).tolist() == [[289, 6283, 1]]
    with pytest.raises(ValueError):
        tok(["a cat", "hello big world"])
    with pytest.raises(ValueError):
        tok(5)


def test_seq_len_pads_and_truncates():
    tok = HuggingfaceTokenizer(PATH, seq_len=4, clean="whitespace")
    ids, mask = tok(["a cat", "hello big world and more"], return_mask=True, add_special_tokens=True)
    assert ids.tolist() == [[289, 6283, 1, 0], [154424, 6075, 3914, 1]]
    assert mask.tolist() == [[1, 1, 1, 0], [1, 1, 1, 1]]
    assert tok("").tolist() == [[1, 0, 0, 0]]
    # keyword arguments of a call replace what seq_len sets
    assert tok("hello big world and more", max_length=3).tolist() == [[154424, 6075, 1]]
    assert tok("a", padding=False).tolist() == [[289, 1]]
    assert tok("hello big world and more", truncation=False, padding=False).tolist() == [
        [154424, 6075, 3914, 333, 1106, 1]]
    one = HuggingfaceTokenizer(PATH, seq_len=1)
    assert one("a cat").tolist() == [[1]]
    assert one("").tolist() == [[1]]


CASES = ["  A   Cat \n", "A Cat &amp;amp; a_dog!", "Hello, World_Foo! one two three four five",
         "ｆｕｌｌ ｗｉｄｔｈ", "&lt;b&gt;"]


@pytest.mark.parametrize("clean, expected", [
    (None, [([320, 8313, 273, 3, 1, 0], [1, 1, 1, 1, 1, 0]),
            ([320, 8313, 579, 4996, 338, 1], [1, 1, 1, 1, 1, 1]),
            ([23231, 275, 3435, 359, 49357, 1], [1, 1, 1, 1, 1, 1]),
            ([273, 214015, 101993, 58969, 58969, 1], [1, 1, 1, 1, 1, 1]),
            ([579, 2118, 338, 485, 695, 1], [1, 1, 1, 1, 1, 1])]),
    ("whitespace", [([320, 8313, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0]),
                    ([320, 8313, 579, 289, 359, 1], [1, 1, 1, 1, 1, 1]),
                    ([23231, 275, 3435, 359, 49357, 1], [1, 1, 1, 1, 1, 1]),
                    ([2988, 23315, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0]),
                    ([1335, 485, 926, 1, 0, 0], [1, 1, 1, 1, 0, 0])]),
    ("lower", [([289, 6283, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0]),
               ([289, 6283, 579, 289, 359, 1], [1, 1, 1, 1, 1, 1]),
               ([154424, 275, 3914, 359, 197988, 1], [1, 1, 1, 1, 1, 1]),
               ([2988, 23315, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0]),
               ([1335, 485, 926, 1, 0, 0], [1, 1, 1, 1, 0, 0])]),
    ("canonicalize", [([289, 6283, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0]),
                      ([289, 6283, 289, 6833, 1, 0], [1, 1, 1, 1, 1, 0]),
                      ([154424, 3914, 157955, 1249, 2816, 1], [1, 1, 1, 1, 1, 1]),
                      ([2988, 23315, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0]),
                      ([748, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0])]),
])
def test_clean_modes(clean, expected):
    tok = HuggingfaceTokenizer(PATH, seq_len=6, clean=clean)
    for text, (want_ids, want_mask) in zip(CASES, expected):
        ids, mask = tok(text, return_mask=True)
        assert ids.tolist() == [want_ids], text
        assert mask.tolist() == [want_mask], text
    assert len(expected) == len(CASES)
    assert tok("").tolist() == [[1, 0, 0, 0, 0, 0]]


@pytest.mark.parametrize("clean", ["upper", "", "Whitespace"])
def test_unknown_clean_mode_is_refused(clean):
    with pytest.raises(AssertionError):
        HuggingfaceTokenizer(PATH, clean=clean)
