# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import html
import string

import ftfy
import regex as re
from transformers import AutoTokenizer

__all__ = ['HuggingfaceTokenizer']

_NO_PUNCTUATION = str.maketrans('', '', string.punctuation)


def basic_clean(text):
    return html.unescape(html.unescape(ftfy.fix_text(text))).strip()


def whitespace_clean(text):
    return re.sub(r'\s+', ' ', text).strip()


def canonicalize(text, keep_punctuation_exact_string=None):
    text = text.replace('_', ' ')
    if keep_punctuation_exact_string:
        text = keep_punctuation_exact_string.join(
            part.translate(_NO_PUNCTUATION) for part in text.split(keep_punctuation_exact_string))
    else:
        text = text.translate(_NO_PUNCTUATION)
    return whitespace_clean(text.lower())


class HuggingfaceTokenizer:

    def __init__(self, name, seq_len=None, clean=None, **kwargs):
        assert clean in (None, 'whitespace', 'lower', 'canonicalize')
        self.name = name
        self.seq_len = seq_len
        self.clean = clean
        self.tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
        self.vocab_size = self.tokenizer.vocab_size

    def __call__(self, sequence, **kwargs):
        return_mask = kwargs.pop('return_mask', False)
        options = {'return_tensors': 'pt'}
        if self.seq_len is not None:
            options.update(padding='max_length', truncation=True, max_length=self.seq_len)
        options.update(kwargs)

        if isinstance(sequence, str):
            sequence = [sequence]
        if self.clean:
            sequence = [self._clean(text) for text in sequence]
        encoded = self.tokenizer(sequence, **options)
        if return_mask:
            return encoded.input_ids, encoded.attention_mask
        return encoded.input_ids

    def _clean(self, text):
        if self.clean == 'canonicalize':
            return canonicalize(basic_clean(text))
        if self.clean in ('whitespace', 'lower'):
            text = whitespace_clean(basic_clean(text))
            if self.clean == 'lower':
                text = text.lower()
        return text
