import html
import ftfy
import regex as re
from transformers import AutoTokenizer


def _clean_whitespace(text):
    text = html.unescape(html.unescape(ftfy.fix_text(text))).strip()
    return re.sub(r"\s+", " ", text).strip()


class HuggingfaceTokenizer:
    def __init__(self, name, seq_len=None, clean=None, **kwargs):
        assert clean in (None, "whitespace", "lower")
        self.name = name
        self.seq_len = seq_len
        self.clean = clean
        self.tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
        self.vocab_size = self.tokenizer.vocab_size

    def __call__(self, sequence, **kwargs):
        return_mask = kwargs.pop("return_mask", False)
        kw = {"return_tensors": "pt"}
        if self.seq_len is not None:
            kw.update({"padding": "max_length", "truncation": True, "max_length": self.seq_len})
        kw.update(kwargs)
        if isinstance(sequence, str):
            sequence = [sequence]
        if self.clean == "whitespace":
            sequence = [_clean_whitespace(u) for u in sequence]
        elif self.clean == "lower":
            sequence = [_clean_whitespace(u).lower() for u in sequence]
        ids = self.tokenizer(sequence, **kw)
        if return_mask:
            return ids.input_ids, ids.attention_mask
        return ids.input_ids
