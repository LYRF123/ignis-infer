"""Byte-level BPE corpus shared by the tokenizer golden commands."""

import random
import unicodedata

CASES = (
    "", "Hello world", "  hello", "a  ", "x  \n  y", "a\r\nb", "\tfoo", " 123",
    "I'm here", "DON'T", "'S", "'ſ", "'Re 'Ve 'LL 'D", "they're we've I'll he'd",
    "don’t", "hello!!!\n", " \t ", "\n\n\n", "\r\n\t\n  ", " \r \n a ",
    "a\u00a0b", "a\u3000b", "a\u200bb", "a\u2028b", "a\u0085b", "a\u2029b",
    "\u1680\u2000\u202f\u205f ", "\x0b\x0c\t", "a\t\tb", "a\0b",
    "12345", "3.14159", "１２３", "٣٤٥", "2²¹Ⅳ⑫", "-123.01e+23", "a0b01C002",
    "你好世界", "你好，世界！ 123", "日本語のテストです", "안녕하세요 세계",
    "ภาษาไทย", "مرحبا بالعالم", "שלום עולם", "café", "cafe\u0301",
    "\u212b, A\u030a, Å", "\u1100\u1161", "e\u0301\u0323", "αβΓΔ",
    "🙂", " 🙂🙂x", "👩🏽‍💻", "👩‍👩‍👧‍👦", "🇫🇷 🇨🇳", "a\u200db",
    "def f(x):\n    return x**2\n", "std::vector<int> xs{1,2,3};", "printf(\"%s\\n\", text);",
    "#!/usr/bin/env bash\r\necho \"ok\"\n", "name=value\t# comment",
    "<|im_start|>user\nhi<|im_end|>", "<|endoftext|>", "<|begin_of_text|>",
    "<|im_start|><|im_end|><|endoftext|>", "x<|begin_of_text|>y",
    "<|reserved_special_token_1|><|reserved_special_token_10|>",
    "<a><ab><abc> <|im_start| <|im_start|>", "!!!!\n\n   ", "\n 123\n",
    "/../a////b", "a/\nb", "a!\r\n!!\n", "a" * 5000,
)


def fuzz_cases(seed=7, n=1000):
    rng = random.Random(seed)
    alphabet = tuple(
        chr(cp) for cp in range(0x110000)
        if unicodedata.category(chr(cp)) not in {"Cn", "Cs"}
    )
    frequent = "abcdefghijklmnopqrstuvwxyz0123456789 \t\r\n!'ſ🙂中\u0301"
    for _ in range(n):
        yield "".join(
            rng.choice(frequent if rng.randrange(3) == 0 else alphabet)
            for _ in range(rng.randrange(1, 100))
        )
