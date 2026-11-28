import pytest

from lstm_textgen.tokenizer import UNK, BaseTokenizer, CharTokenizer, WordTokenizer, build_tokenizer


def test_char_roundtrip():
    text = "Hello, world!\nBye."
    tok = CharTokenizer.fit(text)
    assert tok.decode(tok.encode(text)) == text
    assert tok.vocab_size == len(set(text))


def test_char_unknown_chars_are_dropped():
    tok = CharTokenizer.fit("abc")
    assert tok.decode(tok.encode("abzc")) == "abc"


def test_word_roundtrip_and_unk():
    tok = WordTokenizer.fit("the cat sat. the dog sat.", lowercase=True)
    assert tok.vocab[0] == UNK
    assert tok.decode(tok.encode("The cat sat.")) == "the cat sat."
    ids = tok.encode("the zebra")
    assert ids[1] == tok.stoi[UNK]


def test_word_min_freq():
    tok = WordTokenizer.fit("a a a b", min_freq=2)
    assert "a" in tok.stoi and "b" not in tok.stoi


@pytest.mark.parametrize("kind", ["char", "word"])
def test_save_load(tmp_path, kind):
    tok = build_tokenizer("some text, here!", kind)
    tok.save(tmp_path / "tok.json")
    loaded = BaseTokenizer.load(tmp_path / "tok.json")
    assert type(loaded) is type(tok)
    assert loaded.vocab == tok.vocab


def test_unknown_kind():
    with pytest.raises(ValueError):
        build_tokenizer("x", "bpe")
