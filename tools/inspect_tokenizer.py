# Zjistí strukturu tokenizeru pro Kotlin BPE implementaci
import json
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-cs")
v = json.load(open("models/onnx-int8-v3/vocab.json", encoding="utf-8"))
print("vocab.json size:", len(v))
items = sorted(v.items(), key=lambda kv: kv[1])[:12]
print("first 12:", items)
print("Hello ->", tok("Hello")["input_ids"])
print("hello ->", tok("hello")["input_ids"])
print("HELLO ->", tok("HELLO")["input_ids"])
print("don't stop ->", tok("don't stop")["input_ids"])
print("decode [100,1276,3,651,22]:", tok.decode([100, 1276, 3, 651, 22]))
print("decode [100]:", tok.decode([100]))
print("decode [1276]:", tok.decode([1276]))
print("decode [3]:", tok.decode([3]))
print("decode [651]:", tok.decode([651]))
print("decode [22]:", tok.decode([22]))

# merge rules existují jen v SP? zkusíme source.spm přes sentencepiece
try:
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.Load("models/onnx-int8-v3/source.spm")
    print("SP source pieces:", sp.GetPieceSize())
    print("SP encode('Hello, world!'):", sp.Encode("Hello, world!"))
    print("SP encode('hello, world!'):", sp.Encode("hello, world!"))
    # merges neexponuje API, ale vocab ano:
    print("SP piece 100:", repr(sp.IdToPiece(100)))
    print("SP piece 1276:", repr(sp.IdToPiece(1276)))
    print("SP piece 3:", repr(sp.IdToPiece(3)))
except Exception as e:
    print("SP error:", e)