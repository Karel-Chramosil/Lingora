# Ověření int8 ONNX modelu: EN -> CZ překlad přes ONNX Runtime
import onnxruntime as ort
import numpy as np, json, os

D = "models/opus-mt-en-cs-onnx-v2"
I = "models/onnx-int8"

# tokenizer: Marian BPE přes tokenizer.json (vygenerovaný níže z transformers)
from transformers import AutoTokenizer
tok_fast = AutoTokenizer.from_pretrained(D)
tok_fast.save_pretrained(os.path.join(I, "tokenizer"))
tj = json.loads(tok_fast.backend_tokenizer.__repr__ and "{}") if False else None
with open(os.path.join(I, "tokenizer", "tokenizer.json"), encoding="utf-8") as f:
    tj = json.load(f)
vocab = tj["model"]["vocab"]
merges = tj["model"]["merges"]
merge_ranks = {m: i for i, m in enumerate(merges)}

def bpe_encode(word):
    symbols = list(word)
    if len(symbols) < 2:
        return symbols
    pairs = {(symbols[i], symbols[i+1]) for i in range(len(symbols)-1)}
    while pairs:
        best = min(pairs, key=lambda p: merge_ranks.get(" ".join(p), 10**9))
        if best not in merge_ranks:
            break
        a, b = best
        out = []
        i = 0
        while i < len(symbols):
            if i < len(symbols)-1 and symbols[i] == a and symbols[i+1] == b:
                out.append(a + " " + b); i += 2
            else:
                out.append(symbols[i]); i += 1
        symbols = out
        pairs = {(symbols[i], symbols[i+1]) for i in range(len(symbols)-1)}
    return symbols

def tokenize(text):
    ids = [0]  # </s>
    for word in text.split():
        for s in bpe_encode(word):
            if s in vocab:
                ids.append(vocab[s])
            else:
                ids.append(vocab.get("<unk>", 1))
    ids.append(2)  # </s>
    return ids

def detokenize(ids):
    sp = tj["model"].get("unk_token", "<unk>")
    toks = []
    for i in ids:
        if i in (0, 2):
            continue
        # najít token podle id
        pass
    return ""

id2tok = {v: k for k, v in vocab.items()}

def decode(ids):
    toks = [id2tok.get(int(i), "<unk>") for i in ids if int(i) not in (0, 2)]
    text = "".join(toks)
    # BPE spojení: nahradit "x y" -> "xy" podle merges? Marian target BPE亦然
    return text.replace("@@ ", "").replace(" ", "")

enc = ort.InferenceSession(os.path.join(I, "encoder_model_int8.onnx"), providers=["CPUExecutionProvider"])
dec = ort.InferenceSession(os.path.join(I, "decoder_model_int8.onnx"), providers=["CPUExecutionProvider"])

def translate(text, max_new=64):
    ids = tokenize(text)
    inp = np.array([ids], dtype=np.int64)
    mask = np.ones_like(inp)
    (enc_out,) = enc.run(None, {"input_ids": inp, "attention_mask": mask})
    dec_ids = np.array([[2]], dtype=np.int64)  # </s> start
    for _ in range(max_new):
        dec_inp = dec_ids
        dec_mask = np.ones_like(dec_inp)
        outs = dec.run(None, {
            "input_ids": dec_inp,
            "attention_mask": dec_mask,
            "encoder_hidden_states": enc_out,
            "encoder_attention_mask": mask,
        })
        logits = outs[0] if isinstance(outs, (list, tuple)) else outs
        nxt = int(np.argmax(logits[0, -1, :]))
        if nxt == 2:
            break
        dec_ids = np.concatenate([dec_ids, [[nxt]]], axis=1)
    return decode(dec_ids[0].tolist())

tests = [
    "Hello, how are you today?",
    "The weather is nice and we will go to the park.",
    "Thank you very much for your help.",
]
for t in tests:
    print("EN:", t)
    print("CZ:", translate(t))