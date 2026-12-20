# Ověří hypotézu: s decoder_with_past (s past_key_values) ruční smyčka funguje.
# Zjistí přesné jména vstupů/výstupů pro Kotlin implementaci.
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

D = "models/onnx-int8-v3"
tok = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-cs")

enc = ort.InferenceSession(f"{D}/encoder_model_int8.onnx", providers=["CPUExecutionProvider"])
dec = ort.InferenceSession(f"{D}/decoder_with_past_model_int8.onnx", providers=["CPUExecutionProvider"])
print("dec_with_past inputs:")
for i in dec.get_inputs():
    print("  ", i.name, i.shape, i.type)
print("dec_with_past outputs:")
for o in dec.get_outputs():
    print("  ", o.name, o.shape, o.type)

def translate(text, max_new=48):
    ids = np.array([tok(text)["input_ids"]], dtype=np.int64)
    mask = np.ones_like(ids)
    hidden = enc.run(None, {"input_ids": ids, "attention_mask": mask})[0]

    # první krok: prázdná past (batch=1, hlavy=8, delka=0, head_dim=64)
    past = {}
    for l in range(6):
        for part in ["decoder.key", "decoder.value", "encoder.key", "encoder.value"]:
            past[f"past_key_values.{l}.{part}"] = np.zeros((1, 8, 0, 64), dtype=np.float32)
    cur = np.array([[2]], dtype=np.int64)  # BOS </s> = 2
    gen = []
    for _ in range(max_new):
        feed = {
            "input_ids": cur,
            "encoder_hidden_states": hidden,
            "encoder_attention_mask": mask,
        }
        feed.update(past)
        outs = dec.run(None, feed)
        # najdi logits výstup (3D: batch, seq, vocab)
        logits = None
        presents = {}
        for name, arr in zip([o.name for o in dec.get_outputs()], outs):
            a = np.asarray(arr)
            if a.ndim == 3 and a.shape[1] >= 1 and a.shape[2] > 1000:
                logits = a
            elif name.startswith("present") or ".key" in name or ".value" in name:
                presents[name] = a
        nxt = int(np.argmax(logits[0, -1, :]))
        if nxt == 2:
            break
        gen.append(nxt)
        cur = np.array([[nxt]], dtype=np.int64)
        past = presents  # další krok používá past z předchozího
    return tok.decode(gen, skip_special_tokens=True)

for t in ["Hello, how are you today?", "The weather is nice and we will go to the park.", "Thank you very much for your help."]:
    print("EN:", t)
    print("CZ:", translate(t))
print("DONE")