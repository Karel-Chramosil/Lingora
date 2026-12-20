# Ověření fp32 ONNX modelu: EN -> CZ (kontrola, zda je vina v int8 kvantizaci)
import onnxruntime as ort
import numpy as np, os
from transformers import AutoTokenizer

D = "models/opus-mt-en-cs-onnx-v2"

tok = AutoTokenizer.from_pretrained(D)
enc = ort.InferenceSession(os.path.join(D, "encoder_model.onnx"), providers=["CPUExecutionProvider"])
dec = ort.InferenceSession(os.path.join(D, "decoder_model.onnx"), providers=["CPUExecutionProvider"])
print("encoder inputs:", [i.name for i in enc.get_inputs()])
print("decoder inputs:", [i.name for i in dec.get_inputs()])

def translate(text, max_new=64):
    ids = np.array([tok(text)["input_ids"]], dtype=np.int64)
    mask = np.ones_like(ids)
    (hidden,) = enc.run(None, {"input_ids": ids, "attention_mask": mask})
    dec_ids = np.array([[2]], dtype=np.int64)
    for _ in range(max_new):
        outs = dec.run(None, {
            "input_ids": dec_ids,
            "encoder_hidden_states": hidden,
            "encoder_attention_mask": mask,
        })
        logits = outs[0]
        nxt = int(np.argmax(logits[0, -1, :]))
        if nxt == 2:
            break
        dec_ids = np.concatenate([dec_ids, [[nxt]]], axis=1)
    return tok.decode(dec_ids[0].tolist(), skip_special_tokens=True)

tests = [
    "Hello, how are you today?",
    "The weather is nice and we will go to the park.",
    "Thank you very much for your help.",
]
for t in tests:
    print("EN:", t)
    print("CZ:", translate(t))
print("DONE")