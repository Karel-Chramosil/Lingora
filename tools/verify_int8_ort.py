# Vygeneruje tokenizer.json (vocab + merges) do onnx-int8-v3 a ověří int8 překlad přes ORTModel
from transformers import AutoTokenizer
from optimum.onnxruntime import ORTModelForSeq2SeqLM

SRC = "Helsinki-NLP/opus-mt-en-cs"
D = "models/onnx-int8-v3"

tok = AutoTokenizer.from_pretrained(SRC)
tok.save_pretrained(D)  # napíše tokenizer.json + tokenizer_config do D

ort_model = ORTModelForSeq2SeqLM.from_pretrained(D, provider="CPUExecutionProvider")
tests = [
    "Hello, how are you today?",
    "The weather is nice and we will go to the park.",
    "Thank you very much for your help.",
    "This is a test of offline translation on a mobile phone.",
]
print("=== ONNX int8 (ORTModel) ===")
for t in tests:
    ids = tok(t, return_tensors="pt").input_ids
    out = ort_model.generate(ids, num_beams=1, max_new_tokens=64)
    print("EN:", t)
    print("CZ:", tok.decode(out[0], skip_special_tokens=True))
print("DONE")