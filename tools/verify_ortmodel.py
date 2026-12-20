# Ověření správnou cestou: ORTModelForSeq2SeqLM (optimum manages the generate loop)
import os
from optimum.onnxruntime import ORTModelForSeq2SeqLM
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

D = "models/opus-mt-en-cs-onnx-v3"
tests = [
    "Hello, how are you today?",
    "The weather is nice and we will go to the park.",
    "Thank you very much for your help.",
]

# 1) reference: PyTorch Marian (ze zdroje na HF)
pt = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-cs")
tok = AutoTokenizer.from_pretrained(D)
print("=== PyTorch reference ===")
for t in tests:
    ids = tok(t, return_tensors="pt").input_ids
    out = pt.generate(ids, num_beams=1, max_new_tokens=64)
    print("EN:", t)
    print("CZ:", tok.decode(out[0], skip_special_tokens=True))

# 2) ONNX fp32 přes ORTModel
ort_model = ORTModelForSeq2SeqLM.from_pretrained(D, provider="CPUExecutionProvider")
print("=== ONNX fp32 (ORTModel) ===")
for t in tests:
    ids = tok(t, return_tensors="pt").input_ids
    out = ort_model.generate(ids, num_beams=1, max_new_tokens=64)
    print("EN:", t)
    print("CZ:", tok.decode(out[0], skip_special_tokens=True))
print("DONE")