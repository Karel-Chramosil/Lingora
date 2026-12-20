# Kvantizace fp32 -> int8 (QUInt8) pro ONNX Runtime Mobile
from onnxruntime.quantization import quantize_dynamic, QuantType
import os, glob

IN_DIR = "models/opus-mt-en-cs-onnx-v3"
OUT_DIR = "models/onnx-int8-v3"
os.makedirs(OUT_DIR, exist_ok=True)

# zkvantizuj encoder + decoder + decoder_with_past (merged nepotřebíme na mobilu)
for p in sorted(glob.glob(os.path.join(IN_DIR, "*_model.onnx"))):
    base = os.path.basename(p)
    if "merged" in base:
        continue
    name = base.replace(".onnx", "_int8.onnx")
    print("kvantizuji", base, "->", name)
    quantize_dynamic(p, os.path.join(OUT_DIR, name), weight_type=QuantType.QUInt8)

# zkopíruj config + tokenizer do výstupní složky (pro ORTModel test i pro Android)
import shutil
for f in ["config.json", "generation_config.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json"]:
    s = os.path.join(IN_DIR, f)
    if os.path.exists(s):
        shutil.copy(s, os.path.join(OUT_DIR, f))
shutil.copytree(os.path.join(IN_DIR, "tokenizer"), os.path.join(OUT_DIR, "tokenizer"), dirs_exist_ok=True)

for f in os.listdir(OUT_DIR):
    print(f, os.path.getsize(os.path.join(OUT_DIR, f)))
print("DONE")