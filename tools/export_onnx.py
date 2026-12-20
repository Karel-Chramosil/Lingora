# Export opus-mt-en-cs do ONNX int8 pro Android (ONNX Runtime Mobile)
from optimum.exporters.onnx import main_export
from onnxruntime.quantization import quantize_dynamic, QuantType
import os, shutil

SRC = "Helsinki-NLP/opus-mt-en-cs"
OUT = "models/opus-mt-en-cs-onnx-v3"
os.makedirs(OUT, exist_ok=True)

# 1) export fp32 (text2text-generation-with-past -> decoder_with_past_model.onnx)
main_export(model_name_or_path=SRC, output=OUT, task="text2text-generation-with-past")

# 2) integer quantization (QUInt8 weights)
for name in ["model.onnx"]:
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        quantize_dynamic(p, os.path.join(OUT, name.replace(".onnx", "_int8.onnx")), weight_type=QuantType.QUInt8)
        print("quantized:", name)

# 3) main_export zkopíruje tokenizer soubory do OUT automaticky
print("DONE")