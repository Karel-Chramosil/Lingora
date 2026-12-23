# -*- coding: utf-8 -*-
"""Reverzní export CZ->EN (opus-mt-cs-en) pro Lingora tlačítko 1.

Výstup: models/device/CZ-EN/{encoder.onnx, decoder.onnx, vocab.json,
source_scores.json, meta.json} — stejný formát jako DISK páry, ale BEZ asr.zip
(ASR češtiny už je v assets APK: vosk-model-cs.zip).

Běh:  .venv-export/Scripts/python.exe tools/export_reverse_en.py
"""
import os
import sys
import json
import shutil
import glob
import datetime
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models" / "device" / "CZ-EN"
LOG = ROOT / "models" / "device" / "_export.log"


def log(msg):
    line = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    repo = "Helsinki-NLP/opus-mt-cs-en"
    log(f"=== CZ-EN: {repo} ===")
    from huggingface_hub import snapshot_download
    snap = Path(snapshot_download(repo))
    log(f"  HF snapshot: {snap}")

    from optimum.exporters.onnx import main_export
    fp32 = OUT / "onnx-fp32"
    main_export(model_name_or_path=repo, output=str(fp32),
                task="text2text-generation-with-past")
    log(f"  main_export výstupy: {sorted(os.listdir(fp32))}")

    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantized = []
    for p in sorted(glob.glob(str(fp32 / "*_model.onnx"))):
        base = os.path.basename(p)
        if "with_past" in base or "merged" in base:
            continue
        q = os.path.join(str(fp32), base.replace(".onnx", "_int8.onnx"))
        quantize_dynamic(p, q, weight_type=QuantType.QUInt8)
        final = OUT / base.replace("_model.onnx", ".onnx")
        if final.exists():
            final.unlink()
        shutil.move(q, final)
        quantized.append(final.name)
        log(f"  {base} -> {final.name} ({final.stat().st_size:,} B)")
    assert any(n.startswith("encoder") for n in quantized), quantized
    assert any(n.startswith("decoder") for n in quantized), quantized

    shutil.copy(snap / "vocab.json", OUT / "vocab.json")
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.Load(str(snap / "source.spm"))
    scores = {sp.IdToPiece(i): float(sp.GetScore(i)) for i in range(sp.GetPieceSize())}
    (OUT / "source_scores.json").write_text(
        json.dumps(scores, ensure_ascii=False), encoding="utf-8")
    log(f"  source_scores.json: {len(scores):,} pieceů")

    gc_path = snap / "generation_config.json"
    gc = json.loads(gc_path.read_text(encoding="utf-8")) if gc_path.exists() else {}
    meta = {"start_id": gc.get("decoder_start_token_id", 62508),
            "eos_id": gc.get("eos_token_id", 0), "max_new": 64}
    (OUT / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    log(f"  meta.json: {meta}")
    log("=== CZ-EN HOTOVO ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
