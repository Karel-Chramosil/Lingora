# -*- coding: utf-8 -*-
"""Reverzní exporty CZ->XX (opus-mt-cs-XX) pro Lingora konverzační režim.

Výstup pro každý pár: models/device/CZ-<XX>/{encoder.onnx, decoder.onnx,
vocab.json, source_scores.json, meta.json} — bez asr.zip (ASR češtiny je
v assets APK). Aplikace to čte přes Languages.reverseDir().

Běh:  .venv-export/Scripts/python.exe tools/export_reverse.py [CZ-DE CZ-FR ...]
Bez argumentu exportuje všechny páry v PAIRS.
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
OUT_ROOT = ROOT / "models" / "device"
LOG = OUT_ROOT / "_export.log"

# (kód na zařízení, HF repo) — přímé opus-mt cs-XX modely.
PAIRS = [
    ("CZ-EN", "Helsinki-NLP/opus-mt-cs-en"),
    ("CZ-DE", "Helsinki-NLP/opus-mt-cs-de"),
    ("CZ-FR", "Helsinki-NLP/opus-mt-cs-fr"),
    # CZ-ES: Helsinki-NLP/opus-mt-cs-es neexistuje (401) — cascade CZ->EN + EN->ES.
    # Druhý skok se exportuje pod vlastním kódem EN-ES (models/device/EN-ES/).
    ("EN-ES", "Helsinki-NLP/opus-mt-en-es"),
]


def log(msg):
    line = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def export_pair(code, repo):
    d = OUT_ROOT / code
    d.mkdir(parents=True, exist_ok=True)
    log(f"=== {code}: {repo} ===")
    from huggingface_hub import snapshot_download
    snap_env = os.environ.get(f"SNAP_{code}")
    snap = Path(snap_env) if snap_env else Path(snapshot_download(repo))
    log(f"  HF snapshot: {snap}")

    from optimum.exporters.onnx import main_export
    fp32 = d / "onnx-fp32"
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
        final = d / base.replace("_model.onnx", ".onnx")
        if final.exists():
            final.unlink()
        shutil.move(q, final)
        quantized.append(final.name)
        log(f"  {base} -> {final.name} ({final.stat().st_size:,} B)")
    assert any(n.startswith("encoder") for n in quantized), quantized
    assert any(n.startswith("decoder") for n in quantized), quantized

    shutil.copy(snap / "vocab.json", d / "vocab.json")
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.Load(str(snap / "source.spm"))
    scores = {sp.IdToPiece(i): float(sp.GetScore(i)) for i in range(sp.GetPieceSize())}
    (d / "source_scores.json").write_text(
        json.dumps(scores, ensure_ascii=False), encoding="utf-8")
    log(f"  source_scores.json: {len(scores):,} pieceů")

    gc_path = snap / "generation_config.json"
    gc = json.loads(gc_path.read_text(encoding="utf-8")) if gc_path.exists() else {}
    meta = {"start_id": gc.get("decoder_start_token_id", 62508),
            "eos_id": gc.get("eos_token_id", 0), "max_new": 64}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    log(f"  meta.json: {meta}")
    log(f"=== {code} HOTOVO ===")


def main():
    only = set(sys.argv[1:])
    ok, fail = [], []
    for code, repo in PAIRS:
        if only and code not in only:
            continue
        try:
            export_pair(code, repo)
            ok.append(code)
        except Exception as e:
            log(f"!!! {code} SELHALO: {type(e).__name__}: {e}")
            fail.append(code)
    log(f"=== HOTOVO: OK={ok} FAIL={fail} ===")
    return 0 if not fail else 1


if __name__ == "__main__":
    sys.exit(main())
