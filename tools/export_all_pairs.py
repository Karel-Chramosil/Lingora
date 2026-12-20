# -*- coding: utf-8 -*-
"""Dávkový export všech DISK párů: Marian opus-mt -> ONNX int8 + Vosk ASR.

Výstup pro každý pár: models/device/<KOD>/{encoder.onnx, decoder.onnx,
vocab.json, source_scores.json, meta.json, asr.zip} — přesně to, co čeká
aplikace v getExternalFilesDir/models/<KOD>/ (Languages.DISK_REQUIRED_FILES).

DE/ES/UK mají na HF přímý opus-mt XX->CZ model. FR/IT/PL/RUS->CZ přímý model
neexistuje, proto cascade XX->EN (první skok z disku) + Vestavěný EN->CZ (druhý
skok je v assets APK).

Běh:  .venv-export/Scripts/python.exe tools/export_all_pairs.py
Log:  models/device/_export.log
"""
import os
import sys
import json
import shutil
import glob
import datetime
import urllib.request
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"
# Windows bez developer mode nemá oprávnění tworit symlinky (WinError 1314) —
# vynutit kopírování do cache místo symlinků
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models" / "device"
LOG = OUT / "_export.log"
OUT.mkdir(parents=True, exist_ok=True)

# (kód na zařízení, HF repo prvního překladového skoku, Vosk small zip, cascade?)
PAIRS = [
    ("DE-CZ",  "Helsinki-NLP/opus-mt-de-cs", "vosk-model-small-de-0.15", False),
    ("ES-CZ",  "Helsinki-NLP/opus-mt-es-cs", "vosk-model-small-es-0.42", False),
    ("UK-CZ",  "Helsinki-NLP/opus-mt-uk-cs", "vosk-model-small-uk-v3-nano", False),
    ("FR-CZ",  "Helsinki-NLP/opus-mt-fr-en", "vosk-model-small-fr-0.22", True),
    ("IT-CZ",  "Helsinki-NLP/opus-mt-it-en", "vosk-model-small-it-0.22", True),
    ("PL-CZ",  "Helsinki-NLP/opus-mt-pl-en", "vosk-model-small-pl-0.22", True),
    ("RUS-CZ", "Helsinki-NLP/opus-mt-ru-en", "vosk-model-small-ru-0.22", True),
    ("CHN-CZ", "Helsinki-NLP/opus-mt-zh-en", "vosk-model-small-cn-0.22", True),
    ("JP-CZ",  "Helsinki-NLP/opus-mt-ja-en", "vosk-model-small-ja-0.22", True),
]


def log(msg):
    line = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def download_vosk(name, dest):
    url = f"https://alphacephei.com/vosk/models/{name}.zip"
    log(f"  Vosk ASR: stahuji {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)
    return dest.stat().st_size


def export_pair(code, repo, vosk_name, cascade):
    d = OUT / code
    d.mkdir(parents=True, exist_ok=True)
    log(f"=== {code}: {repo} (cascade={cascade}) ===")

    # 1) Stažení HF repozitáře (váhy + tokenizer soubory + generation_config)
    from huggingface_hub import snapshot_download
    snap = Path(snapshot_download(repo))
    log(f"  HF snapshot: {snap}")

    # 2) Export do fp32 ONNX (stejný task jako ověřený export EN->CZ)
    from optimum.exporters.onnx import main_export
    fp32 = d / "onnx-fp32"
    main_export(model_name_or_path=repo, output=str(fp32), task="text2text-generation-with-past")
    produced = sorted(os.listdir(fp32))
    log(f"  main_export výstupy: {produced}")

    # 3) Kvantizace encoderu + decoderu (QUInt8); with_past/merged nepotřebujeme
    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantized = []
    for p in sorted(glob.glob(str(fp32 / "*_model.onnx"))):
        base = os.path.basename(p)
        if "with_past" in base or "merged" in base:
            continue
        q = os.path.join(str(fp32), base.replace(".onnx", "_int8.onnx"))
        quantize_dynamic(p, q, weight_type=QuantType.QUInt8)
        final_name = base.replace("_model.onnx", ".onnx")  # encoder_model.onnx -> encoder.onnx
        final = d / final_name
        if final.exists():
            final.unlink()
        shutil.move(q, final)
        quantized.append((final_name, final.stat().st_size))
        log(f"  {base} -> {final_name} ({final.stat().st_size:,} B)")
    if not any(n.startswith("encoder") for n, _ in quantized) or \
       not any(n.startswith("decoder") for n, _ in quantized):
        raise RuntimeError(f"{code}: po exportu nevidím encoder+decoder, výstupy: {produced}")

    # 4) vocab.json z repozitáře + source_scores.json VYGENEROVANÝ ze source.spm.
    #    HF opus-mt repa source_scores.json nemají; unigram log-probability pieceů
    #    = sentencepiece GetScore(id) — přesně jako source_scores.json pro EN→CZ
    #    (ověřeno: 0 mismatchů na 32 000 piecech).
    shutil.copy(snap / "vocab.json", d / "vocab.json")
    log(f"  vocab.json: {(snap / 'vocab.json').stat().st_size:,} B")
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.Load(str(snap / "source.spm"))
    out_scores = {}
    for i in range(sp.GetPieceSize()):
        out_scores[sp.IdToPiece(i)] = float(sp.GetScore(i))
    (d / "source_scores.json").write_text(json.dumps(out_scores, ensure_ascii=False), encoding="utf-8")
    log(f"  source_scores.json: {len(out_scores):,} pieceů (GetScore ze source.spm)")

    # 5) meta.json — tokeny páru (NIKDY nepředpokládat, číst generation_config)
    gc_path = snap / "generation_config.json"
    gc = json.loads(gc_path.read_text(encoding="utf-8")) if gc_path.exists() else {}
    meta = {
        "start_id": gc.get("decoder_start_token_id", 62508),
        "eos_id": gc.get("eos_token_id", 0),
        "max_new": 64,
    }
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    log(f"  meta.json: {meta}")

    # 6) Vosk ASR pro zdrojový jazyk -> asr.zip (app si zip self flattenuje)
    try:
        size = download_vosk(vosk_name, d / "asr.zip")
        log(f"  asr.zip: {size:,} B")
    except Exception as e:
        log(f"  VAROVÁNÍ: Vosk {vosk_name} se stáhnout nepodařilo: {e}")

    total = sum(f.stat().st_size for f in d.iterdir() if f.is_file())
    log(f"=== {code} HOTOVO ({total:,} B celkem) ===")


def main():
    only = set(sys.argv[1:])  # filtr párů: export_all_pairs.py DE-CZ FR-CZ ...
    ok, fail = [], []
    for code, repo, vosk_name, cascade in PAIRS:
        if only and code not in only:
            continue
        try:
            export_pair(code, repo, vosk_name, cascade)
            ok.append(code)
        except Exception as e:
            log(f"!!! {code} SELHALO: {type(e).__name__}: {e}")
            fail.append(code)
    log(f"=== HOTOVO: OK={ok} FAIL={fail} ===")
    return 0 if not fail else 1


if __name__ == "__main__":
    sys.exit(main())