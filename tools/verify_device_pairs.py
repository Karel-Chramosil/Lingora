# -*- coding: utf-8 -*-
"""Ověření exportovaných modelů na PC — stejná dekódovací smyčka jako v appce.

Pro každý pár: tokenizace (transformers MarianTokenizer = ground truth pro
source.spm) → encoder.onnx → decoder.onnx (greedy, start/eos z meta.json) →
decode. Cascade páry (FR/IT/PL/RUS) procházejí dvěma skoky: XX→EN (model z
models/device/<KÓD>) + EN→CZ (vestavěný model models/onnx-int8-v3).

Běh: .venv-export/Scripts/python.exe tools/verify_device_pairs.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DEV = ROOT / "models" / "device"
BUNDLED = ROOT / "models" / "onnx-int8-v3"

# (kód, test věty ve zdrojovém jazyce, očekvaný jazyk výstupu)
TESTS = [
    ("DE-CZ", "Guten Morgen, wie geht es dir heute?", "CZ"),
    ("UK-CZ", "Доброго ранку, як справи?", "CZ"),
    ("ES-CZ", "Buenos días, cómo estás hoy?", "CZ"),
    ("FR-CZ", "Bonjour, comment allez-vous aujourd'hui?", "CZ (cascade FR→EN→CZ)"),
    ("RUS-CZ", "Здравствуйте, как у вас дела сегодня?", "CZ (cascade RUS→EN→CZ)"),
    ("PL-CZ", "Dzień dobry, jak się masz dzisiaj?", "CZ (cascade PL→EN→CZ)"),
    ("IT-CZ", "Buongiorno, come stai oggi?", "CZ (cascade IT→EN→CZ)"),
    ("CHN-CZ", "早上好，你今天怎么样？", "CZ (cascade CHN→EN→CZ)"),
    ("JP-CZ", "おはようございます。今日は調子はどうですか？", "CZ (cascade JP→EN→CZ)"),
]

BUNDLED_REPO = "Helsinki-NLP/opus-mt-en-cs"


def session(path):
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def encode_ids(tok, text):
    ids = tok.encode(text, add_special_tokens=False)
    ids = list(ids) + [0]  # EOS = </s> = 0 (jako v appce)
    return ids[:512]


def translate(enc_s, dec_s, tok, text, start_id, eos_id, max_new=64):
    ids = encode_ids(tok, text)
    s = len(ids)
    inp = np.array([ids], dtype=np.int64)
    mask = np.ones((1, s), dtype=np.int64)
    hidden = enc_s.run(None, {"input_ids": inp, "attention_mask": mask})[0].astype(np.float32)
    dec_ids = [start_id]
    for _ in range(max_new):
        cur = np.array([dec_ids], dtype=np.int64)
        logits = dec_s.run(None, {
            "input_ids": cur,
            "encoder_hidden_states": hidden,
            "encoder_attention_mask": mask,
        })[0]
        nxt = int(np.argmax(logits[0][-1]))
        if nxt == eos_id:
            break
        dec_ids.append(nxt)
    return tok.decode(dec_ids, skip_special_tokens=True)


def load_pair(code):
    d = DEV / code
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    enc_s = session(d / "encoder.onnx")
    dec_s = session(d / "decoder.onnx")
    # tokenizér pairs repo — najdeme v HF cache přes snapshot_download (bez sítě, z cache)
    from huggingface_hub import snapshot_download
    repo = {
        "DE-CZ": "Helsinki-NLP/opus-mt-de-cs",
        "ES-CZ": "Helsinki-NLP/opus-mt-es-cs",
        "UK-CZ": "Helsinki-NLP/opus-mt-uk-cs",
        "FR-CZ": "Helsinki-NLP/opus-mt-fr-en",
        "IT-CZ": "Helsinki-NLP/opus-mt-it-en",
        "PL-CZ": "Helsinki-NLP/opus-mt-pl-en",
        "RUS-CZ": "Helsinki-NLP/opus-mt-ru-en",
        "CHN-CZ": "Helsinki-NLP/opus-mt-zh-en",
        "JP-CZ": "Helsinki-NLP/opus-mt-ja-en",
    }[code]
    tok = AutoTokenizer.from_pretrained(repo)
    return enc_s, dec_s, tok, meta


def main():
    only = set(sys.argv[1:])
    bundled_tok = None
    bundled_enc = bundled_dec = None
    bundled_meta = None
    results = []
    for code, sentence, expect in TESTS:
        if only and code not in only:
            continue
        try:
            enc_s, dec_s, tok, meta = load_pair(code)
            out1 = translate(enc_s, dec_s, tok, sentence,
                             meta["start_id"], meta["eos_id"])
            if code in ("FR-CZ", "IT-CZ", "PL-CZ", "RUS-CZ", "CHN-CZ", "JP-CZ"):
                # cascade: druhý skok EN→CZ (vestavěný model)
                if bundled_tok is None:
                    bundled_tok = AutoTokenizer.from_pretrained(BUNDLED_REPO)
                    bundled_enc = session(BUNDLED / "encoder_model_int8.onnx")
                    bundled_dec = session(BUNDLED / "decoder_model_int8.onnx")
                    gc = json.loads((BUNDLED / "generation_config.json").read_text(encoding="utf-8"))
                    bundled_meta = (gc.get("decoder_start_token_id", 62508), gc.get("eos_token_id", 0))
                out2 = translate(bundled_enc, bundled_dec, bundled_tok, out1,
                                 bundled_meta[0], bundled_meta[1])
                results.append((code, sentence, out1, out2, "OK"))
            else:
                results.append((code, sentence, out1, "", "OK"))
        except Exception as e:
            results.append((code, sentence, "", f"{type(e).__name__}: {e}", "FAIL"))
    for code, sent, out1, out2, status in results:
        print(f"--- {code} [{status}]")
        print(f"  vstup : {sent}")
        print(f"  1.skok: {out1}")
        if out2:
            print(f"  vysledek: {out2}")
    fails = [r for r in results if r[4] == "FAIL"]
    print(f"\nHOTOVO: {len(results) - len(fails)}/{len(results)} OK")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())