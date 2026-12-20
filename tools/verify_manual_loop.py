# Ruční dekodovací smyčka (jak ji napíšu v Kotlinu) nad v3 int8 soubory
import onnxruntime as ort
import numpy as np
from transformers import AutoTokenizer

D = "models/onnx-int8-v3"
I = "models/opus-mt-en-cs-onnx-v3"

tok = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-cs")

# varianta 1: int8 soubory
for tag, enc_p, dec_p in [
    ("int8", f"{D}/encoder_model_int8.onnx", f"{D}/decoder_model_int8.onnx"),
    ("fp32", f"{I}/encoder_model.onnx", f"{I}/decoder_model.onnx"),
]:
    enc = ort.InferenceSession(enc_p, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(dec_p, providers=["CPUExecutionProvider"])
    print(f"--- {tag} ---")
    print("enc inputs:", [(i.name, i.shape) for i in enc.get_inputs()])
    print("dec inputs:", [(i.name, i.shape) for i in dec.get_inputs()])

    def translate(text, max_new=48):
        ids = np.array([tok(text)["input_ids"]], dtype=np.int64)
        mask = np.ones_like(ids)
        hidden = enc.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        # dle generation_config: decoder_start_token_id=62508, eos_token_id=0
        dec_ids = np.array([[62508]], dtype=np.int64)
        for _ in range(max_new):
            outs = dec.run(None, {
                "input_ids": dec_ids,
                "encoder_hidden_states": hidden,
                "encoder_attention_mask": mask,
            })
            nxt = int(np.argmax(outs[0][0, -1, :]))
            if nxt == 0:
                break
            dec_ids = np.concatenate([dec_ids, [[nxt]]], axis=1)
        return tok.decode(dec_ids[0].tolist(), skip_special_tokens=True)

    for t in ["Hello, how are you today?", "Thank you very much for your help."]:
        print("EN:", t)
        print("CZ:", translate(t))
print("DONE")