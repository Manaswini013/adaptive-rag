"""Optional local image captions. Only public model files are downloaded."""
from __future__ import annotations

import os
import threading
from functools import lru_cache
from pathlib import Path

_REPO = "Xenova/vit-gpt2-image-captioning"
_REV = "077550ae0729f9af280c9d885ea9b0380fc8e815"
_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _models(folder: str, offline: bool):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    def file(name):
        if folder:
            return str(Path(folder) / name)
        from huggingface_hub import hf_hub_download
        return hf_hub_download(_REPO, name, revision=_REV, local_files_only=offline)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    tokenizer = Tokenizer.from_file(file("tokenizer.json"))
    encoder, decoder = (ort.InferenceSession(file(f"onnx/{name}_model_quantized.onnx"), opts,
                                            providers=["CPUExecutionProvider"])
                        for name in ("encoder", "decoder"))
    return tokenizer, encoder, decoder


def caption(path: Path, *, overlay=False, request_download=False):
    """Avoid a large first-use download for pictures that already have readable text."""
    setting = os.getenv("RAG_IMAGE_CAPTION", "auto").lower()
    if setting in ("off", "0", "false"):
        return None
    import numpy as np
    from PIL import Image, ImageOps

    offline = setting == "cached" or (setting == "auto" and not request_download)
    folder = os.getenv("RAG_VISION_DIR", "")
    with _LOCK:
        tok, encoder, decoder = _models(folder, offline and not folder)
        with Image.open(path) as original:
            im = ImageOps.exif_transpose(original).convert("RGB")
        if overlay and im.height >= 32:
            # A large central text overlay can confuse this small model. Label this
            # view explicitly as a partial scene in the answer.
            im = im.crop((0, im.height // 2, im.width, im.height))
        arr = np.asarray(im.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32) / 127.5 - 1
        states = encoder.run(None, {"pixel_values": arr.transpose(2, 0, 1)[None]})[0]
        end = 50256
        ids = [end]
        for _ in range(25):
            logits = decoder.run(["logits"], {"input_ids": np.array([ids], dtype=np.int64),
                                             "encoder_hidden_states": states})[0]
            token = int(logits[0, -1].argmax())
            if token == end:
                break
            ids.append(token)
        return tok.decode(ids[1:]).strip() or None
