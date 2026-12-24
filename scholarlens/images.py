from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .storage import INDEX_DIR, load_index, save_index


INDEX = INDEX_DIR / "images.npz"
MODEL = "OFA-Sys/chinese-clip-vit-base-patch16"
FORMATS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@lru_cache(maxsize=1)
def load_model():
    import torch
    from transformers import ChineseCLIPModel, ChineseCLIPProcessor

    local = INDEX_DIR.parent / "data" / "models" / MODEL.split("/")[-1]
    source = local if (local / "pytorch_model.bin").is_file() else MODEL
    processor = ChineseCLIPProcessor.from_pretrained(source)
    model = ChineseCLIPModel.from_pretrained(source)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval(), processor


def encode(model, inputs, encoder):
    import torch

    # 两个编码器输出同一向量空间中的特征，归一化后可直接计算余弦相似度。
    with torch.inference_mode():
        features = encoder(**inputs.to(model.device)).pooler_output
        return torch.nn.functional.normalize(features).cpu().numpy()


def index_images(directory):
    if not directory.is_dir():
        raise ValueError(f"目录不存在：{directory}")
    files = sorted(p for p in directory.resolve().rglob("*")
                   if p.is_file() and p.suffix.lower() in FORMATS)
    if not files:
        raise ValueError("目录中没有支持的图片")

    model, processor = load_model()
    paths, batches = [], []
    for start in range(0, len(files), 8):
        images = []
        for path in files[start:start + 8]:
            try:
                with Image.open(path) as image:
                    images.append(ImageOps.exif_transpose(image).convert("RGB"))
                paths.append(str(path))
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                print(f"跳过 {path}：{error}")
        if images:
            inputs = processor(images=images, return_tensors="pt")
            batches.append(encode(model, inputs, model.get_image_features))
    if not paths:
        raise ValueError("没有可读取的图片")
    save_index(INDEX, paths, np.concatenate(batches))
    print(f"已索引 {len(paths)} 张图片")


def search_image(query, top_k, files_only):
    for path, score in find_images(query, top_k):
        print(path if files_only else f"{score:.3f}  {path}")


def find_images(query, top_k):
    if not query.strip() or top_k < 1:
        raise ValueError("请输入查询内容，且 --top-k 必须为正整数")
    if not INDEX.exists():
        raise ValueError("请先运行 index_images 建库")
    paths, vectors = load_index(INDEX)
    scores = vectors @ text_vector(query)
    for i in np.argsort(-scores)[:top_k]:
        yield paths[i], float(scores[i])


def text_vector(query):
    model, processor = load_model()
    inputs = processor(text=[query], return_tensors="pt", truncation=True,
                       max_length=model.config.text_config.max_position_embeddings)
    return encode(model, inputs, model.get_text_features)[0]
