"""按图注和表注定位 PDF 区域，融合文本与视觉特征。"""

import re
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

from . import images, search
from .papers import load_model, paper_files
from .storage import INDEX_DIR, library_guard, load_index, save_index


INDEX = INDEX_DIR / "figures.npz"
CAPTION = re.compile(r"^(?:Fig(?:ure)?\.?|Table)\s+\d+[a-z]?\s*[:.]|^[图表]\s*\d+", re.I)


def table_region(page, caption, captions):
    # 按横线聚合表格，兼容只有水平分隔线的三线表。
    lines = [d["rect"] + (0, -0.5, 0, 0.5) for d in page.get_drawings()
             if d["rect"].height <= 2 and d["rect"].width > 70]
    for direction in (1, -1):
        edge = caption.y1 if direction == 1 else caption.y0
        horizontal = [line for line in lines if line.x0 < caption.x1 and line.x1 > caption.x0
                      and (line.y0 - edge) * direction >= 0]
        region = None
        for line in sorted(horizontal, key=lambda r: r.y0 * direction):
            if (line.y0 - edge) * direction > (24 if region is None else 90):
                break
            if any(other.y0 < max(edge, line.y0) and other.y1 > min(edge, line.y0)
                   and other.x0 < line.x1 and other.x1 > line.x0
                   for other in captions if other != caption):
                break
            if region is None:
                region = pymupdf.Rect(line)
            else:
                region |= line
            edge = line.y0
        if region and region.height >= 15:
            return region
    return None


def locate(page, caption, text, blocks, visuals, captions):
    # 图注通常位于图下方，表注可能位于表格上方或下方。
    table = text.lower().startswith(("table", "表"))
    if table:
        table_box = table_region(page, caption, captions)
        if table_box:
            return (table_box + (-5, -5, 5, 5)) & page.rect
    candidates = []
    for box in visuals:
        horizontal = min(caption.x1, box.x1) - max(caption.x0, box.x0)
        if horizontal <= 0 or box.height < 15:
            continue
        gap = caption.y0 - box.y1
        if table and box.y0 >= caption.y1:
            gap = box.y0 - caption.y1
        if -4 <= gap <= 36:
            candidates.append((gap, box))
    if candidates:
        region = min(candidates, key=lambda item: item[0])[1]
    elif table:
        # 无边框表格可能只有文字，保留表注附近的表格文本块。
        nearby = [box for box in blocks if 0 <= box.y0 - caption.y1 <= 22
                  and box.x0 < caption.x1 and box.x1 > caption.x0]
        if not nearby:
            return None
        region = min(nearby, key=lambda box: box.y0)
    else:
        return None
    return (region + (-5, -5, 5, 5)) & page.rect


def extract(path):
    with pymupdf.open(path) as pdf:
        for page in pdf:
            blocks = page.get_text("blocks", sort=True)
            captions = [(pymupdf.Rect(b[:4]), " ".join(b[4].split()))
                        for b in blocks if CAPTION.match(b[4].strip())]
            if not captions:
                continue
            # 矢量图没有独立的图片对象，通过绘图区域聚类补充。
            visuals = [pymupdf.Rect(info["bbox"]) for info in page.get_image_info()]
            visuals.extend(page.cluster_drawings(x_tolerance=8, y_tolerance=8))
            boxes = [pymupdf.Rect(b[:4]) for b in blocks]
            caption_boxes = [box for box, _ in captions]
            for caption, text in captions:
                box = locate(page, caption, text, boxes, visuals, caption_boxes)
                if box is None or box.is_empty:
                    continue
                pix = page.get_pixmap(clip=box, matrix=pymupdf.Matrix(1.5, 1.5))
                record = [str(path), page.number + 1, text, list(box)]
                yield record, Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def index_figures(directory):
    with library_guard():
        _build_figure_index(directory)


def _build_figure_index(directory):
    records, batch, vectors = [], [], []
    model, processor = images.load_model()
    for path in paper_files(directory):
        for record, image in extract(path):
            records.append(record)
            batch.append(image)
            if len(batch) == 8:
                inputs = processor(images=batch, return_tensors="pt")
                vectors.append(images.encode(model, inputs, model.get_image_features))
                batch.clear()
    if not records:
        raise ValueError("没有找到可定位的图表，请检查 PDF 是否包含图注或表注")
    if batch:
        inputs = processor(images=batch, return_tensors="pt")
        vectors.append(images.encode(model, inputs, model.get_image_features))
    captions = load_model().encode([row[2] for row in records], normalize_embeddings=True)
    save_index(INDEX, records, np.column_stack((captions, np.concatenate(vectors))))
    print(f"已索引 {len(records)} 个图表")


def find_figures(query, top_k):
    if not query.strip() or top_k < 1:
        raise ValueError("请输入查询内容，且 --top-k 必须为正整数")
    if not INDEX.exists():
        raise ValueError("请先运行 index_figures 建库")
    records, vectors = load_index(INDEX)
    visual = images.text_vector(query)
    captions, pictures = np.split(vectors, [-len(visual)], axis=1)
    scores = search.text_scores(query, [row[2] for row in records], captions)
    scores = 0.7 * scores + 0.3 * (pictures @ visual)
    # 专有名词和基准名称在短图注中比通用描述更有区分度。
    keywords = re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", query.lower())
    if keywords:
        scores += 0.2 * np.array([sum(word in row[2].lower() for word in keywords)
                                  for row in records]) / len(keywords)
    for i in np.argsort(-scores)[:top_k]:
        yield int(i), records[i], float(scores[i])


def search_figure(query, top_k):
    for _, (path, page, caption, box), score in find_figures(query, top_k):
        print(f"{path} | 第 {page} 页 | 检索分数 {score:.3f}\n{caption}")
        print(f"区域坐标：{[round(n, 1) for n in box]}\n")
