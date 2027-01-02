"""按图注和表注定位 PDF 区域，融合文本与视觉特征。"""

import re
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

from . import images, search
from .figure_ranking import ranking_bonus
from .papers import load_model, paper_files
from .storage import INDEX_DIR, library_guard, load_index, save_index


INDEX = INDEX_DIR / "figures.npz"
CAPTION_NUMBER = r"\d+(?:\.\d+)*(?:[a-z](?![a-zA-Z]))?"
CAPTION_LABEL = rf"(?i:Fig(?:ure)?\.?|Table)\s+{CAPTION_NUMBER}"
CAPTION = re.compile(rf"^(?:{CAPTION_LABEL}\s*(?:[:：|｜]|\.(?!\d))|[图表]\s*\d+)", re.I)
UNPUNCTUATED = re.compile(rf"^{CAPTION_LABEL}\s*(?=[A-Z]|\([a-z]\)\s+[A-Z])")


def page_captions(page, blocks):
    """保留显式分隔符，另识别以粗体图表编号开头的标题。"""
    bold_labels = {}
    if any(UNPUNCTUATED.match(block[4].strip()) and not CAPTION.match(block[4].strip())
           for block in blocks):
        for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
            spans = [span for line in block.get("lines", []) for span in line["spans"]]
            prefix = ""
            for span in spans:
                if span["text"].strip() and not span["flags"] & pymupdf.TEXT_FONT_BOLD:
                    break
                prefix += span["text"]
            match = re.match(CAPTION_LABEL, prefix.strip())
            if match:
                bold_labels[block["bbox"]] = match[0]

    captions = []
    for block in blocks:
        text = " ".join(block[4].split())
        box = block[:4]
        match = UNPUNCTUATED.match(text)
        if CAPTION.match(text):
            captions.append((pymupdf.Rect(box), text))
        elif match and box in bold_labels and match[0].strip() == bold_labels[box]:
            # 字体切换有时省略编号后的空格，在索引中补回分隔。
            end = match.end()
            captions.append((pymupdf.Rect(box), text[:end].rstrip() + " " + text[end:]))
    return captions


def horizontal_overlap(a, b):
    return max(0, min(a.x1, b.x1) - max(a.x0, b.x0))


def table_region(page, caption, captions, blocks):
    # 按横线聚合表格，兼容只有水平分隔线的三线表。
    lines = [d["rect"] + (0, -0.5, 0, 0.5) for d in page.get_drawings()
             if d["rect"].height <= 2 and d["rect"].width > 70]
    for direction in (1, -1):
        edge = caption.y1 if direction == 1 else caption.y0
        horizontal = [line for line in lines if line.x0 < caption.x1 and line.x1 > caption.x0
                      and (line.y0 - edge) * direction >= 0]
        region = None
        for line in sorted(horizontal, key=lambda r: r.y0 * direction):
            gap = (line.y0 - edge) * direction
            if region is None and gap > 24:
                break
            if region is not None and horizontal_overlap(line, region) < 0.65 * max(line.width, region.width):
                continue
            low, high = sorted((edge, line.y0))
            if gap > 90 and not any(
                abs(block.y0 - low) <= 12 and abs(block.y1 - high) <= 12
                and horizontal_overlap(block, line) >= 0.8 * block.width
                for block in blocks
            ):
                break
            if any(other.y0 < high and other.y1 > low
                   and horizontal_overlap(other, line) >= 0.3 * min(other.width, line.width)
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


def figure_region(seed, caption, visuals, labels, captions):
    # 合并同一图注上方相邻的位图、矢量区域，最后补入边缘文字标签。
    region = pymupdf.Rect(seed)
    pending = [box for box in visuals if box != seed and box.height >= 6
               and box.y1 <= caption.y0 + 4
               and horizontal_overlap(box, caption) >= 0.3 * box.width
               and not any(other != caption and -4 <= other.y0 - box.y1 <= 36
                           and horizontal_overlap(box, other) > horizontal_overlap(box, caption)
                           for other in captions)]
    while pending:
        grown = region + (-16, -10, 16, 10)
        adjacent = [box for box in pending if grown.intersects(box)]
        if not adjacent:
            break
        for box in adjacent:
            region |= box
            pending.remove(box)
    grown = region + (-18, -6, 18, 6)
    for box in labels:
        if (box.y1 <= caption.y0 + 1 and grown.intersects(box)
                and horizontal_overlap(box, caption) >= 0.65 * box.width):
            region |= box
    return region


def locate(page, caption, text, blocks, visuals, captions):
    # 图注通常位于图下方，表注可能位于表格上方或下方。
    table = text.lower().startswith(("table", "表"))
    boxes = [pymupdf.Rect(block[:4]) for block in blocks if block[6] == 0]
    if table:
        table_box = table_region(page, caption, captions, boxes)
        if table_box:
            # 横线已给出表格宽度，控制横向留白，减少相邻列混入。
            clip = table_box + (-1, -5, 1, 5)
            if table_box.y0 >= caption.y1 - 1:
                clip.y0 = max(clip.y0, min(table_box.y0, caption.y1))
            else:
                clip.y1 = min(clip.y1, max(table_box.y1, caption.y0))
            return clip & page.rect
    candidates = []
    for box in visuals:
        horizontal = horizontal_overlap(caption, box)
        if horizontal <= 0 or box.height < 15:
            continue
        gap = caption.y0 - box.y1
        if table and box.y0 >= caption.y1:
            gap = box.y0 - caption.y1
        if -4 <= gap <= 36:
            candidates.append((gap, box))
    if candidates:
        region = min(candidates, key=lambda item: item[0])[1]
        if not table:
            labels = [pymupdf.Rect(b[:4]) for b in blocks if b[6] == 0 and len(b[4].strip()) <= 65
                      and b[3] - b[1] <= 23 and not CAPTION.match(b[4].strip())]
            region = figure_region(region, caption, visuals, labels, captions)
    elif table:
        # 无边框表格可能只有文字，保留表注附近的表格文本块。
        nearby = [box for box in boxes if 0 <= box.y0 - caption.y1 <= 22
                  and box.x0 < caption.x1 and box.x1 > caption.x0]
        if not nearby:
            return None
        region = min(nearby, key=lambda box: box.y0)
    else:
        return None
    clip = region + (-5, -5, 5, 5)
    if not table:
        clip.y1 = max(region.y1, min(clip.y1, caption.y0))
    return clip & page.rect


def extract(path):
    with pymupdf.open(path) as pdf:
        for page in pdf:
            blocks = page.get_text("blocks", sort=True)
            captions = page_captions(page, blocks)
            if not captions:
                continue
            # 矢量图没有独立的图片对象，通过绘图区域聚类补充。
            visuals = [pymupdf.Rect(info["bbox"]) for info in page.get_image_info()]
            visuals.extend(page.cluster_drawings(x_tolerance=8, y_tolerance=8))
            caption_boxes = [box for box, _ in captions]
            for caption, text in captions:
                box = locate(page, caption, text, blocks, visuals, caption_boxes)
                if box is None or box.is_empty:
                    continue
                pix = page.get_pixmap(clip=box, matrix=pymupdf.Matrix(1.5, 1.5))
                record = [str(path), page.number + 1, text, list(box)]
                yield record, Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def index_figures(directory):
    with library_guard():
        build_figure_index(paper_files(directory), INDEX)


def build_figure_index(files, index):
    records, batch, vectors = [], [], []
    model, processor = images.load_model()
    for path in files:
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
    save_index(index, records, np.column_stack((captions, np.concatenate(vectors))))
    print(f"已索引 {len(records)} 个图表")


def find_figures(query, top_k, *, index=INDEX, rerank=True):
    if not query.strip() or top_k < 1:
        raise ValueError("请输入查询内容，且 --top-k 必须为正整数")
    if not index.exists():
        raise ValueError("请先运行 index_figures 建库")
    records, vectors = load_index(index)
    visual = images.text_vector(query)
    captions, pictures = np.split(vectors, [-len(visual)], axis=1)
    scores = search.text_scores(query, [row[2] for row in records], captions)
    scores = 0.7 * scores + 0.3 * (pictures @ visual)
    # 专有名词和基准名称在短图注中比通用描述更有区分度。
    keywords = re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", query.lower())
    if keywords:
        scores += 0.2 * np.array([sum(word in row[2].lower() for word in keywords)
                                  for row in records]) / len(keywords)
    if rerank:
        scores += ranking_bonus(query, records)
    for i in np.argsort(-scores)[:top_k]:
        yield int(i), records[i], float(scores[i])


def search_figure(query, top_k):
    for _, (path, page, caption, box), score in find_figures(query, top_k):
        print(f"{path} | 第 {page} 页 | 检索分数 {score:.3f}\n{caption}")
        print(f"区域坐标：{[round(n, 1) for n in box]}\n")
