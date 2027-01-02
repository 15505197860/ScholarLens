"""从查询里的明确论文名和图表类型补充图表排序。"""

import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from .classification import title_and_abstract
from .search import normalize_title


# 只补标题中没有直接写出的常见模型名，按原论文标题关联。
TITLE_ALIASES = {
    "attention is all you need": "transformer",
    "an image is worth 16x16 words transformers for image recognition at scale": "vit",
    "deep residual learning for image recognition": "resnet",
    "end to end object detection with transformers": "detr",
    "learning transferable visual models from natural language supervision": "clip",
    "denoising diffusion probabilistic models": "ddpm",
    "proximal policy optimization algorithms": "ppo",
    "segment anything": "sam",
}
TABLE_QUERY = re.compile(r"\btable\b|表格|(?:结果|对比|汇总|统计|比较|性能|评估)表|的表[。？！，、,.?!\s]*$", re.I)
FIGURE_QUERY = re.compile(r"\b(?:fig|figure)\b|(?:架构|结构|流程|示意|模型|对比|曲线|示例|柱状)图|的图[。？！，、,.?!\s]*$", re.I)
TABLE_CAPTION = re.compile(r"^(?:table\b|表)", re.I)
FIGURE_CAPTION = re.compile(r"^(?:fig(?:ure)?\b|图)", re.I)


@lru_cache(maxsize=512)
def paper_names(path, modified):
    title, _ = title_and_abstract(path)
    normalized = normalize_title(title)
    names = {normalized} if len(normalized.split()) >= 2 else set()
    stem = normalize_title(path.stem)
    if len(stem) >= 3:
        names.add(stem)
    prefix, separator, _ = title.partition(":")
    prefix = normalize_title(prefix)
    if separator and 3 <= len(prefix) <= 28 and len(prefix.split()) <= 4:
        names.add(prefix)
    if normalized in TITLE_ALIASES:
        names.add(TITLE_ALIASES[normalized])
    return names


def named_papers(query, paths):
    tokens = normalize_title(query)
    if not tokens:
        return set()
    aliases = defaultdict(set)
    for source in dict.fromkeys(paths):
        path = Path(source)
        try:
            modified = path.stat().st_mtime_ns
        except OSError:
            continue
        for name in paper_names(path, modified):
            aliases[name].add(source)
    matches = []
    for name, sources in aliases.items():
        if len(sources) == 1:
            for match in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", tokens):
                matches.append((match.start(), match.end(), next(iter(sources))))
    # 优先保留较长的名称，避免 BLIP-2 同时被匹配成 BLIP。
    selected = []
    for start, end, source in sorted(matches, key=lambda item: (item[0] - item[1], item[0])):
        if not any(start < right and end > left for left, right, _ in selected):
            selected.append((start, end, source))
    return {source for _, _, source in selected}


def ranking_bonus(query, records):
    matches = named_papers(query, (row[0] for row in records))
    if not matches:
        return 0
    table, figure = bool(TABLE_QUERY.search(query)), bool(FIGURE_QUERY.search(query))
    kind = (TABLE_CAPTION if table else FIGURE_CAPTION) if table != figure else None
    return np.array([
        0.24 + (0.12 if kind and kind.match(row[2]) else 0) if row[0] in matches else 0
        for row in records
    ])
