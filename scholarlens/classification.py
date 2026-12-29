"""用标题、摘要和主题描述进行本地零样本论文分类。"""

import re
import unicodedata
from dataclasses import dataclass

import numpy as np
import pymupdf

from .papers import load_model


PROFILES = {
    "cv": (
        "Computer vision methods for recognizing, detecting, segmenting or tracking objects in images and videos.",
        "Learn visual representations from images for visual understanding and image recognition.",
    ),
    "nlp": (
        "Natural language processing, including text understanding, machine translation and information retrieval over documents.",
        "Pretrain or evaluate a text language model for reading, reasoning, question answering or text generation.",
    ),
    "multimodal": (
        "Multimodal learning that jointly processes visual and linguistic inputs, including images, video and natural language.",
        "A vision-language model learns from paired images and captions for image-text alignment, visual question answering or cross-modal understanding.",
    ),
    "generative": (
        "A probabilistic generative model learns a data distribution and synthesizes novel examples by sampling.",
        "Diffusion, flow matching, variational or adversarial methods for realistic image or video generation and editing.",
    ),
    "rl": (
        "Reinforcement learning algorithms optimize an agent's policy from rewards and interaction with an environment.",
        "Learn sequential decisions in a Markov decision process with value estimation, policy improvement or exploration.",
    ),
    "embodied": (
        "Embodied AI and robot learning for perception, planning and physical control in real-world environments.",
        "Vision-language-action policies and predictive video world models for robotic manipulation, navigation or action planning.",
    ),
}

# 用任务或模态组合的短语补充向量分，避免单个泛用词触发加分。
CUES = {
    "cv": ("object detection", "image segmentation", "semantic segmentation", "instance segmentation",
           "image recognition", "image classification", "visual features", "visual representations"),
    "nlp": ("machine translation", "language model", "language modeling", "text generation",
            "passage retrieval", "text embeddings", "language understanding"),
    "multimodal": ("vision language", "visual language", "image text", "images and text",
                   "image and text", "text and images", "image caption", "visual question answering",
                   "multimodal model", "multimodal inputs"),
    "generative": ("diffusion model", "flow matching", "generative adversarial", "variational autoencoder",
                   "image generation", "video generation", "image editing"),
    "rl": ("reinforcement learning", "policy optimization", "actor critic", "control policies",
           "policy gradient", "reward maximization", "optimal policy"),
    "embodied": ("robot learning", "robot control", "robot manipulation", "vision language action",
                 "robotic manipulation", "robotic control", "embodied intelligence", "action planning"),
}

ABSTRACT = re.compile(r"^(?:abstract\b|摘要)\s*[:.：—–-]?\s*", re.I)
SECTION = re.compile(r"^(?:\d+(?:\.\d+)*\.?\s*)?(?:introduction\b|keywords\b|index terms\b|引言|关键词)", re.I)
REVIEW_MARGIN = 0.04


@dataclass(frozen=True)
class Prediction:
    topic: str
    alternative: str | None
    margin: float | None

    @property
    def needs_review(self):
        return self.margin is not None and self.margin < REVIEW_MARGIN


def title_and_abstract(path):
    try:
        with pymupdf.open(path) as pdf:
            page = pdf[0]
            data = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT | pymupdf.TEXT_DEHYPHENATE)
            lines = [
                (line["bbox"], line["spans"])
                for block in data["blocks"] for line in block.get("lines", [])
                if line["dir"] == (1.0, 0.0) and line["spans"]
            ]
            fallback = " ".join((page.get_text() or (pdf[1].get_text() if len(pdf) > 1 else "")).split())
            layout = [(box, max(s["size"] for s in spans),
                       unicodedata.normalize("NFKC", "".join(s["text"] for s in spans)).strip())
                      for box, spans in lines]
            title = (pdf.metadata or {}).get("title", "").strip()
    except (RuntimeError, ValueError, OSError, IndexError) as error:
        print(f"跳过 {path}：{error}")
        return "", ""

    if not fallback:
        print(f"跳过无可读文本的 PDF：{path}")
        return "", ""

    # 同一栏内读取摘要，避免混入右栏正文和旋转的 arXiv 边注。
    abstract = []
    for start, (heading, _, text) in enumerate(layout):
        match = ABSTRACT.match(text)
        if not match:
            continue
        abstract.append(text[match.end():])
        column = heading
        for box, _, line in layout[start + 1:]:
            if box[1] < heading[1] or max(box[0], column[0]) >= min(box[2], column[2]):
                continue
            if SECTION.match(line):
                break
            abstract.append(line)
            column = (min(column[0], box[0]), column[1], max(column[2], box[2]), box[3])
        break

    if not title:
        opening = [(box, size, line) for box, size, line in layout[:12]
                   if len(line) > 3 and not ABSTRACT.match(line) and not line.startswith(("arXiv:", "http"))]
        if opening:
            largest = max(size for _, size, _ in opening)
            y = next(box[1] for box, size, _ in opening if size >= 0.94 * largest)
            title = " ".join(line for box, size, line in opening
                             if size >= 0.94 * largest and y <= box[1] <= y + 60)

    return title, " ".join(abstract).strip() or fallback


def abstract_parts(text, model):
    tokenizer = model.tokenizer
    size = model.max_seq_length - tokenizer.num_special_tokens_to_add()
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False, verbose=False)["offset_mapping"]
    # 前四段足以覆盖常规摘要，也限制无摘要时的正文读取量。
    return [text[available[0][0]:available[-1][1]]
            for start in range(0, min(len(offsets), 4 * size), size)
            if (available := offsets[start:start + size])] or [text]


def cue_bonus(title, abstract, topics):
    tokens = re.findall(r"[a-z0-9]+", (title + " " + abstract).casefold())
    phrases = " " + " ".join(tokens) + " "
    return np.array([0.12 * min(2, sum(
        f" {cue} " in phrases or f" {cue}s " in phrases for cue in CUES.get(topic.casefold(), ())
    )) for topic in topics])


def rank_topics(files, topics, *, use_title=True, use_cues=True):
    papers = {}
    for path in files:
        title, text = title_and_abstract(path)
        if text:
            papers[path] = (title, text)
    if not papers:
        raise ValueError("没有可分类的论文")
    profiles = [PROFILES.get(topic.casefold(), (topic,)) for topic in topics]
    model = load_model()
    vectors = model.encode([text for profile in profiles for text in profile], normalize_embeddings=True)
    boundaries = np.cumsum([len(profile) for profile in profiles])[:-1]
    centers = np.stack([group.mean(axis=0) for group in np.split(vectors, boundaries)])
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    # 批量编码以复用模型，标题得分和摘要得分各自计算。
    inputs = [[title, *abstract_parts(text, model)] if title and use_title else abstract_parts(text, model)
              for title, text in papers.values()]
    vectors = model.encode([text for parts in inputs for text in parts], normalize_embeddings=True)
    boundaries = np.cumsum([len(parts) for parts in inputs])[:-1]
    for (path, (title, abstract)), group in zip(papers.items(), np.split(vectors, boundaries), strict=True):
        scores = group @ centers.T
        if title and use_title:
            scores = 0.35 * scores[0] + 0.65 * scores[1:].mean(axis=0)
        else:
            scores = scores.mean(axis=0)
        if use_cues:
            scores += cue_bonus(title, abstract, topics)
        order = np.argsort(-scores, kind="stable")
        best = order[0]
        second = order[1] if len(order) > 1 else None
        yield path, Prediction(topics[best], topics[second] if second is not None else None,
                               float(scores[best] - scores[second]) if second is not None else None)
