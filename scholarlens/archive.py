import re
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from .classification import Prediction, rank_topics
from .papers import load_model, paper_files, read_paper
from .search import update_paths


# 常用缩写展开为研究方向，用户自定义主题直接参与匹配。
DESCRIPTIONS = {
    "cv": "computer vision, image recognition, image classification, object detection, image segmentation, ImageNet",
    "nlp": "natural language processing, language models, text, machine translation",
    "rl": "reinforcement learning, policy optimization, rewards, agents, Markov decision process",
    "multimodal": "multimodal learning, vision and language, image text alignment",
    "generative": "generative models, diffusion, image generation, generative adversarial networks",
    "embodied": "embodied intelligence, robotics, robot control, vision language action",
}


def parse_topics(value):
    topics = [name.strip() for name in value.split(",")]
    for name in topics:
        if (not name or name in (".", "..") or name.endswith(".")
                or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
                or PureWindowsPath(name).is_reserved()):
            raise ValueError(f"无效的主题目录名：{name!r}")
    if len({name.casefold() for name in topics}) != len(topics):
        raise ValueError("主题名称不能重复")
    return topics


def summary(pages):
    # 优先使用摘要，缺少摘要标题时取开头的正文。
    text = " ".join(page[2] for page in pages)
    parts = re.split(r"\babstract\b", text, maxsplit=1, flags=re.I)
    return re.split(r"\bintroduction\b", parts[-1], maxsplit=1, flags=re.I)[0].strip() or text


def classify_baseline(files, topics):
    papers = {}
    for path in files:
        pages = read_paper(path, limit=2)
        if pages:
            papers[path] = summary(pages)
    if not papers:
        raise ValueError("没有可分类的论文")
    descriptions = [DESCRIPTIONS.get(name.casefold(), name) for name in topics]
    model = load_model()
    vectors = model.encode(descriptions + list(papers.values()), normalize_embeddings=True)
    scores = vectors[len(topics):] @ vectors[:len(topics)].T
    # 同一术语重复出现只计一次，避免高频词主导分类。
    for (path, text), row in zip(papers.items(), scores):
        for i, description in enumerate(descriptions):
            terms = description.lower().split(", ")
            hits = sum(bool(re.search(r"\b" + re.escape(term) + r"\b", text.lower()))
                       for term in terms)
            row[i] += 0.2 * min(hits, 3)
        yield path, topics[row.argmax()]


@dataclass(frozen=True)
class ArchiveMove:
    source: Path
    target: Path
    prediction: Prediction


def organize(path, topic_list, single, dry_run):
    plan = plan_archive(path, topic_list, single)
    if dry_run:
        print(f"预览 {len(plan)} 篇")
    else:
        move_papers(plan)


def plan_archive(path, topic_list, single):
    topics = parse_topics(topic_list)
    if single:
        if not path.is_file() or path.is_symlink() or path.suffix.lower() != ".pdf":
            raise ValueError("请指定有效的 PDF 文件")
        files = [path.resolve()]
        root = files[0].parent
    else:
        files = paper_files(path)
        root = path.resolve()

    # 先固定文件列表，再执行移动，避免重复扫描新建目录。
    plan = []
    planned = set()
    for source, prediction in rank_topics(files, topics):
        folder = root / prediction.topic
        target = folder / source.name
        if source == target:
            print(f"已归档：{source}")
            continue
        if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
            raise ValueError(f"无法使用主题目录：{folder}")
        if target.exists() or target.is_symlink() or target in planned:
            print(f"目标已存在，跳过：{target}")
            continue
        planned.add(target)
        plan.append(ArchiveMove(source, target, prediction))
        note = f"（建议复核，备选 {prediction.alternative}）" if prediction.needs_review else ""
        print(f"{source} → {target}{note}")
    return plan


def move_papers(plan):
    moved = {}
    try:
        for move in plan:
            source, target = move.source, move.target
            if target.parent.is_symlink() or target.exists() or target.is_symlink():
                raise ValueError(f"目标已变化，请重新预览：{target}")
            target.parent.mkdir(exist_ok=True)
            source.rename(target)
            moved[str(source)] = str(target)
    finally:
        # 即使批量移动中途失败，也同步已移动文件的索引路径。
        update_paths(moved)
    print(f"已移动 {len(moved)} 篇")
