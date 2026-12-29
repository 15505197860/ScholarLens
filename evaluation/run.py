"""在项目根目录执行 python -m evaluation.run。"""

import csv
import json
from pathlib import Path

import numpy as np

from scholarlens import archive, images, search, storage


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data" / "evaluation"
INDEX = DATA / "papers.npz"


def cases(name):
    with (ROOT / name).open(encoding="utf-8") as source:
        return list(csv.DictReader(source, delimiter="\t"))


def build_index(files):
    # 每篇论文单独缓存，下载中断后可继续评测。
    chunks, vectors = [], []
    for file in files:
        cache = DATA / (file.stem + ".npz")
        if not cache.exists() or cache.stat().st_mtime_ns < file.stat().st_mtime_ns:
            search.index_files([file], cache)
        records, embeddings = storage.load_index(cache)
        chunks.extend(records)
        vectors.append(embeddings)
    storage.save_index(INDEX, chunks, np.concatenate(vectors))


def evaluate_papers():
    rows = cases("papers.tsv")
    topics = list(dict.fromkeys(row["topic"] for row in rows))
    files = [DATA / "papers" / (row["arxiv_id"] + ".pdf") for row in rows]
    available = [path for path in files if path.exists()]
    if not available:
        raise ValueError("请先准备课程论文")
    build_index(available)
    predictions = dict(archive.classify_baseline(available, topics))
    results = []
    for row, file in zip(rows, files):
        if file not in predictions:
            results.append({**row, "error": "缺失或无法读取"})
            continue
        # 基线报告固定使用原始方法，便于复现历史结果。
        hits = list(search.find_papers(row["query"], 5, INDEX, method="legacy"))
        ids = [Path(hit[0]).stem for hit in hits]
        results.append({**row, "prediction": predictions[file], "hits": ids,
                        "rank": ids.index(file.stem) + 1 if file.stem in ids else None})
    return results


def evaluate_images(language):
    results = []
    for row in cases("images.tsv"):
        expected = list(map(int, row["ids"].split()))
        hits = [int(Path(path).stem) for path, _ in images.find_images(row[language], 5)]
        rank = next((n for n, hit in enumerate(hits, 1) if hit in expected), None)
        results.append({"query": row[language], "expected": expected, "hits": hits, "rank": rank})
    return results


def summary(name, rows):
    valid = [row for row in rows if "error" not in row]
    ranks = [row["rank"] for row in valid]
    print(name, len(valid), "/", len(rows))
    if name == "papers":
        print("分类正确", sum(r["prediction"] == r["topic"] for r in valid))
    for k in (1, 3, 5):
        print(f"Hit@{k}", sum(rank is not None and rank <= k for rank in ranks))


def main():
    folder = DATA.parent / "coco128/images/train2017"
    expected = {str(file.resolve()) for file in folder.glob("*.jpg")}
    indexed = storage.load_index(images.INDEX)[0] if images.INDEX.exists() else []
    if len(expected) != 128 or set(indexed) != expected:
        raise ValueError("请先对 COCO128 全部图片建库")
    results = {"papers": evaluate_papers(), "zh": evaluate_images("zh"),
               "en": evaluate_images("en")}
    for name, rows in results.items():
        summary(name, rows)
    (ROOT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                       encoding="utf-8")


if __name__ == "__main__":
    main()
