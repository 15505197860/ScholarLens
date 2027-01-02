"""对课程图表按提取、排名和裁剪三个环节分别验收。"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

from scholarlens import figures, storage

from .run import DATA, ROOT, cases


INDEX = DATA / "figures.npz"
LABEL = re.compile(rf"^(Fig(?:ure)?\.?|Table)\s+({figures.CAPTION_NUMBER})\b", re.I)


def label(caption):
    match = LABEL.match(caption)
    if match:
        return ("table " if match[1].lower() == "table" else "figure ") + match[2].lower()
    return ""


def describe(record, score):
    path, page, caption, box = record
    return {"arxiv_id": Path(path).stem, "page": page, "label": label(caption),
            "caption": caption, "box": [round(value, 2) for value in box],
            "score": round(score, 4)}


def evaluate(row, count, reviews, *, rerank=True):
    page = int(row["page"])
    ranked = [describe(record, score) for _, record, score in
              figures.find_figures(row["query"], count, index=INDEX, rerank=rerank)]
    match = next(((rank, hit) for rank, hit in enumerate(ranked, 1)
                  if (hit["arxiv_id"], hit["page"], hit["label"]) ==
                  (row["arxiv_id"], page, row["label"])), None)
    rank, target = match if match else (None, None)
    review = reviews.get(row["id"])
    crop = "not_extracted"
    if target:
        # 重新提取后若坐标改变，必须重新看图才能沿用人工结论。
        crop = review["quality"] if review and review["box"] == target["box"] else "unreviewed"
    result = {**row, "page": page, "rank": rank, "target": target, "top_three": ranked[:3], "crop": crop}
    if crop in ("complete", "partial", "wrong"):
        result["crop_note"] = review["note"]
    return result


def metrics(rows):
    ranks = [row["rank"] for row in rows if row["rank"] is not None]
    return {"queries": len(rows), "extracted": len(ranks),
            "hit_at_1": sum(rank == 1 for rank in ranks),
            "hit_at_3": sum(rank <= 3 for rank in ranks),
            "crops": dict(Counter(row["crop"] for row in rows))}


def compare_ranking(rows, count, reviews):
    baseline = [evaluate(row, count, reviews, rerank=False) for row in rows]
    revised = [evaluate(row, count, reviews) for row in rows]
    for before, after in zip(baseline, revised, strict=True):
        after["baseline_rank"] = before["rank"]
    return revised, {"baseline": metrics(baseline), "revised": metrics(revised)}


def save_audit(rows):
    folder = DATA / "figure_audit"
    folder.mkdir(exist_ok=True)
    for row in rows:
        with pymupdf.open(DATA / "papers" / (row["arxiv_id"] + ".pdf")) as pdf:
            page = pdf[row["page"] - 1]
            scale = min(490 / page.rect.width, 590 / page.rect.height)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale))
            original = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            target = row["target"]
            preview = Image.new("RGB", (1030, 650), "white")
            if target:
                box = pymupdf.Rect(target["box"])
                ImageDraw.Draw(original).rectangle([v * scale for v in box], outline="#db3639", width=2)
                zoom = min(490 / box.width, 590 / box.height)
                clipped = page.get_pixmap(clip=box, matrix=pymupdf.Matrix(zoom, zoom))
                crop = Image.frombytes("RGB", (clipped.width, clipped.height), clipped.samples)
                preview.paste(crop, (530, 44))
            preview.paste(original, (15, 44))
            draw = ImageDraw.Draw(preview)
            draw.text((15, 14), f'{row["id"]}   {row["arxiv_id"]}   PDF p.{row["page"]}   {row["label"]}', fill="black")
            draw.text((530, 14), "Indexed crop" if target else "Target was not extracted", fill="black")
            preview.save(folder / (row["id"] + ".png"))


def main():
    cli = argparse.ArgumentParser(description="课程论文图表检索评测")
    cli.add_argument("--rebuild", action="store_true", help="重建独立图表评测索引")
    cli.add_argument("--audit", action="store_true", help="输出原 PDF 页和索引裁剪的对照图")
    args = cli.parse_args()
    papers = [DATA / "papers" / (row["arxiv_id"] + ".pdf") for row in cases("papers.tsv")]
    if not all(path.is_file() for path in papers):
        raise ValueError("请先运行 python -m evaluation.download 准备课程论文")
    if args.rebuild or not INDEX.exists():
        figures.build_figure_index(papers, INDEX)

    records, _ = storage.load_index(INDEX)
    counts = Counter(Path(row[0]).stem for row in records)
    if not set(counts).issubset(path.stem for path in papers):
        raise ValueError("图表评测索引包含其他论文，请使用 --rebuild")
    review_path = ROOT / "figure_crop_review.json"
    reviews = json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists() else {}
    queries = cases("figures.tsv")
    rows, comparison = compare_ranking(queries, len(records), reviews)
    labeled = {row["id"]: row for row in queries}
    unnamed_queries = [{**labeled[row["id"]], "query": row["query"]}
                       for row in cases("figures_unnamed.tsv")]
    unnamed, unnamed_comparison = compare_ranking(unnamed_queries, len(records), reviews)

    breakdown = {kind: metrics([row for row in rows if row["kind"] == kind])
                 for kind in dict.fromkeys(row["kind"] for row in rows)}
    report = {"source_papers": len(papers), "papers_with_regions": len(counts),
              "regions": len(records), "regions_per_paper": {path.stem: counts[path.stem] for path in papers},
              "metrics": metrics(rows), "by_kind": breakdown, "queries": rows,
              "ranking_comparison": comparison,
              "unnamed_queries": {"comparison": unnamed_comparison, "queries": unnamed}}
    (ROOT / "figure_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.audit:
        save_audit(rows)
    print(f"图表索引：扫描 {len(papers)} 篇，{len(counts)} 篇提取到区域，共 {len(records)} 条")
    print("评测结果", report["metrics"])
    print("未指定论文名", unnamed_comparison)


if __name__ == "__main__":
    main()
