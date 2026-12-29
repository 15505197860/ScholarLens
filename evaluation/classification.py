"""在同一组公开论文标签上比较归档分类方法。"""

import json

from scholarlens.archive import classify_baseline
from scholarlens.classification import REVIEW_MARGIN, rank_topics

from .run import DATA, ROOT, cases


def metrics(rows, topics, method):
    per_topic = {topic: {"correct": 0, "total": 0} for topic in topics}
    covered = 0
    for row in rows:
        prediction = row["methods"].get(method, {})
        group = per_topic[row["topic"]]
        group["total"] += 1
        group["correct"] += prediction.get("topic") == row["topic"]
        covered += bool(prediction)
    return {"correct": sum(score["correct"] for score in per_topic.values()),
            "total": len(rows), "classified": covered, "topics": per_topic}


def main():
    rows = [{**row, "file": row["arxiv_id"] + ".pdf", "methods": {}} for row in cases("papers.tsv")]
    topics = list(dict.fromkeys(row["topic"] for row in rows))
    files = [DATA / "papers" / row["file"] for row in rows]
    if any(not path.is_file() for path in files):
        raise ValueError("请先准备全部课程论文")

    by_file = {row["file"]: row["methods"] for row in rows}
    for path, topic in classify_baseline(files, topics):
        by_file[path.name]["legacy"] = {"topic": topic}

    variants = {
        "abstract": {"use_title": False, "use_cues": False},
        "title_abstract": {"use_title": True, "use_cues": False},
        "full": {"use_title": True, "use_cues": True},
    }
    for method, options in variants.items():
        for path, prediction in rank_topics(files, topics, **options):
            by_file[path.name][method] = {
                "topic": prediction.topic, "alternative": prediction.alternative,
                "margin": prediction.margin, "needs_review": prediction.needs_review,
            }
    summary = {method: metrics(rows, topics, method) for method in ("legacy", *variants)}
    for method, score in summary.items():
        print(method, score, flush=True)
    review = [row for row in rows if row["methods"].get("full", {}).get("needs_review")]
    print("需复核", len(review), "其中误分",
          sum(row["topic"] != row["methods"]["full"]["topic"] for row in review))
    result = {"review_margin": REVIEW_MARGIN, "metrics": summary, "papers": rows}
    (ROOT / "classification_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
