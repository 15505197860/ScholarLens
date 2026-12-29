"""在同一论文索引上比较四种检索方式。"""

import json
from pathlib import Path

from scholarlens import search

from .run import INDEX, ROOT, cases


def compare():
    if not INDEX.exists():
        raise ValueError("请先运行 python -m evaluation.run 建立评测索引")
    rows = cases("papers.tsv")
    chunks, _ = search.load_corpus(INDEX, INDEX.stat().st_mtime_ns)
    if {Path(row[0]).stem for row in chunks} != {row["arxiv_id"] for row in rows}:
        raise ValueError("评测索引需包含课程清单中的全部论文")

    output = {"metrics": {}, "queries": [{**row, "methods": {}} for row in rows]}
    for method in search.METHODS:
        ranks = []
        for row in output["queries"]:
            hits = [Path(hit[0]).stem for hit in search.find_papers(row["query"], 5, INDEX, method)]
            rank = hits.index(row["arxiv_id"]) + 1 if row["arxiv_id"] in hits else None
            row["methods"][method] = {"hits": hits, "rank": rank}
            ranks.append(rank)
        metrics = {f"hit_at_{k}": sum(rank is not None and rank <= k for rank in ranks)
                   for k in (1, 3, 5)}
        metrics["mrr_at_5"] = round(sum(1 / rank for rank in ranks if rank) / len(rows), 4)
        output["metrics"][method] = metrics
        print(method, metrics, flush=True)

    destination = ROOT / "retrieval_results.json"
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    compare()
