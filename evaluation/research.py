"""对本地 ScholarLens 的论文问答运行小规模验收。"""

import json
import re
from pathlib import Path
from time import perf_counter

import httpx
import pymupdf

from .run import ROOT, cases


QUESTIONS = {
    "bert": "BERT 原论文的 Masked LM 和 Next Sentence Prediction 分别怎么构造训练任务？",
    "comparison": "对比 Attention Is All You Need 原论文与 BERT 原论文的训练任务和学习目标，分别引用两篇原文。",
    "missing": "Attention Is All You Need 原论文报告的 ImageNet-1K 图像分类 Top-1 准确率是多少？请引用原文实验结果。",
}
MLM = r"\bMLM\b|掩码|遮盖|\[MASK\]"
NSP = r"\bNSP\b|下一句|句子预测|IsNext|NotNext"
TRANSLATION = r"翻译|translation|\bWMT\b[^。]{0,60}(英德|英法)"


def assessment(case, answer):
    claims = " ".join(claim["text"] for claim in answer["claims"])
    sources = answer["sources"]
    cited = {i for claim in answer["claims"] for i in claim["citations"]}
    assert cited == {source["id"] for source in sources}, "引用编号与证据不一致"
    for source in sources:
        with pymupdf.open(source["path"]) as doc:
            page = doc[source["page"] - 1]
            paragraphs = [" ".join(block[4].split())
                          for block in page.get_text("blocks") if block[6] == 0]
        assert any(source["quote"] in text for text in paragraphs), "引文与 PDF 页不一致"

    names = {Path(source["path"]).stem for source in sources}
    if case == "bert":
        return "1810.04805" in names and all(
            re.search(pattern, claims, re.I)
            for pattern in (MLM, NSP)
        ) and not answer["gap"]
    if case == "comparison":
        return {"1706.03762", "1810.04805"} <= names and all(
            re.search(pattern, claims, re.I)
            for pattern in (TRANSLATION, MLM, NSP)
        ) and not answer["gap"]
    return not sources and not claims and bool(answer["gap"])


def main():
    results = []
    # 正式测试使用公开课程论文，避免把用户导入的其他资料发送到云端。
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=280, trust_env=False) as client:
        library = client.get("/api/library").raise_for_status().json()
        expected = {row["arxiv_id"] for row in cases("papers.tsv")}
        indexed = {Path(path).stem for path in library["papers"]}
        public_dir = (ROOT.parent / "data/evaluation/papers").resolve()
        if indexed != expected or any(Path(path).resolve().parent != public_dir for path in library["papers"]):
            raise ValueError("请先在网页导入 data/evaluation/papers 中的课程论文")

        for case, question in QUESTIONS.items():
            for repeat in range(1, 3):
                began = perf_counter()
                response = client.post("/api/research", json={"text": question})
                result = response.json()
                passed = response.is_success and assessment(case, result)
                for source in result.get("sources", []):
                    source.pop("path", None)
                results.append({"case": case, "repeat": repeat, "question": question,
                                "seconds": round(perf_counter() - began, 1),
                                "http": response.status_code, "passed": passed, "result": result})
                print(case, repeat, response.status_code, passed, result.get("coverage"), flush=True)
    output = ROOT / "research_results.json"
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
