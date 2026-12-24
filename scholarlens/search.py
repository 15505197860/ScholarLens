import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from .papers import load_model, paper_files, read_paper


INDEX = Path(__file__).resolve().parents[1] / ".scholarlens" / "papers.npz"
TERMS = {
    "自注意力": "self-attention",
    "多头注意力": "multi-head attention",
    "残差": "residual",
    "预训练": "pre-training",
    "编码器": "encoder",
    "解码器": "decoder",
}


def index_papers(directory):
    pages = [page for path in paper_files(directory) for page in read_paper(path)]
    if not pages:
        raise ValueError("没有可索引的 PDF 文本")

    model = load_model()
    tokenizer = model.tokenizer
    size = model.max_seq_length - tokenizer.num_special_tokens_to_add()
    chunks = []
    for path, page, text in pages:
        offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                            truncation=False, verbose=False)["offset_mapping"]
        for start in range(0, len(offsets), size - 24):
            end = min(start + size, len(offsets))
            snippet = text[offsets[start][0]:offsets[end - 1][1]]
            chunks.append([path, page, snippet])
            if end == len(offsets):
                break
    vectors = model.encode([chunk[2] for chunk in chunks], normalize_embeddings=True)
    save_index(chunks, vectors)
    print(f"已索引 {len({p[0] for p in pages})} 篇论文，{len(pages)} 页，{len(chunks)} 个片段")


def save_index(chunks, vectors):
    # 先写入临时文件，完成后再替换旧索引。
    INDEX.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=INDEX.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        with temporary.open("wb") as output:
            np.savez_compressed(output, vectors=vectors, chunks=json.dumps(chunks))
        os.replace(temporary, INDEX)
    finally:
        temporary.unlink(missing_ok=True)


def load_index():
    with np.load(INDEX, allow_pickle=False) as data:
        return json.loads(data["chunks"].item()), data["vectors"]


def update_paths(moved):
    if not moved or not INDEX.exists():
        return
    chunks, vectors = load_index()
    for chunk in chunks:
        chunk[0] = moved.get(chunk[0], chunk[0])
    save_index(chunks, vectors)


def search_paper(query, top_k, files_only):
    if not query.strip() or top_k < 1:
        raise ValueError("请输入查询内容，且 --top-k 必须为正整数")
    if not INDEX.exists():
        raise ValueError("请先运行 index_papers 建库")
    chunks, vectors = load_index()
    model = load_model()
    terms = [english for chinese, english in TERMS.items() if chinese in query]
    expanded = " ".join([query, *terms])
    scores = vectors @ model.encode(expanded, normalize_embeddings=True)
    # 在语义相似度基础上，为命中专业术语的片段加分。
    if terms:
        matches = [sum(term in snippet.lower() for term in terms)
                   for _, _, snippet in chunks]
        scores += 0.15 * np.asarray(matches) / len(terms)
    seen = set()
    for i in np.argsort(-scores):
        path, page, snippet = chunks[i]
        if path in seen:
            continue
        seen.add(path)
        print(path)
        if not files_only:
            print(f"第 {page} 页 | 检索分数 {scores[i]:.3f}\n{snippet}\n")
        if len(seen) == top_k:
            break
