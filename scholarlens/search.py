import numpy as np

from .papers import load_model, paper_files, read_paper
from .storage import INDEX_DIR, load_index, save_index


INDEX = INDEX_DIR / "papers.npz"
TERMS = {
    "自注意力": "self-attention",
    "多头注意力": "multi-head attention",
    "残差": "residual",
    "预训练": "pre-training",
    "编码器": "encoder",
    "解码器": "decoder",
}


def index_papers(directory, index=INDEX):
    index_files(paper_files(directory), index)


def index_files(files, index):
    pages = [page for path in files for page in read_paper(path)]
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
    save_index(index, chunks, vectors)
    print(f"已索引 {len({p[0] for p in pages})} 篇论文，{len(pages)} 页，{len(chunks)} 个片段")


def update_paths(moved):
    if not moved:
        return
    # 论文和图表都引用同一个 PDF，归档后同步更新两份索引。
    for index in (INDEX, INDEX_DIR / "figures.npz"):
        if not index.exists():
            continue
        chunks, vectors = load_index(index)
        for chunk in chunks:
            chunk[0] = moved.get(chunk[0], chunk[0])
        save_index(index, chunks, vectors)


def search_paper(query, top_k, files_only):
    for path, page, snippet, score in find_papers(query, top_k):
        print(path)
        if not files_only:
            print(f"第 {page} 页 | 检索分数 {score:.3f}\n{snippet}\n")


def find_papers(query, top_k, index=INDEX):
    if not query.strip() or top_k < 1:
        raise ValueError("请输入查询内容，且 --top-k 必须为正整数")
    if not index.exists():
        raise ValueError("请先运行 index_papers 建库")
    chunks, vectors = load_index(index)
    scores = text_scores(query, [chunk[2] for chunk in chunks], vectors)
    seen = set()
    for i in np.argsort(-scores):
        path, page, snippet = chunks[i]
        if path in seen:
            continue
        seen.add(path)
        yield path, page, snippet, float(scores[i])
        if len(seen) == top_k:
            break


def text_scores(query, texts, vectors):
    model = load_model()
    terms = [english for chinese, english in TERMS.items() if chinese in query]
    expanded = " ".join([query, *terms])
    scores = vectors @ model.encode(expanded, normalize_embeddings=True)
    # 在语义相似度基础上，为命中专业术语的片段加分。
    if terms:
        matches = [sum(term in text.lower() for term in terms) for text in texts]
        scores += 0.15 * np.asarray(matches) / len(terms)
    return scores
