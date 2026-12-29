import re
from contextlib import ExitStack
from functools import lru_cache

import numpy as np
import pymupdf

from .lexical import bm25_scores, build_bm25, paper_ranking, reciprocal_rank_fusion
from .papers import load_model, paper_files, read_paper
from .storage import INDEX_DIR, library_guard, load_index, save_index


INDEX = INDEX_DIR / "papers.npz"
METHODS = ("legacy", "semantic", "bm25", "hybrid")
DEFAULT_METHOD = "semantic"
TERMS = {
    "自注意力": "self-attention",
    "多头注意力": "multi-head attention",
    "残差": "residual",
    "预训练": "pre-training",
    "编码器": "encoder",
    "解码器": "decoder",
}


def index_papers(directory, index=INDEX):
    with library_guard():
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
        changed = False
        for chunk in chunks:
            if chunk[0] in moved:
                chunk[0] = moved[chunk[0]]
                changed = True
        if changed:
            save_index(index, chunks, vectors)


def search_paper(query, top_k, files_only, method=DEFAULT_METHOD):
    for path, page, snippet, score in find_papers(query, top_k, method=method):
        print(path)
        if not files_only:
            print(f"第 {page} 页 | 检索分数 {score:.3f}\n{snippet}\n")


@lru_cache(maxsize=2)
def load_corpus(index, modified):
    return load_index(index)


@lru_cache(maxsize=2)
def load_bm25(index, modified):
    chunks, _ = load_corpus(index, modified)
    return build_bm25(chunk[2] for chunk in chunks)


def find_papers(query, top_k, index=INDEX, method=DEFAULT_METHOD):
    if not query.strip() or top_k < 1:
        raise ValueError("请输入查询内容，且 --top-k 必须为正整数")
    if not index.exists():
        raise ValueError("请先运行 index_papers 建库")
    if method not in METHODS:
        raise ValueError(f"未知的检索方式：{method}")
    modified = index.stat().st_mtime_ns
    chunks, vectors = load_corpus(index, modified)
    if method == "legacy":
        scores = text_scores(query, [chunk[2] for chunk in chunks], vectors)
        hits = [(i, scores[i]) for i in paper_ranking(chunks, scores).values()]
    else:
        hits = ranked_hits(query, method, chunks, vectors, index, modified, top_k)
    for i, score in hits[:top_k]:
        yield *chunks[i], float(score)


def ranked_hits(query, method, chunks, vectors, index, modified, top_k):
    if method in ("semantic", "hybrid"):
        semantic = vectors @ load_model().encode(query, normalize_embeddings=True)
        semantic_rank = paper_ranking(chunks, semantic)
    if method in ("bm25", "hybrid"):
        lexical = bm25_scores(load_bm25(index, modified), query)
        lexical_rank = paper_ranking(chunks, lexical, positive_only=True)
    if method == "hybrid":
        return reciprocal_rank_fusion(semantic_rank, lexical_rank, limit=max(20, top_k))
    if method == "bm25":
        return [(i, lexical[i]) for i in lexical_rank.values()]
    return [(i, semantic[i]) for i in semantic_rank.values()]


def normalize_title(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def find_evidence(queries, titles, index=INDEX):
    if not index.exists():
        raise ValueError("请先导入论文库")
    chunks, vectors = load_corpus(index, index.stat().st_mtime_ns)
    embeddings = load_model().encode(queries, normalize_embeddings=True)
    first_pages = {}
    for path, page, text in chunks:
        if page == 1 and len(first_pages.get(path, [])) < 2:
            first_pages.setdefault(path, []).append(text)
    groups = []
    for scores, title in zip(embeddings @ vectors.T, titles, strict=True):
        selected = {}
        order = np.argsort(-scores)
        normalized = normalize_title(title)
        matches = [path for path, snippets in first_pages.items()
                   if len(normalized.split()) >= 4
                   and any(f" {normalized} " in f" {normalize_title(snippet)} " for snippet in snippets)]
        if len(matches) == 1:
            path = matches[0]
            limits = {path: 6}
            # 明确指定原论文时保留首页摘要，再从同一篇补充相关页。
            selected[path, 1] = first_pages[path][0]
            pages = {path: {1}}
        else:
            ranking = dict.fromkeys(chunks[i][0] for i in order)
            pages = {path: set() for path in list(ranking)[:3]}
            limits = dict(zip(pages, (4, 2, 1)))
        # 为每个子问题保留独立的候选页，避免证据被其他问题挤出。
        for i in order:
            path, page, _ = chunks[i]
            if path in pages and page not in pages[path] and len(pages[path]) < limits[path]:
                pages[path].add(page)
                selected.setdefault((path, page), chunks[i][2])
            if sum(map(len, pages.values())) == sum(limits.values()):
                break
        groups.append(selected)
    extracted = {}
    # 按 PDF 文本块重新读取命中页，保留双栏中各段落原有的顺序。
    with ExitStack() as stack:
        documents = {}
        unique_pages = {key: value for group in groups for key, value in group.items()}
        for (path, page), snippet in unique_pages.items():
            if path not in documents:
                try:
                    documents[path] = stack.enter_context(pymupdf.open(path))
                except (OSError, RuntimeError, ValueError):
                    documents[path] = None
            document = documents[path]
            paragraphs = []
            if document is not None and 1 <= page <= len(document):
                blocks = document[page - 1].get_text("blocks")
                paragraphs = [" ".join(block[4].split())[:1600] for block in blocks if block[6] == 0]
            extracted[path, page] = [text for text in paragraphs if text] or [snippet]
    return [[(path, page, extracted[path, page]) for path, page in group] for group in groups]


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
