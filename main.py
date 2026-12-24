import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pymupdf


MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
INDEX = Path(__file__).resolve().parent / ".scholarlens" / "papers.npz"
TERMS = {
    "自注意力": "self-attention",
    "多头注意力": "multi-head attention",
    "残差": "residual",
    "预训练": "pre-training",
    "编码器": "encoder",
    "解码器": "decoder",
}


def load_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL)


def read_pages(path):
    with pymupdf.open(path) as pdf:
        for page in pdf:
            text = " ".join(page.get_text(sort=True).split())
            if text:
                yield [str(path), page.number + 1, text]


def index_papers(directory):
    if not directory.is_dir():
        raise ValueError(f"目录不存在：{directory}")
    papers = sorted(p for p in directory.resolve().rglob("*")
                    if p.is_file() and p.suffix.lower() == ".pdf")
    pages = []
    for path in papers:
        try:
            content = list(read_pages(path))
        except (RuntimeError, ValueError, OSError) as error:
            print(f"跳过 {path}：{error}")
            continue
        if not content:
            print(f"跳过无可读文本的 PDF：{path}")
        pages.extend(content)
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
    INDEX.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=INDEX.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        with temporary.open("wb") as output:
            np.savez_compressed(output, vectors=vectors, chunks=json.dumps(chunks))
        os.replace(temporary, INDEX)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"已索引 {len({p[0] for p in pages})} 篇论文，{len(pages)} 页，{len(chunks)} 个片段")


def search_paper(query, top_k, files_only):
    if not query.strip() or top_k < 1:
        raise ValueError("请输入查询内容，且 --top-k 必须为正整数")
    if not INDEX.exists():
        raise ValueError("请先运行 index_papers 建库")
    with np.load(INDEX, allow_pickle=False) as data:
        chunks = json.loads(data["chunks"].item())
        vectors = data["vectors"]
    model = load_model()
    terms = [english for chinese, english in TERMS.items() if chinese in query]
    expanded = " ".join([query, *terms])
    scores = vectors @ model.encode(expanded, normalize_embeddings=True)
    # Reward exact technical terms in addition to semantic similarity.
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


def main():
    parser = argparse.ArgumentParser(description="ScholarLens 论文检索")
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index_papers")
    index.add_argument("directory", type=Path)
    search = commands.add_parser("search_paper")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument("--files-only", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "index_papers":
            index_papers(args.directory)
        else:
            search_paper(args.query, args.top_k, args.files_only)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
