"""论文片段的 BM25 检索与论文级排名融合。"""

import re
import unicodedata

import numpy as np


TOKENS = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")


def tokenize(text):
    # 用相邻汉字组成词项，避免 PDF 中偶然出现的单个汉字主导检索。
    tokens = []
    for word in TOKENS.findall(unicodedata.normalize("NFKC", text).lower()):
        if word.isascii():
            tokens.append(word)
        else:
            tokens.extend(word[i:i + 2] for i in range(len(word) - 1))
    return tokens


def build_bm25(texts):
    import bm25s

    model = bm25s.BM25(method="lucene")
    model.index([tokenize(text) for text in texts], show_progress=False)
    return model


def bm25_scores(model, query):
    tokens = list(dict.fromkeys(tokenize(query)))
    if not tokens:
        return None
    return model.get_scores(tokens)


def paper_ranking(chunks, scores, positive_only=False):
    # 同一篇论文只保留命中最好的片段，防止长论文重复占位。
    ranked = {}
    if scores is None:
        return ranked
    for i in np.argsort(-scores, kind="stable" if positive_only else "quicksort"):
        if positive_only and scores[i] <= 0:
            break
        ranked.setdefault(chunks[i][0], int(i))
    return ranked


def reciprocal_rank_fusion(semantic, lexical, limit=20, k=60):
    scores, evidence = {}, {}
    best_ranks = {}
    for ranking in (semantic, lexical):
        for rank, (path, index) in enumerate(ranking.items(), start=1):
            if rank > limit:
                break
            scores[path] = scores.get(path, 0) + 1 / (k + rank)
            # 选择名次更靠前的一路提供原文，平局时保留语义片段。
            if rank < best_ranks.get(path, limit + 1):
                best_ranks[path] = rank
                evidence[path] = index
    return [(evidence[path], scores[path]) for path in sorted(scores, key=scores.get, reverse=True)]
