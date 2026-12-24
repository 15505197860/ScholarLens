# ScholarLens

本地多模态科研助手。当前版本支持 PDF 建库、跨语言论文搜索和原文页码定位。

## 环境

在项目根目录使用 Python 3.12。首次运行会从 Hugging Face 加载多语言模型 `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`。已有缓存时可离线运行。

```powershell
conda activate agent
python -m pip install -r requirements.txt
```

## 论文检索

把可复制文本的 PDF 放入 `data/papers`，例如 [Transformer](https://arxiv.org/pdf/1706.03762)、[BERT](https://arxiv.org/pdf/1810.04805) 和 [ResNet](https://arxiv.org/pdf/1512.03385)。

```powershell
python main.py index_papers data/papers
python main.py search_paper "哪篇论文提出了自注意力架构？" --top-k 1
python main.py search_paper "Transformer" --files-only
```

每次建库都会递归扫描指定目录，用新索引替换 `.scholarlens/papers.npz`。移动或修改论文后请重新建库。

PyMuPDF 按页提取文本，按模型的输入长度切分，相邻片段重叠 24 个词元。检索按向量余弦相似度排序，遇到内置词表中的中文术语时补充英文查询词，并给包含这些术语的片段加分。每篇论文只返回得分最高的片段，页码从 PDF 第一页开始计数。
