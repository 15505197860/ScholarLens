# ScholarLens

本地多模态科研助手。当前版本支持 PDF 建库、跨语言论文搜索、原文页码定位和自动分类归档。

## 项目要求与进度

课程原文见 [Experiment2.md](Experiment2.md)。根目录的 `main.py` 提供统一命令行入口，`scholarlens/` 存放业务代码。

| 课程要求 | 进度 |
| --- | --- |
| 论文建库与检索 | 已实现 `index_papers`、`search_paper` |
| 单篇与批量分类 | 已实现 `add_paper`、`organize_papers` |
| 图片建库与以文搜图 | 待实现 `index_images`、`search_image` |
| 演示与提交 | 待补充运行截图，最终提交 GitHub 仓库链接 |

课程提供 50 篇论文和 COCO128 的 128 张图片用于测试。当前使用 3 篇论文验证流程。

## 目录结构

- `main.py` 解析命令行参数。
- `scholarlens/papers.py` 读取 PDF 并加载模型。
- `scholarlens/search.py` 构建索引、搜索片段并更新文件路径。
- `scholarlens/archive.py` 分类并移动论文。
- `data/` 和 `.scholarlens/` 分别存放本地数据和索引，均由 Git 忽略。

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

## 分类归档

下列命令分别演示单篇和批量归档。使用 `--dry-run` 预览路径，去掉该参数后执行移动。

```powershell
python main.py add_paper data/papers/ResNet.pdf --topics "CV,NLP,RL" --dry-run
python main.py add_paper data/papers/ResNet.pdf --topics "CV,NLP,RL"
python main.py organize_papers data/papers --topics "CV,NLP,RL" --dry-run
python main.py organize_papers data/papers --topics "CV,NLP,RL"
```

单篇归档在论文所在目录下创建主题文件夹。批量归档递归扫描指定目录，将 PDF 移到该目录下的主题文件夹。目标重名时跳过。已建库的论文会同步更新索引路径，新论文需要重新建库才能搜索。

分类优先读取前两页中的摘要，缺少摘要时使用开头文本。模型将论文内容与主题描述做向量匹配，并根据命中的领域术语加分。支持自定义主题，常见缩写如 CV、NLP、RL 会展开为英文领域描述。
