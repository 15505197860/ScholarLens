# ScholarLens

本地多模态科研助手，支持论文与图表检索、分类归档和中文以文搜图。

## 项目要求与进度

课程原文见 [Experiment2.md](Experiment2.md)。各阶段的问题、改动和实测结果见[优化记录](docs/optimization.md)，技术细节见[实现说明](docs/implementation.md)。

| 课程要求 | 进度 |
| --- | --- |
| 论文建库与检索 | 已实现 `index_papers`、`search_paper` |
| 单篇与批量分类 | 已实现 `add_paper`、`organize_papers` |
| 图片建库与以文搜图 | 已实现 `index_images`、`search_image` |
| 论文图表检索 | 已实现 `index_figures`、`search_figure` |
| 论文问答 | 网页支持分项检索、证据核对和原文引用 |
| 演示与提交 | [运行截图](#运行截图)已收录，最终提交 GitHub 仓库链接 |

已完成课程提供的 50 篇论文和 COCO128 全部 128 张图片的评测。论文分类准确率从 70% 提升到 90%，当前默认的纯 MiniLM 在中文论文检索中的首位命中率为 56%。查询、标签与逐条结果见[评测说明](evaluation/README.md)。

## 目录结构

- `main.py` 解析命令行参数。
- `scholarlens/papers.py` 读取 PDF 并加载模型。
- `scholarlens/search.py` 构建索引、搜索片段并更新文件路径。
- `scholarlens/classification.py` 从标题和摘要预测主题。
- `scholarlens/archive.py` 预览并移动论文。
- `scholarlens/images.py` 编码图片并执行图文检索。
- `scholarlens/figures.py` 定位论文图表并融合图注和图像特征。
- `scholarlens/storage.py` 保存和读取本地索引。
- `scholarlens/web.py` 和 `scholarlens/static/` 提供本地网页服务和界面。
- `data/` 和 `.scholarlens/` 分别存放本地数据和索引，均由 Git 忽略。

## 环境

在项目根目录使用 Python 3.12。首次运行会从 Hugging Face 加载对应模型。论文使用多语言 MiniLM，图文检索使用 Chinese-CLIP。模型文件齐全后可离线运行。

```powershell
conda activate agent
python -m pip install -r requirements.txt
```

## 本地网页

```powershell
python main.py web
```

浏览器打开 [http://127.0.0.1:8000](http://127.0.0.1:8000)。首次使用时，在论文库或图片库点击「导入目录」，填写本机目录路径。已有索引时可直接搜索。点击论文缩略图预览命中页，点击「打开 PDF」查看原文。分类归档先预览，再确认移动。按 Ctrl+C 停止服务。

网页与下方六个命令共用索引和处理逻辑。检索与分类在本地运行。

### 论文问答与云端解读

在项目根目录的 `.env` 中设置 `OKAI_API_KEY` 并重启服务。在「论文问答」可提出研究问题或比较两篇论文。纯 MiniLM 检索候选片段，云端 Agent 筛选原文证据并生成回答，引用可跳到 PDF 页码。提交问答会将问题和命中页的候选文本发送到 `sub2.okai.la`，使用 `gpt-6.2-astra`。

可以试问「BERT 原论文的 Masked LM 和 Next Sentence Prediction 分别怎么构造训练任务？」每个子问题独立检索和审查证据，缺少依据的项会单独提示。见[问答评测](evaluation/README.md#论文问答验收)。

搜索结果上的「AI 解读」使用同一云端模型，只提交当前问题和选中的片段。密钥仅由服务端读取，`.env` 已加入 Git 忽略规则。

## 论文检索

把可复制文本的 PDF 放入 `data/papers`，例如 [Transformer](https://arxiv.org/pdf/1706.03762)、[BERT](https://arxiv.org/pdf/1810.04805) 和 [ResNet](https://arxiv.org/pdf/1512.03385)。

```powershell
python main.py index_papers data/papers
python main.py search_paper "哪篇论文提出了自注意力架构？" --top-k 1
python main.py search_paper "Transformer" --files-only
```

每次建库都会递归扫描指定目录，用新索引替换 `.scholarlens/papers.npz`。移动或修改论文后请重新建库。

PyMuPDF 按页提取文本，搜索结果显示每篇论文中最匹配的片段和 PDF 页码。

网页和命令行默认使用纯 MiniLM（`semantic`），直接比较原始查询与论文片段的语义相似度。命令行可用 `--method` 选择 `hybrid`、`bm25` 或旧版 `legacy`。见[论文检索对照](evaluation/README.md#论文检索对照)。

```powershell
python main.py search_paper "视觉 Transformer" --method hybrid --top-k 5
```

## 论文图表检索

```powershell
python main.py index_figures data/papers
python main.py search_figure "Transformer 模型架构图" --top-k 3
python main.py search_figure "GLUE 测试集结果表格"
```

图表单独建库，网页「论文图表」可预览裁剪区域并跳转到来源页。当前通过图注和表注定位，复杂排版可能漏检或裁剪不完整。

50 篇课程论文共提取 1,175 个候选区域。15 道图表查询中，首位命中 10 道，前三命中且裁剪完整有 11 道。见[论文图表检索评测](evaluation/README.md#论文图表检索评测)。下载课程数据后，可用 `python main.py index_figures data/evaluation/papers` 重建全库。

## 分类归档

下列命令分别演示单篇和批量归档。使用 `--dry-run` 预览路径，去掉该参数后执行移动。

```powershell
python main.py add_paper data/papers/ResNet.pdf --topics "CV,NLP,RL" --dry-run
python main.py add_paper data/papers/ResNet.pdf --topics "CV,NLP,RL"
python main.py organize_papers data/papers --topics "CV,NLP,RL" --dry-run
python main.py organize_papers data/papers --topics "CV,NLP,RL"
```

单篇归档在论文所在目录下创建主题文件夹。批量归档递归扫描指定目录，将 PDF 移到该目录下的主题文件夹。目标重名时跳过。已建库的论文会同步更新索引路径，新论文需要重新建库才能搜索。

分类使用标题、摘要、主题描述和区分性短语。支持自定义主题。预览会标记首选和备选主题分差较小的论文，建议确认主题后再移动。见[论文分类对照](evaluation/README.md#论文分类对照)。

### 撤销上一次归档

在网页「分类归档」中点击「撤销上次归档」并确认。最近一批已移动的论文会回到原目录，论文和图表索引中的路径也会恢复。记录保存在本地，服务重启后仍可撤销。原位置有重名文件、归档后的论文已被改动，或原目录不存在时，程序会在移动前提示并停止整个批次。

```powershell
python main.py undo_archive --dry-run
python main.py undo_archive
```

## 以文搜图

下载并解压 [COCO128](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip) 到 `data/`，或指定自己的图片目录。

```powershell
python main.py index_images data/coco128/images/train2017
python main.py search_image "棒球场上的球员" --top-k 3
python main.py search_image "一只狗" --files-only
```

建库递归扫描图片目录，生成独立的 `.scholarlens/images.npz`。搜索默认返回最匹配的 5 张图片及相似度。图片增删或移动后请重新建库。

## 运行截图

### 论文检索

在 50 篇课程论文中搜索 Transformer，结果可跳到命中片段的 PDF 页码。

![论文检索结果](docs/screenshots/papers.png)

### 论文问答

BERT 原论文的两项预训练任务分别附有原文证据和 PDF 页码。

![论文问答与原文引用](docs/screenshots/research.png)

### 论文图表

在全量图表库中搜索 OpenVLA，首条结果显示第 4 页的完整架构图。

![论文图表检索结果](docs/screenshots/figures.png)

### 以文搜图

在 COCO128 中搜索「棒球场上的球员」，按相似度显示前六张图片。

![图片检索结果](docs/screenshots/images.png)

### 批量归档

用四篇论文副本预览归档。CLIP 归为 Multimodal，BLIP-2 的候选分数接近，界面提示复核。

![归档预览与复核提示](docs/screenshots/archive.png)
