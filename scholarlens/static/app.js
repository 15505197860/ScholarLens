const $ = id => document.getElementById(id);
const views = {
  papers: { title: "论文检索", directory: "data/papers", placeholder: "输入研究问题、论文标题或关键词",
    examples: ["哪篇论文提出了自注意力架构？", "图像识别中的残差网络", "BERT 预训练"] },
  research: { title: "论文问答", placeholder: "输入论文问题，或比较两个模型",
    examples: ["Transformer 和 BERT 的预训练方式有什么区别？", "Transformer 的自注意力怎样计算？"] },
  images: { title: "以文搜图", directory: "data/coco128/images/train2017", placeholder: "用一句话描述你想找的画面",
    examples: ["棒球场上的球员", "一只狗", "街道上的公交车"] },
  figures: { title: "论文图表检索", directory: "data/papers", placeholder: "输入图表内容、模型名或实验指标",
    examples: ["Transformer 模型架构图", "GLUE 测试集结果表格", "残差网络结构"] },
  archive: { title: "分类归档" }
};
let library = { papers: [], images: [], figures: [] };
let view = "papers";
let busy = false;
const results = $("results");
const preview = $("preview");

function element(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function button(text, action, className) {
  const node = element("button", text, className);
  node.type = "button";
  node.onclick = action;
  return node;
}

async function api(url, body) {
  const response = await fetch("/api/" + url, body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
  } : {});
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "请检查输入内容");
  return data;
}

function status(text, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
}

async function run(message, task) {
  if (busy) return;
  busy = true;
  status(message);
  document.querySelectorAll("button").forEach(node => node.disabled = true);
  try {
    await task();
  } catch (error) {
    status(error.message, true);
  } finally {
    busy = false;
    document.querySelectorAll("button").forEach(node => node.disabled = false);
  }
}

function showLibrary(data) {
  library = data;
  $("undoArchive").hidden = view !== "archive" || !library.archive_undo;
  $("paperCount").textContent = data.papers.length;
  $("figureCount").textContent = data.figures.length;
  $("imageCount").textContent = data.images.length;
}

function filename(path) {
  return path.split(/[\\/]/).pop();
}

function showPreview(title, content) {
  $("document").replaceChildren(element("h2", title), content);
  preview.showModal();
}

function explain(item, question) {
  const answer = element("p", library.cloud ? "正在解读…" : "在项目根目录的 .env 文件中设置 OKAI_API_KEY，重启服务后即可使用。");
  showPreview("AI 解读 · " + filename(item.path), answer);
  if (library.cloud) {
    api("explain", { question, text: item.text })
      .then(data => answer.textContent = data.answer)
      .catch(error => answer.textContent = error.message);
  }
}

function card(item, question) {
  const name = filename(item.path);
  const figure = view === "figures";
  const url = figure ? "/api/figure/" + item.number : "/api/file/" + view + "/" + library[view].indexOf(item.path);
  const paper = view !== "images";
  const page = item.page || 1;
  const image = new Image();
  image.src = view === "papers" ? url + "?page=" + page : url;
  image.alt = name;
  image.loading = "lazy";
  const open = button("", () => showPreview(name, image.cloneNode()), "photo");
  open.append(image);
  const meta = element("div", "", "meta");
  meta.append(element("strong", name));
  if (item.score !== undefined) {
    meta.append(element("span", (paper ? "检索分数 " : "相似度 ") + item.score.toFixed(3), "score"));
  }
  const article = element("article", "", paper ? "paper" : "");
  article.append(open);
  if (!paper) {
    article.append(meta);
    return article;
  }
  const body = element("div", "");
  const actions = element("div", "", "actions");
  const link = element("a", "打开 PDF · 第 " + page + " 页 ↗");
  link.href = url + (figure ? "?pdf=true" : "") + "#page=" + page;
  link.target = "_blank";
  link.rel = "noopener";
  actions.append(link);
  if (item.text && !figure) {
    actions.append(button("AI 解读", () => explain(item, question)));
  } else if (!figure) {
    actions.append(button("单篇归档", () => {
      switchView("archive");
      $("mode").value = "single";
      $("source").value = item.path;
    }));
  }
  body.append(meta, element("p", item.text || item.path), actions);
  article.append(body);
  return article;
}

function showAnswer(answer) {
  const summary = element("article", "", "research-answer");
  for (const claim of answer.claims) {
    const line = element("p", claim.text + " ");
    for (const id of claim.citations) {
      const reference = element("a", "[" + id + "]");
      reference.href = "#citation-" + id;
      line.append(reference, " ");
    }
    summary.append(line);
  }
  if (answer.gap) summary.append(element("p", answer.gap, "cloud-note"));
  results.replaceChildren(summary);
  if (!answer.sources.length) return;
  results.append(element("h2", "原文证据"));
  for (const source of answer.sources) {
    const number = library.papers.indexOf(source.path);
    const evidence = element("article", "", "research-answer");
    evidence.id = "citation-" + source.id;
    evidence.append(element("strong", "[" + source.id + "] " + source.paper + " · 第 " + source.page + " 页"),
      element("blockquote", source.quote));
    if (number >= 0) {
      const link = element("a", "查看 PDF 原文 ↗");
      link.href = "/api/file/papers/" + number + "#page=" + source.page;
      link.target = "_blank";
      link.rel = "noopener";
      evidence.append(link);
    }
    results.append(evidence);
  }
}

function switchView(next) {
  view = next;
  const config = views[view];
  const archive = view === "archive";
  const research = view === "research";
  document.querySelectorAll("nav button").forEach(node => node.classList.toggle("active", node.dataset.view === view));
  $("title").textContent = config.title;
  $("import").hidden = $("search").hidden = $("examples").hidden = archive;
  $("import").hidden = archive || research;
  $("cloudNote").hidden = !research;
  $("count").hidden = research;
  $("submitSearch").textContent = research ? "生成回答" : "搜索";
  $("archive").hidden = !archive;
  $("undoArchive").hidden = !archive || !library.archive_undo;
  results.className = view;
  results.replaceChildren();
  if (archive) {
    status("预览后确认移动，重名文件会跳过。");
    return;
  }
  $("query").placeholder = config.placeholder;
  $("query").value = "";
  $("examples").replaceChildren(...config.examples.map(text => button(text, () => {
    $("query").value = text;
    if (!research) $("search").requestSubmit();
  })));
  if (research) {
    status(library.cloud ? "" : "请配置 OKAI_API_KEY 后重启服务。");
    return;
  }
  const files = library[view];
  const unit = { papers: "篇论文", images: "张图片", figures: "个图表" };
  status(files.length ? "已入库 · " + files.length + " " + unit[view] : "请先导入目录建立索引");
  if (view === "figures") {
    let offset = 0;
    const more = button("加载更多图表", () => {
      more.remove();
      showFigureBatch();
    }, "outline");
    function showFigureBatch() {
      const batch = files.slice(offset, offset + 24);
      results.append(...batch.map(item => card(item)));
      offset += batch.length;
      if (offset < files.length) results.append(more);
    }
    showFigureBatch();
  } else {
    results.replaceChildren(...files.map(path => card({ path })));
  }
}

document.querySelectorAll("nav button").forEach(node => node.onclick = () => switchView(node.dataset.view));
$("search").onsubmit = event => {
  event.preventDefault();
  const text = $("query").value.trim();
  if (!text) return status("请输入搜索内容", true);
  if (view === "research") {
    if (!library.cloud) return status("请配置 OKAI_API_KEY 后重启服务。", true);
    results.replaceChildren();
    run("正在检索论文、核对证据并生成回答…", async () => {
      const answer = await api("research", { text });
      showAnswer(answer);
      const { covered, total } = answer.coverage;
      status("已回答 " + covered + " / " + total + " 项 · 引用 " + answer.sources.length + " 段原文");
    });
    return;
  }
  run("正在检索，首次运行需要加载模型…", async () => {
    const hits = await api("search/" + view, { text, count: Number($("count").value) });
    results.replaceChildren(...hits.map(item => card(item, text)));
    status("搜索结果 · " + hits.length + " 条");
  });
};

$("import").onclick = () => {
  $("directory").value = views[view].directory;
  $("importTitle").textContent = "导入" + { papers: "论文库", images: "图片库", figures: "论文图表" }[view];
  $("importBox").showModal();
};
$("cancel").onclick = () => $("importBox").close();
preview.querySelector(".close").onclick = () => preview.close();
$("importForm").onsubmit = event => {
  event.preventDefault();
  $("importBox").close();
  run("正在建库，请稍候…", async () => {
    showLibrary(await api("index/" + view, { path: $("directory").value.trim() }));
    switchView(view);
  });
};

$("mode").onchange = () => {
  $("source").value = $("mode").value === "single" ? library.papers[0] || "" : "data/papers";
};
$("archive").oninput = () => results.replaceChildren();
$("undoArchive").onclick = () => {
  const previous = library.archive_undo;
  if (!previous || !window.confirm("将上次归档的 " + previous.count + " 篇论文移回原目录？")) return;
  run("正在撤销归档…", async () => {
    const result = await api("undo", { path: previous.token });
    showLibrary(result.library);
    results.replaceChildren();
    status("已撤销归档 · 恢复 " + result.restored + " 篇论文");
  });
};
$("archive").onsubmit = event => {
  event.preventDefault();
  results.replaceChildren();
  run("正在分析论文主题…", async () => {
    const plan = await api("preview", {
      path: $("source").value.trim(), topics: $("topics").value, single: $("mode").value === "single"
    });
    const reviews = plan.moves.filter(item => item.needs_review).length;
    const reviewSummary = reviews ? " · " + reviews + " 篇建议复核" : "";
    status(plan.moves.length ? "归档预览 · " + plan.moves.length + " 篇" + reviewSummary : "没有需要移动的论文");
    for (const item of plan.moves) {
      const row = element("div", "", "move");
      const folder = item.target.split(/[\\/]/).at(-2);
      row.append(element("span", filename(item.source)), element("span", "→"),
        element("strong", folder + "/" + filename(item.target)));
      if (item.needs_review) {
        row.append(element("span", "建议复核 · 备选 " + item.alternative, "archive-review"));
      }
      row.title = item.source + " → " + item.target;
      results.append(row);
    }
    if (plan.moves.length) {
      results.append(button("确认移动", () => run("正在移动…", async () => {
        showLibrary(await api("move", { path: plan.token }));
        results.lastElementChild.remove();
        status("归档完成 · 已移动 " + plan.moves.length + " 篇");
      }), "primary"));
    }
  });
};

switchView("papers");
run("正在读取本地索引…", async () => {
  showLibrary(await api("library"));
  switchView(view);
});
