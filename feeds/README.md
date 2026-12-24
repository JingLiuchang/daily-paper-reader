# 每日论文 JSON 订阅

从 [latest.json](latest.json) 获取最新单日日报。公开接口无需登录。Agent 可直接读取 Raw 地址，也可以使用 GitHub Pages 的同名路径。

```text
https://raw.githubusercontent.com/JingLiuchang/daily-paper-reader/main/feeds/latest.json
https://jingliuchang.github.io/daily-paper-reader/feeds/latest.json
```

按研究方向订阅时，把 `latest.json` 换成 `topic_files` 中对应的文件名。当前支持 [vector-ann](vector-ann.json)、[agent](agent.json)、[agent-bench](agent-bench.json) 和 [agent-trace](agent-trace.json)。新分类会自动加入总表。已有分类即使暂停或当天没有入选论文，也会提供当期的空列表。

## Agent 读取示例

```python
import json
from urllib.request import urlopen

url = "https://raw.githubusercontent.com/JingLiuchang/daily-paper-reader/main/feeds/vector-ann.json"
with urlopen(url, timeout=30) as response:
    feed = json.load(response)
print(feed["report_date"], feed["generated_at"], feed["count"])
for paper in feed["papers"]:
    if paper["section"] == "deep":
        print(paper["id"], paper["title"], paper["score"], paper["markdown"])
```

## 更新和去重

- 每次成功发布单日日报时，在同一提交中更新总表和分类表。同日多次运行采用累计结果。手动 10 日及更长区间回顾单独存档。
- `report_date` 是日报使用的 UTC 日期，`generated_at` 是生成时间，`run_count` 是当日生成次数。北京早晨更新的日报可能属于前一天。用日期和生成时间判断新旧，遇到缓存导致不同表时间不一致时稍后重试。
- `papers` 按日报顺序排列。用 `id` 跨日期和分类去重，保留 `versioned_id` 识别 arXiv 版本。每篇只在总表出现一次，可以同时属于多个 `topics`。分类来自日报的研究方向标签。
- `section` 为 `deep`（精读）或 `quick`（速读）。`score` 为数值或 null，`reason` 为推荐理由，`tldr` 为简述，`abstract` 为原文摘要。论文的 `published` 和日报日期含义不同。
- `markdown` 指向论文解读，`fulltext` 指向已存档的正文文本，缺失时为 null。`pdf` 指向来源网站。按需读取这些链接即可。
- `schema_version` 为 1。总表的 `topic_files` 提供分类名与相对文件名的映射。分类表的 `topic` 标明所选分类。`by_section` 和 `by_topic` 统计当前文件中的论文，多标签论文会在各自分类中计数。

历史日报可读取 `docs/YYYYMM/DD/_daily_state.json` 和同目录的 `papers.meta.json`。前者的 `route` 对应后者的 `paper_id`。
