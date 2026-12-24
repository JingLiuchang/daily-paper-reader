import json
import os
from pathlib import Path
import sys

import pytest

from src import main as pipeline
from src.daily_feeds import publish


ROOT = Path(__file__).resolve().parents[1]
TOKEN = "20261223"
REPO = "reader/papers"


def report(root, topics=("agent", "vector-ann"), token=TOKEN):
    folder = root / "docs" / token[:6] / token[6:]
    folder.mkdir(parents=True, exist_ok=True)
    route = f"{token[:6]}/{token[6:]}/2612.10001v2-a-benchmark"
    state = {
        "date": token, "run_count": 2, "generated_at": "2026-12-23 23:44:06 UTC",
        "papers": [{
            "paper_id": "2612.10001v2", "route": route, "title": "Benchmark",
            "section": "deep", "score": "9.0", "evidence": "符合研究方向",
            "tags": [{"kind": "query", "label": t} for t in topics]
                    + [{"kind": "keyword", "label": "keyword-only"}],
        }],
    }
    meta = {
        "date": f"{token[:4]}-{token[4:6]}-{token[6:]}", "count": 1, "errors": [],
        "papers": [{"paper_id": route, "title_en": "Benchmark", "tldr": "中文摘要",
                    "abstract_en": "A benchmark.", "internal": "never publish"}],
    }
    (folder / "_daily_state.json").write_text(json.dumps(state))
    (folder / "papers.meta.json").write_text(json.dumps(meta))
    return folder


def read(root, name="latest.json"):
    return json.loads((root / "feeds" / name).read_text(encoding="utf-8"))


def test_cumulative_records_join_on_route_and_can_have_multiple_topics(tmp_path):
    report(tmp_path, ("agent", "agent", "vector-ann"))
    publish(tmp_path, TOKEN, REPO, ["agent", "agent-bench"])
    latest = read(tmp_path)
    assert latest["report_date"] == "2026-12-23"
    assert latest["generated_at"] == "2026-12-23T23:44:06+00:00"
    assert latest["run_count"] == 2 and latest["count"] == 1
    assert latest["by_topic"] == {"agent": 1, "vector-ann": 1, "agent-bench": 0}
    assert latest["by_section"] == {"deep": 1, "quick": 0}
    paper, = latest["papers"]
    assert paper["topics"] == ["agent", "vector-ann"]
    assert paper["id"] == "2612.10001" and paper["versioned_id"] == "2612.10001v2"
    assert paper["score"] == 9 and paper["tldr"] == "中文摘要"
    assert paper["markdown"].endswith("/reader/papers/main/docs/202612/23/2612.10001v2-a-benchmark.md")
    assert "internal" not in paper
    for tag in paper["topics"]:
        assert read(tmp_path, latest["topic_files"][tag])["papers"] == [paper]
    assert read(tmp_path, "agent-bench.json")["papers"] == []


def test_no_stale_items_or_unsafe_filenames(tmp_path):
    report(tmp_path, ("../escape", "latest", "向量/索引"))
    publish(tmp_path, TOKEN, REPO, [])
    first = read(tmp_path)
    assert first["topic"] is None and not (tmp_path / "escape.json").exists()
    for tag, name in first["topic_files"].items():
        assert Path(name).name == name and name != "latest.json"
        assert read(tmp_path, name)["topic"] == tag
    folder = report(tmp_path, token="20261224")
    for filename in ("_daily_state.json", "papers.meta.json"):
        path = folder / filename
        path.write_text(json.dumps({**json.loads(path.read_text()), "papers": [], "count": 0}))
    publish(tmp_path, "20261224", REPO, [])
    for path in (tmp_path / "feeds").glob("*.json"):
        feed = read(tmp_path, path.name)
        assert feed["report_date"] == "2026-12-24" and feed["papers"] == []
    with pytest.raises(ValueError, match="older"):
        publish(tmp_path, TOKEN, REPO, [])


def test_review_or_incomplete_input_does_not_overwrite_feeds(tmp_path):
    folder = report(tmp_path)
    publish(tmp_path, TOKEN, REPO, [])

    def snapshot():
        return {p.name: p.read_bytes() for p in (tmp_path / "feeds").iterdir()}

    before = snapshot()
    with pytest.raises(ValueError, match="single"):
        publish(tmp_path, "20261214-20261223", REPO, [])
    path = folder / "papers.meta.json"
    meta = json.loads(path.read_text())
    meta["papers"][0]["paper_id"] = "wrong-route"
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="metadata"):
        publish(tmp_path, TOKEN, REPO, [])
    assert snapshot() == before


@pytest.mark.parametrize("days,daily", [(None, True), (9, True), (10, False), (12, False), (30, False)])
def test_pipeline_only_exports_single_days(monkeypatch, tmp_path, days, daily):
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    monkeypatch.setattr(pipeline, "ROOT_DIR", str(tmp_path))
    monkeypatch.setattr(pipeline, "load_arxiv_paper_setting", lambda: {"days_window": 9})
    monkeypatch.setattr(pipeline, "should_skip_fetch", lambda: True)
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    monkeypatch.setenv("DPR_RUN_DATE", "")
    monkeypatch.setattr(sys, "argv", ["main.py"] + (["--fetch-days", str(days)] if days else []))
    calls = []
    monkeypatch.setattr(pipeline, "run_step", lambda label, args, **kw: calls.append(args))
    pipeline.main()
    assert calls[-1][1].endswith("daily_feeds.py" if daily else "6.generate_docs.py")
    if daily:
        assert calls[-2][1].endswith("6.generate_docs.py")
        assert calls[-1][-2:] == ["--date", os.environ["DPR_RUN_DATE"]]
    else:
        assert not any("daily_feeds.py" in arg for args in calls for arg in args)
