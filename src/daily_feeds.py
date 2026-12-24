"""Publish public JSON feeds from one completed, cumulative daily report."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from urllib.parse import quote

if __package__:
    from .daily_history import canonical_id
    from .daily_report_state import load_daily_state
    from .source_config import load_config_with_source_migration
    from .subscription_plan import build_pipeline_inputs
else:
    from daily_history import canonical_id
    from daily_report_state import load_daily_state
    from source_config import load_config_with_source_migration
    from subscription_plan import build_pipeline_inputs


def topic_file(label: str) -> str:
    # Keep ordinary tag names readable. Reserve latest.json and never use paths
    # supplied by a profile, a paper, or a previous feed as output filenames.
    if label != "latest" and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", label):
        return label + ".json"
    digest = hashlib.sha256(label.encode("utf-8")).hexdigest()[:16]
    return f"topic.{digest}.json"


def _utc(timestamp: str) -> str:
    return datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S UTC").replace(
        tzinfo=timezone.utc
    ).isoformat()


def _papers(state: dict, meta: dict, folder: Path, raw: str) -> list[dict]:
    # The metadata index uses the Markdown route as paper_id, whereas the
    # cumulative state stores the versioned source ID and route separately.
    details = {p["paper_id"]: p for p in meta["papers"]}
    routes = {p["route"] for p in state["papers"]}
    if (meta.get("errors") or len(details) != len(meta["papers"])
            or meta["count"] != len(details) or routes != details.keys()
            or len(routes) != len(state["papers"])):
        raise ValueError("Daily metadata does not match the cumulative paper list")

    papers = []
    for row in state["papers"]:
        route = row["route"]
        info = details[route]
        fulltext = folder / (Path(route).name + ".txt")
        topics = sorted({tag["label"] for tag in row["tags"] if tag["kind"] == "query"})
        papers.append({
            "id": canonical_id(row["paper_id"]),
            "versioned_id": row["paper_id"],
            "title": info.get("title_en") or row["title"],
            "topics": topics,
            "section": row["section"],
            "score": row["score"],
            "reason": row["evidence"] or info.get("evidence"),
            "tldr": info.get("tldr"),
            "published": info.get("date"),
            "authors": info.get("authors"),
            "pdf": info.get("pdf"),
            "markdown": f"{raw}/docs/{quote(route)}.md",
            "fulltext": f"{raw}/docs/{quote(route)}.txt" if fulltext.is_file() else None,
            "abstract": info.get("abstract_en"),
            "updated_at": _utc(row["updated_at"]) if row["updated_at"] else None,
        })
    return papers


def publish(root: Path, token: str, repository: str, topics: list[str]) -> None:
    if not re.fullmatch(r"[0-9]{8}", token):
        raise ValueError("Only a single YYYYMMDD report can be published")
    day = datetime.strptime(token, "%Y%m%d").date().isoformat()
    if not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("Expected an owner/repository name")

    folder = root / "docs" / token[:6] / token[6:]
    state = load_daily_state(str(folder / "_daily_state.json"))
    meta = json.loads((folder / "papers.meta.json").read_text(encoding="utf-8"))
    if state.get("date") != token or meta["date"] != day:
        raise ValueError("Wrong daily report date")
    generated = _utc(state["generated_at"])
    raw = f"https://raw.githubusercontent.com/{repository}/main"
    papers = _papers(state, meta, folder, raw)

    out = root / "feeds"
    latest = out / "latest.json"
    labels = set(topics).union(t for p in papers for t in p["topics"])
    if latest.exists():
        previous = json.loads(latest.read_text(encoding="utf-8"))
        if (day, generated) < (previous["report_date"], previous["generated_at"]):
            raise ValueError("Refusing to roll the daily feed back to an older report")
        # Keep existing subscription URLs current, even when a topic is paused.
        labels.update(previous["topic_files"])

    files = {label: topic_file(label) for label in sorted(labels)}
    common = {
        "schema_version": 1,
        "report_date": day,
        "generated_at": generated,
        "run_count": state["run_count"],
        "ref": "main",
    }

    def encode(items, topic=None):
        by_topic = Counter(t for p in items for t in p["topics"])
        for label in files if topic is None else (topic,):
            by_topic.setdefault(label, 0)
        sections = Counter(p["section"] for p in items)
        payload = {
            **common, "topic": topic, "count": len(items),
            "by_section": {s: sections[s] for s in ("deep", "quick")},
            "by_topic": dict(by_topic),
        }
        if topic is None:
            payload["topic_files"] = files
        payload["papers"] = items
        return json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"

    # Validate and serialize the complete set before replacing any file. The
    # workflow publishes the feeds and the corresponding docs in one commit.
    outputs = {name: encode([p for p in papers if tag in p["topics"]], tag)
               for tag, name in files.items()}
    outputs["latest.json"] = encode(papers)
    out.mkdir(exist_ok=True)
    for name, content in outputs.items():
        (out / name).write_text(content, encoding="utf-8")
    print(f"Published {day}: {len(papers)} papers across {len(files)} topics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, help="Daily report token YYYYMMDD")
    parser.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY", ""))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = load_config_with_source_migration(str(root / "config.yaml"), write_back=False)
    publish(root, args.date, args.repository, build_pipeline_inputs(config)["tags"])


if __name__ == "__main__":
    main()
