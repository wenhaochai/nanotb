#!/usr/bin/env python3
"""Data build step 1: normalize raw OpenHands parquet rows into structured JSONL trajectory records.

Source:
  flash  nvidia/Open-SWE-Traces v1.1, data/openhands/deepseek_v4_flash_0731/{scale-swe,swe-rebench-v2}/*.parquet

Record schema:
  {id, model, dataset, task_source, instance_id, repo, repo_key, language, category, license, resolved,
   finish_reason, system, messages: [{role: user|assistant|tool, content, thinking?, tool_calls?: [{name, arguments}]}],
   tools}
  - assistant `content` has any <think>...</think> stripped into `thinking` (kept as context, never scored).
  - tool-call `arguments` is a JSON string.

Usage:
  python data/convert.py --source flash --raw-dir ./raw_data --out-dir ./work [--limit N]
"""
import argparse
import glob
import gzip
import json
import os
import re

THINK = re.compile(r"<think>(.*?)</think>\s*", re.S)


def norm_messages(msgs):
    """Return (system, messages) in normalized record format."""
    system, out = None, []
    for m in msgs:
        r, c = m.get("role"), m.get("content") or ""
        if isinstance(c, list):
            c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
        if r == "system":
            system = c
            continue
        rec = {"role": r, "content": c}
        if r == "assistant":
            th = [m["reasoning_content"]] if m.get("reasoning_content") else []
            th += THINK.findall(c)
            rec["content"] = THINK.sub("", c).strip()
            if th:
                rec["thinking"] = "\n\n".join(t.strip() for t in th)
            calls = []
            for tc in m.get("tool_calls") or []:
                f = tc.get("function", tc)
                a = f.get("arguments")
                calls.append({
                    "name": f.get("name"),
                    "arguments": a if isinstance(a, str) else json.dumps(a, ensure_ascii=False),
                })
            if calls:
                rec["tool_calls"] = calls
        elif r not in ("user", "tool"):
            continue
        out.append(rec)
    return system, out


def find_flash_parquets(raw_dir):
    patterns = [
        os.path.join(raw_dir, "data", "openhands", "deepseek_v4_flash_0731", "*", "*.parquet"),
        os.path.join(raw_dir, "open_swe_traces", "data", "openhands", "deepseek_v4_flash_0731", "*", "*.parquet"),
    ]
    for pat in patterns:
        files = sorted(glob.glob(pat))
        if files:
            return files
    raise FileNotFoundError(
        f"No DeepSeek-V4-Flash parquet shards found under {raw_dir} "
        "(expected data/openhands/deepseek_v4_flash_0731/*/*.parquet)"
    )


def load_flash(raw_dir, limit=0):
    import pyarrow.parquet as pq

    rows = []
    for f in find_flash_parquets(raw_dir):
        src = os.path.basename(os.path.dirname(f))
        for b in pq.ParquetFile(f).iter_batches(batch_size=512):
            for r in b.to_pylist():
                md = r["metadata"] if isinstance(r["metadata"], dict) else json.loads(r["metadata"] or "{}")
                msgs = r["messages"] if isinstance(r["messages"], list) else json.loads(r["messages"])
                system, ms = norm_messages(msgs)
                tl = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
                tools = json.dumps([json.loads(x) if isinstance(x, str) else x for x in tl], ensure_ascii=False)
                rows.append({
                    "id": "flash/" + r["trajectory_id"],
                    "model": "DeepSeek-V4-Flash-0731",
                    "dataset": "nvidia/Open-SWE-Traces@v1.1",
                    "task_source": src,
                    "instance_id": r["instance_id"],
                    "repo": r["repo"],
                    "language": r["language"],
                    "category": md.get("category"),
                    "license": r["license"],
                    "resolved": int(r["resolved"]),
                    "finish_reason": None,
                    "system": system,
                    "messages": ms,
                    "tools": tools,
                })
                if limit and len(rows) >= limit:
                    return rows
    return rows


def repo_key_of(r):
    """Lowercased owner_repo split key."""
    if r.get("repo"):
        return r["repo"].replace("/", "_").lower()
    return r["instance_id"].rsplit("_pr", 1)[0].lower()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", choices=["flash"], default="flash", help="Upstream trajectory source to normalize")
    ap.add_argument("--raw-dir", required=True, help="Directory containing downloaded Open-SWE-Traces parquet shards")
    ap.add_argument("--out-dir", required=True, help="Output work directory for normalized .jsonl.gz files")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on rows for smoke testing (0 = all)")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    fl = load_flash(a.raw_dir, a.limit)
    for r in fl:
        r["repo_key"] = repo_key_of(r)

    out_path = os.path.join(a.out_dir, "flash.jsonl.gz")
    with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=1) as f:
        for r in fl:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cap = f", limit={a.limit}" if a.limit else ""
    print(f"flash: {len(fl)} rows -> {out_path} (repo missing: {sum(r['repo'] is None for r in fl)}{cap})")


if __name__ == "__main__":
    main()
