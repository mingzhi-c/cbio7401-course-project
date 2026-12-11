"""用官方 API 跑 SleepSQA 基线（Claude 走 Anthropic API，GPT 走 OpenAI API）。

用法：
    export ANTHROPIC_API_KEY=...      # 跑 Claude 时需要
    export OPENAI_API_KEY=...         # 跑 GPT 时需要
    python sleepsqa/run_api.py --backend claude --data-dir DATA [--model claude-sonnet-5-5] [--effort high]
    python sleepsqa/run_api.py --backend gpt    --data-dir DATA [--model gpt-6.2-sol]      [--effort high]

DATA 是 test.jsonl 和 images/ 所在的测试集文件夹（不在本仓库里）；不写 --data-dir 时用当前目录。

常用选项：
    --data-dir DIR   测试集文件夹（默认当前目录）
    --out DIR        输出文件夹（默认 <测试集文件夹>/api_results）
    --per-task K     每个任务只跑前 K 题（试跑省钱）
    --limit N        只跑前 N 题
    --ids ID ...     只跑指定编号
    --workers W      并发数（默认 4）
    --dry-run        只打印第一题的请求内容，不调用 API

可以随时中断，再跑一次会跳过已经成功的题目（断点续跑）。

输出（默认在 <测试集文件夹>/api_results/ 下）：
    predictions/<backend>.jsonl   每行 {"id": ..., "answer": "A"}，直接给 score.py 用
    raw/<backend>.jsonl           每题的完整记录（提示词、原始回答、解析方式、停止原因、用量、耗时）
"""

import argparse
import base64
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path


# 和 README 里规定的提示词完全一致，不加任何别的内容
PROMPT = (
    "This is a {seconds}-second sleep EEG recording (channels: {channels}; band-pass 0.3-35 Hz; "
    "each row shows 30 seconds; vertical grid lines every 1 s; dashed lines at +/-37.5 uV).\n"
    "{question}\n"
    "Answer with a single letter only."
)

DEFAULT_MODELS = {"claude": "claude-sonnet-5-5", "gpt": "gpt-6.2-sol"}
MAX_RETRIES = 5        # SDK 自带的重试次数（429、5xx、网络错误）
TIMEOUT = 600          # 单次请求超时，秒


class StopRun(Exception):
    """遇到重试也解决不了的错误（密钥无效、模型名不对、额度用完等），停止整个运行。"""


def build_prompt(row):
    return PROMPT.format(seconds=row["seconds"], channels=", ".join(row["channels"]), question=row["question"])


def valid_letters(row):
    return set(re.findall(r"\(([A-Z])\)", row["question"]))


def parse_letter(text, valid):
    """从回答里取字母。返回 (字母, 解析方式)；取不出返回 ("", "none")。"""
    t = (text or "").strip()
    m = re.fullmatch(r"[\s*_`\"'(\[]*([A-Za-z])[\s*_`\"')\].:,]*", t)
    if m and m.group(1).upper() in valid:
        return m.group(1).upper(), "exact"
    m = re.search(r"answer\s*(?:is|:)?\s*[*_`\"']*\(?([A-Z])\b", t, re.IGNORECASE)
    if m and m.group(1).upper() in valid:
        return m.group(1).upper(), "answer_phrase"
    found = {x for x in re.findall(r"\(([A-Z])\)", t) if x in valid}
    if len(found) == 1:
        return found.pop(), "parenthesized"
    lines = [line.strip() for line in t.splitlines() if line.strip()]
    if lines:
        m = re.fullmatch(r"[\s*_`\"'(\[]*([A-Z])[\s*_`\"')\].:,]*", lines[-1])
        if m and m.group(1) in valid:
            return m.group(1), "last_line"
    return "", "none"


# ---------------------------------------------------------------- Claude（Anthropic API）

def claude_client():
    import anthropic
    return anthropic.Anthropic(max_retries=MAX_RETRIES, timeout=TIMEOUT)


def claude_request(args, prompt, image_b64):
    return {
        "model": args.model,
        "max_tokens": args.max_tokens,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": args.effort},
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_b64}},
                {"type": "text", "text": prompt},
            ],
        }],
    }


def claude_call(client, request):
    import anthropic
    try:
        resp = client.messages.create(**request)
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError,
            anthropic.BadRequestError) as e:
        raise StopRun(f"{type(e).__name__}: {e.message}") from e
    except anthropic.RateLimitError as e:
        raise StopRun(f"重试 {MAX_RETRIES} 次后仍被限流：{e.message}") from e
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    return {
        "response": text,
        "stop_reason": resp.stop_reason,
        "model_reported": resp.model,
        "usage": resp.usage.model_dump(exclude_none=True),
        "request_id": resp._request_id,
    }


# ---------------------------------------------------------------- GPT（OpenAI Responses API）

def gpt_client():
    import openai
    return openai.OpenAI(max_retries=MAX_RETRIES, timeout=TIMEOUT)


def gpt_request(args, prompt, image_b64):
    return {
        "model": args.model,
        "max_output_tokens": args.max_tokens,
        "reasoning": {"effort": args.effort},
        "store": False,
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": f"data:image/png;base64,{image_b64}", "detail": args.image_detail},
                {"type": "input_text", "text": prompt},
            ],
        }],
    }


def gpt_call(client, request):
    import openai
    try:
        resp = client.responses.create(**request)
    except (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError,
            openai.BadRequestError) as e:
        raise StopRun(f"{type(e).__name__}: {e.message}") from e
    except openai.RateLimitError as e:  # 包括 insufficient_quota（余额不足）
        raise StopRun(f"重试 {MAX_RETRIES} 次后仍被限流或额度不足：{e.message}") from e
    stop = resp.status
    if resp.incomplete_details is not None:
        stop = f"incomplete:{resp.incomplete_details.reason}"
    return {
        "response": (resp.output_text or "").strip(),
        "stop_reason": stop,
        "model_reported": resp.model,
        "usage": resp.usage.model_dump(exclude_none=True) if resp.usage else None,
        "request_id": resp._request_id,
    }


BACKENDS = {
    "claude": (claude_client, claude_request, claude_call),
    "gpt": (gpt_client, gpt_request, gpt_call),
}


# ---------------------------------------------------------------- 运行

def solve(row, args, client, data_dir):
    _, make_request, call = BACKENDS[args.backend]
    prompt = build_prompt(row)
    image_b64 = base64.standard_b64encode((data_dir / "images" / f"{row['id']}.png").read_bytes()).decode()
    base = {"id": row["id"], "task": row["task"], "backend": args.backend, "model": args.model, "effort": args.effort}
    start = time.time()
    try:
        result = call(client, make_request(args, prompt, image_b64))
    except StopRun:
        raise
    except Exception as e:  # noqa: BLE001  网络错误、5xx 等：记为失败，下次运行会重跑
        return {**base, "status": "failed", "error": f"{type(e).__name__}: {e}"[-2000:],
                "seconds": round(time.time() - start, 1), "time": datetime.now(timezone.utc).isoformat()}
    letter, how = parse_letter(result["response"], valid_letters(row))
    return {**base, "prompt": prompt, **result, "answer": letter, "parse": how, "status": "ok",
            "seconds": round(time.time() - start, 1), "time": datetime.now(timezone.utc).isoformat()}


def load_done(raw_path):
    done = {}
    if raw_path.exists():
        for line in raw_path.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:  # 中断时写了一半的行，忽略，这题会重跑
                continue
            if rec.get("status") == "ok":
                done[rec["id"]] = rec
    return done


def write_predictions(raw_path, pred_path, ids_in_order):
    done = load_done(raw_path)
    with pred_path.open("w") as f:
        for i in ids_in_order:
            if i in done:
                f.write(json.dumps({"id": i, "answer": done[i]["answer"]}) + "\n")
    return done


def select_rows(rows, args):
    if args.ids:
        wanted = set(args.ids)
        rows = [r for r in rows if r["id"] in wanted]
    if args.per_task:
        counts, picked = {}, []
        for r in rows:
            if counts.get(r["task"], 0) < args.per_task:
                counts[r["task"]] = counts.get(r["task"], 0) + 1
                picked.append(r)
        rows = picked
    if args.limit:
        rows = rows[: args.limit]
    return rows


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="用官方 API 跑 SleepSQA 基线")
    ap.add_argument("--backend", required=True, choices=sorted(BACKENDS))
    ap.add_argument("--model", help="模型名，默认 claude-sonnet-5-5 / gpt-6.2-sol")
    ap.add_argument("--effort", default="high", help="推理强度（默认 high）")
    ap.add_argument("--max-tokens", type=int, default=16000, help="单次回答的最大 token 数（含推理）")
    ap.add_argument("--image-detail", default="high", choices=["low", "high", "auto", "original"],
                    help="仅 GPT：图片清晰度（默认 high）")
    ap.add_argument("--data-dir", default=".", help="test.jsonl 和 images/ 所在的文件夹（默认当前目录）")
    ap.add_argument("--out", help="输出文件夹（默认 <data-dir>/api_results）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, help="只跑前 N 题")
    ap.add_argument("--per-task", type=int, help="每个任务只跑前 K 题（试跑用）")
    ap.add_argument("--ids", nargs="*", help="只跑这些编号")
    ap.add_argument("--dry-run", action="store_true", help="只打印第一题的请求，不调用 API")
    args = ap.parse_args(argv)
    args.model = args.model or DEFAULT_MODELS[args.backend]
    args.out = args.out or str(Path(args.data_dir) / "api_results")
    return args


def main(argv=None):
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    rows = [json.loads(line) for line in (data_dir / "test.jsonl").read_text().splitlines() if line.strip()]
    rows = select_rows(rows, args)
    if not rows:
        sys.exit("没有选中任何题目。")

    if args.dry_run:
        _, make_request, _ = BACKENDS[args.backend]
        request = make_request(args, build_prompt(rows[0]), "<base64 PNG>")
        print(json.dumps(request, ensure_ascii=False, indent=2))
        return 0

    out = Path(args.out)
    for sub in ("predictions", "raw"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    raw_path = out / "raw" / f"{args.backend}.jsonl"
    pred_path = out / "predictions" / f"{args.backend}.jsonl"

    done = load_done(raw_path)
    todo = [r for r in rows if r["id"] not in done]
    print(f"[{args.backend}] 模型 {args.model}，推理强度 {args.effort}；共 {len(rows)} 题，"
          f"已完成 {len(rows) - len(todo)}，待跑 {len(todo)}", flush=True)

    client = BACKENDS[args.backend][0]()
    stop = threading.Event()
    counter = {"ok": 0, "failed": 0}

    def task(row):
        if stop.is_set():
            return None
        return solve(row, args, client, data_dir)

    with ThreadPoolExecutor(max_workers=args.workers) as pool, raw_path.open("a") as raw:
        futures = {pool.submit(task, r): r for r in todo}
        for fut in as_completed(futures):
            row = futures[fut]
            try:
                rec = fut.result()
            except StopRun as e:
                if not stop.is_set():
                    stop.set()
                    print(f"\n[{args.backend}] 已停止：{e}\n  解决后重新运行同一条命令即可，已完成的题目不会重跑。\n", flush=True)
                continue
            if rec is None:
                continue
            raw.write(json.dumps(rec, ensure_ascii=False) + "\n")
            raw.flush()
            counter[rec["status"]] += 1
            n = counter["ok"] + counter["failed"]
            if rec["status"] == "ok":
                extra = f"答 {rec['answer'] or '∅'}（{rec['parse']}，{rec['stop_reason']}），{rec['seconds']} 秒"
            else:
                extra = f"失败：{rec['error'][:120]}"
            print(f"[{args.backend}] {n}/{len(todo)} {row['id']} {row['task']}: {extra}", flush=True)

    done = write_predictions(raw_path, pred_path, [r["id"] for r in rows])
    finished = sum(1 for r in rows if r["id"] in done)
    print(f"[{args.backend}] 本次成功 {counter['ok']}，失败 {counter['failed']}；"
          f"所选题目已完成 {finished}/{len(rows)}。预测文件：{pred_path}", flush=True)
    return 0 if finished == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
