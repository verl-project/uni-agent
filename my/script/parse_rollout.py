#!/usr/bin/env python3
"""Export each verl rollout JSONL record as a readable Markdown file."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path


EVENT = re.compile(
    r"^(?P<role>system|developer|user|assistant|tool)[ \t]*\r?$"
    r"|^<(?P<tag>think|tool_call|tool_response|system-reminder|tools)>"
    r"(?P<body>.*?)</(?P=tag)>",
    re.MULTILINE | re.DOTALL,
)
LABEL = {
    "think": "Reasoning",
    "tool_call": "Tool call",
    "tool_response": "Tool response",
    "system-reminder": "System reminder",
    "tools": "Tool definitions",
}


def pretty(value):
    return json.dumps(value, ensure_ascii=False, indent=2)


def fenced(text):
    fence = chr(96) * (1 + max(2, max((len(m[0]) for m in re.finditer(r"`+", text)), default=0)))
    return f"{fence}text\n{text}\n{fence}"


def render_text(text):
    prefix, sep, payload = text.partition("\n")
    if sep and prefix == "你收到一条消息：":
        try:
            message = json.loads(payload)
        except json.JSONDecodeError:
            return fenced(text)
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            content = message.pop("content")
            return f"{fenced(content)}\n\nMessage metadata\n\n{fenced(pretty(message))}"
    return fenced(text)


def render_record(record, source, line_number):
    metadata = {k: v for k, v in record.items() if k not in {"input", "output"}}
    metadata.update(source=str(source), source_line=line_number)
    prompt = record.get("input", "")
    completion = record.get("output", "")
    if not isinstance(prompt, str) or not isinstance(completion, str):
        return f"# Trajectory {line_number}\n\n{fenced(pretty(record))}\n", Counter(), "Raw record"

    # The prompt may end with an open <think> and the completion finishes it.
    transcript = prompt + completion
    sections = []
    counts = Counter()
    position = turn = 0
    end_kind = "Text"
    current_role = None
    for event in EVENT.finditer(transcript):
        # The system prompt can contain an example tool call.
        if event.group("tag") == "tool_call" and current_role != "assistant":
            continue
        text = transcript[position:event.start()].strip()
        if text:
            sections.append(render_text(text))
            end_kind = "Text"
        position = event.end()
        role = event.group("role")
        if role:
            current_role = role
            turn += 1
            sections.append(f"## {turn:02d} · {role.title()}")
            end_kind = role.title()
            continue

        tag = event.group("tag")
        body = event.group("body").strip()
        counts[tag] += 1
        label = LABEL[tag]
        if tag == "tool_call":
            tool = re.match(r"<function=([\w.-]+)>", body)
            if tool:
                label += f" · {tool[1]}"
        end_kind = LABEL[tag]
        if tag == "tools":
            sections.append(f"<details>\n<summary>{label}</summary>\n\n{fenced(body)}\n\n</details>")
        else:
            sections.append(f"### {label}\n\n{fenced(body)}")

    tail = transcript[position:].strip()
    if tail:
        sections.append(render_text(tail))
        end_kind = "Text"

    summary = [
        f"# Trajectory {line_number}",
        f"Score: **{record.get('score', 'n/a')}** · Tool calls: **{counts['tool_call']}**"
        f" · Tool responses: **{counts['tool_response']}** · Last recorded section: **{end_kind}**",
        fenced(pretty(metadata)),
    ]
    return "\n\n".join(summary + sections) + "\n", counts, end_kind


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Rollout JSONL file")
    parser.add_argument("output_dir", type=Path, help="Directory for Markdown trajectories")
    args = parser.parse_args()
    source = args.input.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    index = ["# Rollout trajectories", "", "| Source line | Trajectory | Score | Calls | Responses | Last section |",
             "| ---: | --- | ---: | ---: | ---: | --- |"]
    count = 0
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as exc:
                parser.exit(1, f"{source}:{line_number}: {exc}\n")

            uid = re.sub(r"[^a-zA-Z0-9_.-]", "_", str(record.get("uid") or "rollout"))[:96]
            name = f"trajectory-{line_number:04d}-{uid}.md"
            document, counts, end_kind = render_record(record, source, line_number)
            (args.output_dir / name).write_text(document, encoding="utf-8")
            score = str(record.get("score", "n/a")).replace("|", r"\|").replace("\n", " ")
            index.append(f"| {line_number} | [{uid}]({name}) | {score} | {counts['tool_call']}"
                         f" | {counts['tool_response']} | {end_kind} |")
            count += 1

    (args.output_dir / "index.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    print(f"Exported {count} trajectories to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
