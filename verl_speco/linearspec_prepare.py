# SPDX-License-Identifier: Apache-2.0
"""Prepare unpadded text documents from JSONL before allocating GPUs."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def render(row, tokenizer):
    if not isinstance(row, dict):
        raise ValueError("Each JSONL row must be an object")
    if isinstance(row.get("text"), str):
        return row["text"]
    messages = None
    for key in ("messages", "conversation", "conversations"):
        if key in row:
            messages = row[key]
            break
    if messages is None:
        prompt = row.get("prompt")
        if isinstance(prompt, str):
            messages = [dict(role="user", content=prompt)]
        elif isinstance(prompt, list):
            messages = list(prompt)
        else:
            raise ValueError("Expected text, messages, conversation(s), or prompt")
        response = row.get("response")
        if response is not None:
            if not isinstance(response, str):
                raise ValueError("response must be a string")
            messages.append(dict(role="assistant", content=response))
    if not isinstance(messages, list) or not messages:
        raise ValueError("Chat messages must be a nonempty list")
    normalized = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Chat message must be an object")
        role = message.get("role", message.get("from"))
        role = {"human": "user", "gpt": "assistant"}.get(role, role)
        content = message.get("content", message.get("value"))
        if role not in ("system", "user", "assistant", "tool") or not isinstance(
            content, str
        ):
            raise ValueError(
                "Expected text-only chat messages with role/content or from/value"
            )
        normalized.append(dict(message, role=role, content=content))
    return tokenizer.apply_chat_template(
        normalized, tokenize=False, add_generation_prompt=False
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--jsonl", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--block-size", type=int, default=4)
    p.add_argument("--target-id", default="")
    a = p.parse_args()
    if a.block_size < 2 or a.max_length <= a.block_size:
        p.error("Use max-length > block-size >= 2")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    docs, skipped = [], 0
    with Path(a.jsonl).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                text = render(json.loads(line), tokenizer)
                tokens = tokenizer(
                    text,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=a.max_length,
                )["input_ids"]
                if len(tokens) <= a.block_size:
                    skipped += 1
                    continue
                docs.append(torch.tensor(tokens, dtype=torch.long))
            except Exception as exc:
                raise ValueError(f"Invalid JSONL row {line_no}: {exc}") from exc
    if not docs:
        raise ValueError("No documents longer than block-size")
    target_id = a.target_id
    if not target_id:
        weights = sorted(Path(a.model).glob("*.safetensors"))
        if not weights:
            raise ValueError("Provide --target-id or a local safetensors checkpoint")
        digest = hashlib.sha256()
        for path in [Path(a.model) / "config.json", *weights]:
            digest.update(path.name.encode())
            with path.open("rb") as stream:
                while chunk := stream.read(16 * 1024**2):
                    digest.update(chunk)
        target_id = Path(a.model).name + ":sha256-" + digest.hexdigest()
    directory = Path(a.output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(docs, directory / "documents.pt")
    manifest = dict(
        target_id=target_id,
        documents_pt=str(directory / "documents.pt"),
        source=str(Path(a.jsonl).resolve()),
        documents=len(docs),
        skipped_short=skipped,
        max_length=a.max_length,
        block_size=a.block_size,
    )
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
