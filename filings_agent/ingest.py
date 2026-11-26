"""Ingestion: parse filing excerpts -> chunk with metadata -> build and persist the index.

Run with `python -m filings_agent.ingest`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .config import Settings
from .embeddings import make_embedder
from .models import Chunk
from .text import sentences

SECTION_CODES = {"risk factors": "RF", "management's discussion and analysis": "MDA"}
_FRONT = re.compile(r"\A---\n(.*?)\n---\n", re.S)


def parse_filing(raw: str) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Split a markdown filing into (front-matter metadata, [(section title, body)])."""
    meta: dict[str, str] = {}
    m = _FRONT.match(raw)
    if m:
        for line in m.group(1).splitlines():
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip()
        raw = raw[m.end() :]
    parts = re.split(r"^## +(.+)$", raw, flags=re.M)
    return meta, [(parts[i].strip(), parts[i + 1].strip()) for i in range(1, len(parts) - 1, 2)]


def split_text(body: str, max_chars: int = 520) -> list[str]:
    """Pack whole paragraphs into chunks of at most `max_chars`; split oversize ones by sentence."""
    units: list[str] = []
    for para in (p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()):
        if len(para) <= max_chars:
            units.append(para)
            continue
        cur = ""
        for sent in sentences(para):
            if cur and len(cur) + len(sent) + 1 > max_chars:
                units.append(cur)
                cur = sent
            else:
                cur = f"{cur} {sent}".strip()
        if cur:
            units.append(cur)
    chunks: list[str] = []
    for unit in units:
        if chunks and len(chunks[-1]) + len(unit) + 2 <= max_chars:
            chunks[-1] += "\n\n" + unit
        else:
            chunks.append(unit)
    return chunks


def chunk_filing(raw: str, max_chars: int = 520) -> list[Chunk]:
    meta, sections = parse_filing(raw)
    ticker = meta["ticker"]
    out: list[Chunk] = []
    for title, body in sections:
        code = SECTION_CODES.get(title.lower(), re.sub(r"\W+", "", title)[:4].upper())
        for n, text in enumerate(split_text(body, max_chars), start=1):
            out.append(
                Chunk(
                    id=f"{ticker}-{code}-{n:02d}",
                    company=meta["company"],
                    ticker=ticker,
                    filing=meta["filing"],
                    section=title,
                    text=text,
                )
            )
    return out


def load_corpus(data_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(data_dir.glob("*.md")):
        chunks.extend(chunk_filing(path.read_text(encoding="utf-8")))
    if not chunks:
        raise FileNotFoundError(f"no .md filings found in {data_dir}")
    return chunks


def build_index(settings: Settings) -> int:
    chunks = load_corpus(settings.data_dir)
    embedder = make_embedder(settings.embeddings)
    vectors = embedder.embed([c.text for c in chunks])
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    np.save(settings.index_dir / "vectors.npy", vectors)
    (settings.index_dir / "chunks.jsonl").write_text(
        "\n".join(c.model_dump_json() for c in chunks) + "\n", encoding="utf-8"
    )
    (settings.index_dir / "meta.json").write_text(json.dumps({"embedder": embedder.name}))
    return len(chunks)


def main() -> None:
    settings = Settings.from_env()
    n = build_index(settings)
    print(f"indexed {n} chunks from {settings.data_dir} -> {settings.index_dir} ({settings.embeddings})")


if __name__ == "__main__":
    main()
