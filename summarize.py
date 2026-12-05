#!/usr/bin/env python3
"""Zusammenfassung langer Texte via Ollama mit Outline + Expansion.

Pipeline:
  1. Chunken des Eingabetexts (mit Überlappung)
  2. Map: detaillierte Teil-Zusammenfassung je Chunk (Ziel wird berücksichtigt)
  3. Reduce: hierarchische Verdichtung, bis alles ins Kontextfenster passt
  4. Outline: nummerierte Gliederung für die ausführliche Zusammenfassung
  5. Expansion: je Gliederungspunkt ein eigener Modellaufruf -> langer Endtext
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

try:
    from ollama import Client
except ImportError:
    sys.exit("Paket 'ollama' fehlt. Installation mit: uv sync")

THINK_RE = re.compile(r"<think[^>]*>.*?</think\s*>", re.DOTALL | re.IGNORECASE)
OUTLINE_LINE_RE = re.compile(r"^\s*(\d+)\s*[.)]\s*(.+?)\s*$", re.MULTILINE)

SYSTEM_PROMPT = (
    "Du bist ein präziser, faktentreuer Assistent für die Verarbeitung langer "
    "Dokumente. Halte dich exakt an die Aufgabe, erfinde nichts und füge keine "
    "Informationen hinzu, die nicht in den Quellen stehen. Antworte ohne "
    "Meta-Kommentare, nur mit dem verlangten Ergebnis."
)

MAP_PROMPT = """Fasse den folgenden Abschnitt eines längeren Dokuments so detailliert wie möglich zusammen.
Behalte alle wichtigen Fakten, Zahlen, Namen, Datumsangaben, Argumente und Schlussfolgerungen.
Schreibe in {language}, etwa 200 bis 500 Wörter.
{goal_block}
--- ABSCHNITT ---
{chunk}
"""

REDUCE_PROMPT = """Die folgenden Teil-Zusammenfassungen stammen aus einem längeren Dokument.
Kombiniere sie zu einer einzigen zusammenhängenden Zusammenfassung, die alle Fakten erhält.
Entferne ausschließlich Wiederholungen, kürze keine Inhalte weg.
Schreibe in {language}.
{goal_block}
--- TEIL-ZUSAMMENFASSUNGEN ---
{summaries}
"""

OUTLINE_PROMPT = """Du erhältst zusammengefasste Inhalte eines langen Dokuments.
Erstelle eine nummerierte Gliederung für eine ausführliche Zusammenfassung mit 6 bis 12 Abschnitten.
Jede Zeile muss exakt diesem Format folgen:
N. Titel des Abschnitts — kurze Beschreibung des Abschnittsinhalts in einem Satz.
Die Gliederung muss sämtliche Inhalte vollständig abdecken, nichts weglassen.
Schreibe in {language}.
{goal_block}
--- INHALTE ---
{summaries}
"""

EXPAND_PROMPT = """Verfasse auf Grundlage der INHALTE den Abschnitt "{title}" einer ausführlichen Zusammenfassung eines Dokuments.
Beschreibung dieses Abschnitts: {description}
Gesamte Gliederung (nur zur Orientierung — schreibe ausschließlich den Abschnitt "{title}"):
{outline}
Schreibe in {language}, etwa {min_words} bis {max_words} Wörter, als fließender Markdown-Text.
Beginne mit der Überschrift "## {title}".
Nutze alle relevanten Fakten aus den INHALTEN, erfinde keine neuen. Keine Wiederholung der Gliederung selbst, kein Meta-Kommentar.
{goal_block}
--- INHALTE ---
{summaries}
"""


def estimate_tokens(text: str, chars_per_token: int) -> int:
    return max(1, len(text) // chars_per_token)


def strip_think(text: str) -> str:
    return THINK_RE.sub("", text).strip()


def goal_block(goal: str | None) -> str:
    if not goal:
        return ""
    return f"\nWICHTIG — Ziel des Nutzers, bei der Aufgabe berücksichtigen: {goal}\n"


@dataclass
class LLM:
    client: Client
    model: str
    num_ctx: int
    num_predict: int
    max_retries: int = 3

    def chat(self, prompt: str) -> str:
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.chat(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    options={"num_ctx": self.num_ctx, "num_predict": self.num_predict},
                )
                content = strip_think(response["message"]["content"] or "")
                if content:
                    return content
                last_error = RuntimeError("leere Antwort vom Modell")
            except Exception as exc:
                last_error = exc
            print(
                f"  Versuch {attempt}/{self.max_retries} fehlgeschlagen: {last_error}",
                file=sys.stderr,
            )
            if attempt < self.max_retries:
                time.sleep(2 * attempt)
        raise RuntimeError(f"Modellaufruf nach {self.max_retries} Versuchen fehlgeschlagen: {last_error}")


def chunk_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    overlap_chars = min(overlap_chars, max_chars // 4)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    pieces: list[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            pieces.append(para)
        else:
            pieces.extend(para[i : i + max_chars] for i in range(0, len(para), max_chars))

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n\n{piece}" if current else piece
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
            tail = current[-overlap_chars:] if overlap_chars else ""
            current = f"{tail}\n\n{piece}" if tail else piece
        else:
            current = piece
        while len(current) > max_chars:
            chunks.append(current[:max_chars])
            remainder = current[max_chars:]
            tail = current[max_chars - overlap_chars : max_chars] if overlap_chars else ""
            current = f"{tail}{remainder}" if tail else remainder
    if current:
        chunks.append(current)
    return chunks


def parse_outline(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    for number, line in OUTLINE_LINE_RE.findall(text):
        if len(sections) + 1 != int(number):
            continue
        parts = re.split(r"\s+[—–-]\s+", line, maxsplit=1)
        title = parts[0].strip().strip('"')
        description = parts[1].strip() if len(parts) > 1 else title
        sections.append((title, description))
    return sections


def summarize_chunks(llm: LLM, chunks: list[str], goal: str, language: str, chars_per_token: int) -> list[str]:
    summaries: list[str] = []
    total = len(chunks)
    for index, chunk in enumerate(chunks, 1):
        print(
            f"  Chunk {index}/{total} ({estimate_tokens(chunk, chars_per_token)} Tokens geschätzt) ...",
            file=sys.stderr,
        )
        prompt = MAP_PROMPT.format(
            language=language,
            goal_block=goal_block(goal),
            chunk=chunk,
        )
        summaries.append(llm.chat(prompt))
    return summaries


def fit_summaries(
    llm: LLM,
    summaries: list[str],
    goal: str,
    language: str,
    budget_tokens: int,
    chars_per_token: int,
) -> list[str]:
    texts = list(summaries)
    round_number = 1
    while estimate_tokens("\n\n".join(texts), chars_per_token) > budget_tokens and len(texts) > 1:
        batches: list[list[str]] = []
        batch: list[str] = []
        batch_tokens = 0
        half_budget = max(1, budget_tokens // 2)
        for text in texts:
            tokens = estimate_tokens(text, chars_per_token) + 50
            if batch and batch_tokens + tokens > half_budget:
                batches.append(batch)
                batch, batch_tokens = [], 0
            batch.append(text)
            batch_tokens += tokens
        if batch:
            batches.append(batch)

        print(
            f"  Reduce-Stufe {round_number}: {len(texts)} -> {len(batches)} Einheiten ...",
            file=sys.stderr,
        )
        merged: list[str] = []
        for index, group in enumerate(batches, 1):
            prompt = REDUCE_PROMPT.format(
                language=language,
                goal_block=goal_block(goal),
                summaries="\n\n".join(f"[{i}] {t}" for i, t in enumerate(group, 1)),
            )
            merged.append(llm.chat(prompt))
        if len(merged) >= len(texts):
            break
        texts = merged
        round_number += 1
    return texts


def build_outline(llm: LLM, summaries: list[str], goal: str, language: str) -> list[tuple[str, str]]:
    prompt = OUTLINE_PROMPT.format(
        language=language,
        goal_block=goal_block(goal),
        summaries="\n\n".join(summaries),
    )
    outline_text = llm.chat(prompt)
    sections = parse_outline(outline_text)
    if len(sections) < 2:
        raise RuntimeError(
            "Gliederung konnte nicht geparst werden. Rohe Modellantwort:\n" + outline_text
        )
    return sections


def expand_sections(
    llm: LLM,
    sections: list[tuple[str, str]],
    summaries: list[str],
    outline_lines: str,
    goal: str,
    language: str,
    target_words: int,
) -> list[str]:
    joined = "\n\n".join(summaries)
    words_per_section = max(300, min(1200, target_words // len(sections)))
    parts: list[str] = []
    total = len(sections)
    for index, (title, description) in enumerate(sections, 1):
        print(f"  Abschnitt {index}/{total}: {title} ...", file=sys.stderr)
        prompt = EXPAND_PROMPT.format(
            title=title,
            description=description,
            outline=outline_lines,
            summaries=joined,
            language=language,
            min_words=words_per_section - 100,
            max_words=words_per_section + 200,
            goal_block=goal_block(goal),
        )
        parts.append(llm.chat(prompt))
    return parts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lange Zusammenfassungen via Ollama (Outline + Expansion).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", type=Path, help="Eingabedatei mit dem Langtext (txt/md)")
    parser.add_argument("-o", "--output", type=Path, help="Ausgabedatei (Markdown), Standard: <input>_zusammenfassung.md")
    parser.add_argument("--host", default="http://localhost:11434", help="Ollama-Server des entfernten Hosts")
    parser.add_argument("--model", default="qwen3:4b", help="Modellname auf dem Ollama-Server")
    parser.add_argument("--goal", default=None, help="Ziel/Fokus der Zusammenfassung, z. B. 'Fokus auf Risiken legen'")
    parser.add_argument("--language", default="Deutsch", help="Ausgabesprache")
    parser.add_argument("--num-ctx", type=int, default=8192, help="Kontextfenster je Aufruf")
    parser.add_argument("--num-predict", type=int, default=2048, help="Max. Ausgabe-Tokens je Aufruf")
    parser.add_argument("--chunk-tokens", type=int, default=3000, help="Zielgröße eines Chunks in Tokens")
    parser.add_argument("--overlap-tokens", type=int, default=200, help="Überlappung zwischen Chunks in Tokens")
    parser.add_argument("--target-words", type=int, default=3000, help="Grobe Ziellänge der Endzusammenfassung in Wörtern")
    parser.add_argument("--chars-per-token", type=int, default=4, help="Grobe Umrechnung Zeichen pro Token")
    parser.add_argument("--timeout", type=int, default=600, help="Timeout je Modellaufruf in Sekunden")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    text = args.input.read_text(encoding="utf-8")
    input_tokens = estimate_tokens(text, args.chars_per_token)
    print(f"Eingabe: {args.input} ({len(text)} Zeichen, ~{input_tokens} Tokens)", file=sys.stderr)

    output = args.output or args.input.with_name(f"{args.input.stem}_zusammenfassung.md")

    llm = LLM(
        client=Client(host=args.host, timeout=args.timeout),
        model=args.model,
        num_ctx=args.num_ctx,
        num_predict=args.num_predict,
    )

    print("Schritt 1/4: Chunks zusammenfassen (Map) ...", file=sys.stderr)
    max_chunk_chars = args.chunk_tokens * args.chars_per_token
    chunks = chunk_text(text, max_chunk_chars, args.overlap_tokens * args.chars_per_token)
    summaries = summarize_chunks(llm, chunks, args.goal, args.language, args.chars_per_token)

    summary_budget = int(args.num_ctx * 0.3)
    summaries = fit_summaries(llm, summaries, args.goal, args.language, summary_budget, args.chars_per_token)
    print(
        f"  {len(summaries)} verdichtete Zusammenfassungen, ~{estimate_tokens(chr(10).join(summaries), args.chars_per_token)} Tokens",
        file=sys.stderr,
    )

    print("Schritt 2/4: Gliederung erstellen (Outline) ...", file=sys.stderr)
    sections = build_outline(llm, summaries, args.goal, args.language)
    outline_lines = "\n".join(f"{i}. {title} — {description}" for i, (title, description) in enumerate(sections, 1))

    print("Schritt 3/4: Abschnitte ausformulieren (Expansion) ...", file=sys.stderr)
    parts = expand_sections(
        llm, sections, summaries, outline_lines, args.goal, args.language, args.target_words
    )

    print("Schritt 4/4: Ergebnis schreiben ...", file=sys.stderr)
    document = f"# Zusammenfassung: {args.input.stem}\n\n" + "\n\n".join(parts) + "\n"
    output.write_text(document, encoding="utf-8")
    print(f"Fertig: {output} ({len(document.split())} Wörter)", file=sys.stderr)


if __name__ == "__main__":
    main()
