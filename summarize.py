#!/usr/bin/env python3
"""Langtext-Zusammenfassung via Ollama mit Outline + Expansion.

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
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from rich.markup import escape

try:
    from ollama import Client
except ImportError:
    sys.exit("Paket 'ollama' fehlt. Installation mit: uv sync")

EM = chr(0x2014)

THINK_RE = re.compile(r"<think[^>]*>.*?</think\s*>", re.DOTALL | re.IGNORECASE)
OUTLINE_LINE_RE = re.compile(r"^\s*(\d+)\s*[.)]\s*(.+?)\s*$", re.MULTILINE)
USAGE_KEYS = (
    "prompt_eval_count",
    "prompt_eval_duration",
    "eval_count",
    "eval_duration",
    "load_duration",
)

SYSTEM_PROMPT = (
    "You are a precise, fact-faithful assistant for processing long documents. "
    "Follow the task exactly, invent nothing, and do not add information that "
    "is not present in the sources. Respond without meta-commentary, only with "
    "the requested result."
)

MAP_PROMPT = """Summarize the following section of a longer document in as much detail as possible.
Keep all important facts, numbers, names, dates, arguments, and conclusions.
Write in {language}, roughly 200 to 500 words.
{goal_block}
--- SECTION ---
{chunk}
"""

REDUCE_PROMPT = """The following partial summaries come from a longer document.
Combine them into one single coherent summary that preserves all facts.
Remove only repetitions, do not cut away any content.
Write in {language}.
{goal_block}
--- PARTIAL SUMMARIES ---
{summaries}
"""

OUTLINE_PROMPT = """You receive summarized content of a long document.
Create a numbered outline for a detailed summary with 6 to 12 sections.
Every line must follow exactly this format:
N. Section title — short description of the section content in one sentence.
The outline must cover all content completely, omit nothing.
Write in {language}.
{goal_block}
--- CONTENT ---
{summaries}
"""

THINK_HINT = (
    " Think briefly - at most a few sentences - before answering."
)

EXPAND_PROMPT = """You write one section of a detailed summary of a document.
Complete outline (for orientation only — write ONLY the requested section):
{outline}
Write in {language}, roughly {min_words} to {max_words} words, as flowing Markdown text.
Start with the heading "## " followed by the exact section title.
Use all relevant facts from the CONTENT, invent nothing new. Do not repeat the outline itself, no meta-commentary.
{goal_block}
--- CONTENT ---
{summaries}
--- REQUESTED SECTION ---
Title: {title}
Description: {description}
"""


def estimate_tokens(text: str, chars_per_token: int) -> int:
    return max(1, len(text) // chars_per_token)


def strip_think(text: str) -> str:
    return THINK_RE.sub("", text).strip()


def goal_block(goal: str | None) -> str:
    if not goal:
        return ""
    return f"\nIMPORTANT — goal of the user, take into account for this task: {goal}\n"


def _get(obj, key, default=None):
    try:
        value = obj[key]
        return default if value is None else value
    except Exception:
        return getattr(obj, key, default)


@dataclass
class Harness:
    """Live-CLI mit Fortschrittsbalken und Modellstatistiken (TTFT, tok/s)."""

    console: Console = field(default_factory=lambda: Console(stderr=True))
    started: float = field(default_factory=time.monotonic)
    calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    prompt_seconds: float = 0.0
    output_seconds: float = 0.0
    ttft_sum: float = 0.0
    ttft_count: int = 0
    last_label: str = "-"
    last_prompt_tokens: int = 0
    last_output_tokens: int = 0
    last_prompt_tps: float = 0.0
    last_output_tps: float = 0.0
    last_ttft: float = 0.0
    current_label: str = "-"
    current_tokens: int = 0
    current_think_tokens: int = 0
    preview_content: str = ""
    preview_thinking: str = ""
    thinking_now: bool = False
    auto_boosts: int = 0
    auto_think_offs: int = 0
    salvage_calls: int = 0
    salvage_answer_tokens: int = 0
    salvage_seconds: float = 0.0
    continues: int = 0
    continue_tokens: int = 0
    continue_seconds: float = 0.0
    call_active: bool = False
    last_activity: float = 0.0

    def __post_init__(self) -> None:
        self.progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold]{task.description}"),
            BarColumn(bar_width=None),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=self.console,
        )
        self.task_id = self.progress.add_task("Vorbereitung", total=0)
        self.live: Live | None = None

    def __enter__(self) -> "Harness":
        self.live = Live(
            _DynamicRender(self),
            console=self.console,
            refresh_per_second=4,
        )
        self.live.start()
        return self

    def __exit__(self, *exc_info) -> None:
        if self.live is not None:
            self.live.stop()
            self.live = None

    def add_steps(self, count: int, description: str | None = None) -> None:
        task = self.progress.tasks[self.task_id]
        self.progress.update(
            self.task_id,
            total=task.total + count,
            description=description or task.description,
        )

    def finish_step(self, description: str | None = None) -> None:
        kwargs: dict = {"advance": 1}
        if description:
            kwargs["description"] = description
        self.progress.update(self.task_id, **kwargs)

    def begin_call(self, label: str) -> None:
        self.current_label = label
        self.current_tokens = 0
        self.current_think_tokens = 0
        self.preview_content = ""
        self.preview_thinking = ""
        self.thinking_now = False
        self.call_active = True
        self.last_activity = time.monotonic()
        self._refresh()

    def token(self, piece: str = "") -> None:
        self.current_tokens += 1
        self.last_activity = time.monotonic()
        self.thinking_now = False
        if piece:
            self.preview_content += piece
            if len(self.preview_content) > 4000:
                self.preview_content = self.preview_content[-2000:]
            self._refresh()
        elif self.current_tokens % 25 == 0:
            self._refresh()

    def think_token(self, piece: str = "") -> None:
        self.current_think_tokens += 1
        self.last_activity = time.monotonic()
        self.thinking_now = True
        if piece:
            self.preview_thinking += piece
            if len(self.preview_thinking) > 2000:
                self.preview_thinking = self.preview_thinking[-1000:]
            if self.current_think_tokens % 10 == 0:
                self._refresh()

    def end_call(
        self,
        usage: dict,
        elapsed_s: float,
        ttft_s: float | None,
        prompt_hint: int,
        label: str,
    ) -> None:
        self.calls += 1
        self.call_active = False
        self.last_label = label
        self.last_output_tokens = int(usage.get("eval_count") or self.current_tokens)
        eval_s = (usage.get("eval_duration") or 0) / 1e9
        output_s = eval_s if eval_s > 0 else max(elapsed_s - (ttft_s or 0.0), 1e-9)
        self.last_output_tps = self.last_output_tokens / max(output_s, 1e-9)
        self.last_prompt_tokens = int(usage.get("prompt_eval_count") or prompt_hint)
        prompt_s = (usage.get("prompt_eval_duration") or 0) / 1e9
        self.last_prompt_tps = (
            self.last_prompt_tokens / prompt_s if prompt_s > 0 else 0.0
        )
        if ttft_s is not None:
            self.last_ttft = ttft_s
            self.ttft_sum += ttft_s
            self.ttft_count += 1
        self.prompt_tokens += self.last_prompt_tokens
        self.output_tokens += self.last_output_tokens
        self.prompt_seconds += prompt_s if prompt_s > 0 else 0.0
        self.output_seconds += output_s
        self.finish_step()
        self._refresh()

    def summary_line(self) -> str:
        elapsed = time.monotonic() - self.started
        avg_prompt_tps = (
            self.prompt_tokens / self.prompt_seconds if self.prompt_seconds > 0 else 0.0
        )
        avg_output_tps = (
            self.output_tokens / self.output_seconds if self.output_seconds > 0 else 0.0
        )
        avg_ttft = self.ttft_sum / self.ttft_count if self.ttft_count else 0.0
        automation = ""
        if self.auto_boosts or self.auto_think_offs:
            automation = (
                f" · Automatik: {self.auto_boosts}x num_predict erhoeht, "
                f"{self.auto_think_offs}x Thinking aus"
            )
        salvage = ""
        if self.salvage_calls:
            salvage = (
                f" · Salvage: {self.salvage_calls}x "
                f"(Antwort-Call: {self.salvage_answer_tokens:,} tok, "
                f"{self.salvage_seconds:.1f}s)"
            )
        continued = ""
        if self.continues:
            continued = (
                f" · Fortsetzung: {self.continues}x "
                f"(Call 2: {self.continue_tokens:,} tok, "
                f"{self.continue_seconds:.1f}s)"
            )
        return (
            f"Aufrufe: {self.calls} · Prefill {self.prompt_tokens:,} tok @ "
            f"{avg_prompt_tps:.1f} tok/s · Output {self.output_tokens:,} tok @ "
            f"{avg_output_tps:.1f} tok/s · Ø TTFT {avg_ttft:.2f}s · "
            f"Gesamtzeit {elapsed:.0f}s" + automation + salvage + continued
        )

    def _build_render(self):
        return Group(self.progress, self._preview_panel(), self._stats_panel())

    def _refresh(self) -> None:
        if self.live is not None:
            self.live.update(self._build_render())

    def _display_text(self) -> str:
        text = THINK_RE.sub("", self.preview_content)
        idx = text.lower().find("<think")
        if idx != -1:
            text = text[:idx] + "… [denkt] …"
        return text

    def _preview_panel(self) -> Panel:
        width = max(20, self.console.width - 8)
        thinking_view = self.thinking_now and not self._display_text().strip()
        if thinking_view:
            source = self.preview_thinking
        else:
            source = self._display_text()
        wrapped: list[str] = []
        for line in source.splitlines():
            wrapped.extend(
                textwrap.wrap(line, width=width, break_long_words=True) or [""]
            )
        visible = wrapped[-3:] or ["…"]
        rows: list[str] = []
        title_suffix = ""
        if thinking_view:
            for line in visible[:-1]:
                rows.append(f"[dim italic]{escape(line)}[/dim italic]")
            rows.append(
                f"[dim italic]{escape(visible[-1])}[/dim italic][bold cyan]…[/bold cyan]"
            )
            title_suffix = " · denkt"
        else:
            older = visible[:-1]
            older_styles = ["dim", "color(244)"]
            for index, line in enumerate(older):
                style = older_styles[index - len(older)] if len(older) <= 2 else "dim"
                rows.append(f"[{style}]{escape(line)}[/]")
            rows.append(f"{escape(visible[-1])}[bold cyan]▌[/bold cyan]")
        body = "\n".join(rows)
        return Panel(
            body,
            title=f"[bold cyan]Live[/bold cyan] {self.current_label}{title_suffix}",
            border_style="cyan",
            box=box.ROUNDED,
        )

    def _stats_panel(self) -> Panel:
        elapsed = time.monotonic() - self.started
        avg_prompt_tps = (
            self.prompt_tokens / self.prompt_seconds if self.prompt_seconds > 0 else 0.0
        )
        avg_output_tps = (
            self.output_tokens / self.output_seconds if self.output_seconds > 0 else 0.0
        )
        grid = Table.grid(padding=(0, 2))
        grid.add_column(justify="right", style="bold cyan")
        grid.add_column()
        grid.add_row("Aufrufe", f"{self.calls}")
        grid.add_row("Gesamtzeit", f"{elapsed:.0f}s")
        grid.add_row(
            "TTFT (letzter)",
            f"[yellow]{self.last_ttft:.2f}s[/yellow]",
        )
        grid.add_row(
            "Prefill gesamt",
            f"[cyan]{self.prompt_tokens:,} tok[/cyan] @ [cyan]{avg_prompt_tps:.1f} tok/s[/cyan]",
        )
        grid.add_row(
            "Output gesamt",
            f"[green]{self.output_tokens:,} tok[/green] @ [green]{avg_output_tps:.1f} tok/s[/green]",
        )
        if self.salvage_calls:
            grid.add_row(
                "Salvage",
                f"[yellow]{self.salvage_calls}x[/yellow] · Antwort-Call "
                f"{self.salvage_answer_tokens:,} tok · {self.salvage_seconds:.1f}s",
            )
        if self.continues:
            grid.add_row(
                "Fortsetzung",
                f"[yellow]{self.continues}x[/yellow] · Call 2 "
                f"{self.continue_tokens:,} tok · {self.continue_seconds:.1f}s",
            )
        grid.add_row(
            "Letzter Aufruf",
            f"{self.last_label} — in {self.last_prompt_tokens:,} tok @ "
            f"{self.last_prompt_tps:.1f} tok/s, out {self.last_output_tokens:,} tok @ "
            f"{self.last_output_tps:.1f} tok/s, TTFT {self.last_ttft:.2f}s",
        )
        if self.call_active:
            gap = time.monotonic() - self.last_activity
            gap_label = (
                f"{gap:.0f}s keine Tokens (Prefill/Modell-Reload?)"
                if gap > 15
                else f"{gap:.0f}s"
            )
            grid.add_row(
                "Stillstand",
                f"[yellow]{gap_label}[/yellow]" if gap > 15 else gap_label,
            )
        current_total = self.current_tokens + self.current_think_tokens
        current_state = " (denkt)" if self.thinking_now else ""
        grid.add_row(
            "Aktuell",
            f"{self.current_label} — {current_total} tok "
            f"({self.current_think_tokens} Denken / {self.current_tokens} Text)"
            f"{current_state}",
        )
        return Panel(
            grid,
            title="[bold]SLM Summarizer[/bold]",
            border_style="blue",
            box=box.ROUNDED,
        )


class BudgetCutOff(RuntimeError):
    """done_reason=length: die Generierung wurde am Output-Limit abgeschnitten."""

    def __init__(
        self,
        saw_thinking: bool,
        thinking_text: str = "",
        think_tokens: int = 0,
        partial_text: str = "",
        partial_tokens: int = 0,
    ):
        super().__init__("Antwort bei num_predict abgeschnitten (done_reason=length)")
        self.saw_thinking = saw_thinking
        self.thinking_text = thinking_text
        self.think_tokens = think_tokens
        self.partial_text = partial_text
        self.partial_tokens = partial_tokens


class _DynamicRender:
    """Wird bei jedem Live-Refresh neu gerendert, damit Zeitwerte ticken."""

    def __init__(self, harness: "Harness"):
        self.harness = harness

    def __rich_console__(self, console, options):
        yield self.harness._build_render()


@dataclass
class LLM:
    client: Client
    model: str
    num_ctx: int
    num_predict: int
    ui: Harness
    chars_per_token: int = 4
    max_retries: int = 3
    think: bool = False
    think_phases: frozenset[str] = frozenset({"outline", "expansion"})
    max_num_predict: int = 0
    cooldown_s: float = 1.0
    cooldown_calls: int = 10
    cooldown_long_s: float = 8.0

    def __post_init__(self) -> None:
        self._think_active: bool | None = self.think
        self._call_count: int = 0

    def chat(self, prompt: str, label: str = "Modellaufruf") -> str:
        last_error: Exception | None = None
        phase = self._phase_of(label)
        effective_predict = self.num_predict
        boost_tried = False
        think_off_tried = False
        salvage_tried = False
        continuation_tried = False
        for attempt in range(1, self.max_retries + 1):
            think_enabled = (
                bool(self._think_active)
                and phase in self.think_phases
                and not think_off_tried
            )
            try:
                result = self._stream_once(prompt, label, effective_predict, think_enabled)
                self._apply_cooldown()
                return result
            except BudgetCutOff as exc:
                last_error = exc
                if exc.partial_text and not continuation_tried:
                    continuation_tried = True
                    self.ui.console.print(
                        "[yellow]Automatik: Antwort bei num_predict abgeschnitten "
                        + EM
                        + f" Call 2 schreibt den Text fuer {label} weiter.[/yellow]"
                    )
                    start_continue = time.monotonic()
                    try:
                        continuation = self._continue_call(
                            prompt, label, exc, effective_predict
                        )
                        self._record_continue(
                            exc.partial_tokens, time.monotonic() - start_continue
                        )
                        self._apply_cooldown()
                        return self._join_continuation(exc.partial_text, continuation)
                    except BudgetCutOff as exc2:
                        joined = self._join_continuation(
                            exc.partial_text, exc2.partial_text or ""
                        )
                        self.ui.console.print(
                            "[yellow]Fortsetzung erneut abgeschnitten "
                            + EM
                            + " verwende den erweiterten Text (Ende kann fehlen).[/yellow]"
                        )
                        return joined
                    except Exception as exc2:
                        self.ui.console.print(
                            "[yellow]Fortsetzung fehlgeschlagen ("
                            + str(exc2)
                            + ") "
                            + EM
                            + " verwende den bis dahin erzeugten Text.[/yellow]"
                        )
                        return exc.partial_text
                if (
                    exc.saw_thinking
                    and exc.thinking_text
                    and not salvage_tried
                    and self._think_active is not None
                ):
                    salvage_tried = True
                    self.ui.console.print(
                        "[yellow]Automatik: Denkphase bei num_predict abgeschnitten "
                        + EM
                        + " Two-Step-Salvage fuer "
                        + label
                        + ": Call 2 haengt den Denktext als geschlossenen <think"
                        + ">-Block an und erzeugt die Antwort mit vollem "
                        "Output-Budget.[/yellow]"
                    )
                    try:
                        result, salvage_elapsed = self._salvage_call(
                            prompt, label, exc.thinking_text, effective_predict
                        )
                        self._record_salvage(exc.think_tokens, salvage_elapsed)
                        self._apply_cooldown()
                        return result
                    except BudgetCutOff as exc2:
                        last_error = exc2
                        headroom = (
                            self.num_ctx
                            - estimate_tokens(
                                prompt + exc.thinking_text, self.chars_per_token
                            )
                            - 512
                        )
                        target = min(self.num_predict * 2, headroom)
                        if self.max_num_predict > 0:
                            target = min(target, self.max_num_predict)
                        if target > effective_predict:
                            self.ui.console.print(
                                "[yellow]Automatik: Salvage-Antwort ebenfalls "
                                "abgeschnitten "
                                + EM
                                + " Retry mit num_predict "
                                + str(target)
                                + " (einmalig).[/yellow]"
                            )
                            try:
                                result, salvage_elapsed = self._salvage_call(
                                    prompt, label, exc.thinking_text, target
                                )
                                self._record_salvage(exc.think_tokens, salvage_elapsed)
                                self._apply_cooldown()
                                return result
                            except Exception as exc3:
                                last_error = exc3
                        raise RuntimeError(
                            "Two-Step-Salvage fehlgeschlagen: die Antwort wurde "
                            "weiterhin bei num_predict abgeschnitten ("
                            + str(last_error)
                            + "). Dauerhafte Abhilfe: --num-predict erhoehen oder "
                            "die Phase aus --think-phases nehmen."
                        ) from exc2
                    except Exception as exc2:
                        message = str(exc2).lower()
                        if self._think_active is not None and "think" in message:
                            self._think_active = None
                            self.ui.console.print(
                                "[yellow]Server akzeptiert die 'think'-Option nicht "
                                + EM
                                + " wiederhole ohne sie.[/yellow]"
                            )
                            continue
                        if not think_off_tried:
                            think_off_tried = True
                            self.ui.auto_think_offs += 1
                            self.ui.console.print(
                                "[yellow]Salvage-Call fehlgeschlagen ("
                                + str(exc2)
                                + ") "
                                + EM
                                + " wiederhole den Aufruf ohne Thinking (Phase: "
                                + phase
                                + ").[/yellow]"
                            )
                            continue
                        last_error = exc2
                        self.ui.console.print(
                            "[red]Versuch "
                            + str(attempt)
                            + "/"
                            + str(self.max_retries)
                            + " fehlgeschlagen: "
                            + str(last_error)
                            + "[/red]"
                        )
                elif not boost_tried:
                    boost_tried = True
                    headroom = (
                        self.num_ctx
                        - estimate_tokens(prompt, self.chars_per_token)
                        - 512
                    )
                    target = min(self.num_predict * 2, headroom)
                    if self.max_num_predict > 0:
                        target = min(target, self.max_num_predict)
                    if target > self.num_predict:
                        effective_predict = target
                        self.ui.auto_boosts += 1
                        self.ui.console.print(
                            "[yellow]Automatik: done_reason=length "
                            + EM
                            + " erhoehe num_predict "
                            + str(self.num_predict)
                            + " -> "
                            + str(target)
                            + " fuer diesen Aufruf ("
                            + label
                            + ").[/yellow]"
                        )
                        continue
                    self.ui.console.print(
                        "[red]Versuch "
                        + str(attempt)
                        + "/"
                        + str(self.max_retries)
                        + " fehlgeschlagen: "
                        + str(last_error)
                        + "[/red]"
                    )
                elif exc.saw_thinking and not think_off_tried and self._think_active is not None:
                    think_off_tried = True
                    self.ui.auto_think_offs += 1
                    self.ui.console.print(
                        "[yellow]Automatik: Thinking fuer diesen Aufruf deaktiviert "
                        "(Phase: "
                        + phase
                        + "), da das Output-Budget von der Denkphase "
                        "aufgebraucht wurde.[/yellow]"
                    )
                    continue
                else:
                    self.ui.console.print(
                        "[red]Versuch "
                        + str(attempt)
                        + "/"
                        + str(self.max_retries)
                        + " fehlgeschlagen: "
                        + str(last_error)
                        + "[/red]"
                    )
            except Exception as exc:
                message = str(exc).lower()
                if self._think_active is not None and "think" in message:
                    self._think_active = None
                    self.ui.console.print(
                        "[yellow]Server akzeptiert die 'think'-Option nicht "
                        + EM
                        + " wiederhole ohne sie.[/yellow]"
                    )
                    continue
                last_error = exc
                self.ui.console.print(
                    "[red]Versuch "
                    + str(attempt)
                    + "/"
                    + str(self.max_retries)
                    + " fehlgeschlagen: "
                    + str(last_error)
                    + "[/red]"
                )
                if "runner has unexpectedly stopped" in message:
                    self.ui.console.print(
                        "[yellow]Der Ollama-Runner ist abgestuerzt (Ressourcenlimit oder "
                        "interner Fehler). Moegliche Abhilfe: andere Modelle entladen "
                        "(ollama stop), --num-ctx reduzieren, Server-Logs pruefen bzw. "
                        "Ollama aktualisieren. Laengerer Backoff vor dem naechsten "
                        "Versuch, damit der Runner das Modell neu laden kann.[/yellow]"
                    )
                    if attempt < self.max_retries:
                        time.sleep(10 * attempt)
                    continue
            if attempt < self.max_retries:
                time.sleep(2 * attempt)
        raise RuntimeError(
            f"Modellaufruf nach {self.max_retries} Versuchen fehlgeschlagen: {last_error} "
            f"(Automatik probiert: num_predict-Erhoehung={boost_tried}, "
            f"Thinking-aus={think_off_tried}). Dauerhafte Abhilfe: --num-predict "
            f"oder --num-ctx erhoehen bzw. Phase aus --think-phases nehmen."
        )

    def _apply_cooldown(self) -> None:
        self._call_count += 1
        if self.cooldown_calls > 0 and self._call_count % self.cooldown_calls == 0:
            pause = self.cooldown_long_s
            kind = "lange Pause"
        else:
            pause = self.cooldown_s
            kind = "Pause"
        if pause <= 0:
            return
        self.ui.console.print(f"[dim]Server-{kind} ({self._call_count} Aufrufe): {pause:.1f}s …[/dim]")
        time.sleep(pause)

    def _phase_of(self, label: str) -> str:
        return label.split()[0].lower() if label else ""

    def _system_prompt(self, think_enabled: bool) -> str:
        if think_enabled:
            return SYSTEM_PROMPT + THINK_HINT
        return SYSTEM_PROMPT

    def _stream_once(
        self,
        prompt: str,
        label: str,
        num_predict: int,
        think_enabled: bool,
        assistant_prefix: str | None = None,
    ) -> str:
        display_label = label + (" (Antwort)" if assistant_prefix else "")
        self.ui.begin_call(display_label)
        start = time.monotonic()
        messages: list[dict] = [
            {"role": "system", "content": self._system_prompt(think_enabled)},
            {"role": "user", "content": prompt},
        ]
        if assistant_prefix is not None:
            messages.append(
                {
                    "role": "assistant",
                    "content": assistant_prefix,
                }
            )
        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "options": {"num_ctx": self.num_ctx, "num_predict": num_predict},
            "stream": True,
        }
        if self._think_active is not None:
            kwargs["think"] = think_enabled

        ttft: float | None = None
        parts: list[str] = []
        thinking_parts: list[str] = []
        usage: dict = {}
        done_reason: str | None = None
        saw_thinking = False
        try:
            try:
                stream = self.client.chat(**kwargs)
            except TypeError:
                kwargs.pop("think", None)
                stream = self.client.chat(**kwargs)
            for chunk in stream:
                message = _get(chunk, "message", {})
                thinking = _get(message, "thinking", "") or ""
                content = _get(message, "content", "") or ""
                if thinking:
                    if ttft is None:
                        ttft = time.monotonic() - start
                    saw_thinking = True
                    thinking_parts.append(thinking)
                    self.ui.think_token(thinking)
                if content:
                    if ttft is None:
                        ttft = time.monotonic() - start
                    parts.append(content)
                    self.ui.token(content)
                if _get(chunk, "done", False):
                    done_reason = _get(chunk, "done_reason")
                    usage = {key: _get(chunk, key) for key in USAGE_KEYS}
        finally:
            elapsed = time.monotonic() - start
            self.ui.end_call(
                usage,
                elapsed,
                ttft,
                estimate_tokens(prompt + (assistant_prefix or ""), self.chars_per_token),
                display_label,
            )
        text = strip_think("".join(parts))
        if not text:
            if done_reason == "length":
                raise BudgetCutOff(
                    saw_thinking,
                    thinking_text="".join(thinking_parts),
                    think_tokens=self.ui.current_think_tokens,
                )
            raise RuntimeError(
                "leere Antwort vom Modell"
                + (" (nur Denkphase empfangen, kein Antwortinhalt)" if saw_thinking else "")
            )
        if done_reason == "length":
            raise BudgetCutOff(
                saw_thinking,
                thinking_text="".join(thinking_parts),
                think_tokens=self.ui.current_think_tokens,
                partial_text=text,
                partial_tokens=self.ui.current_tokens,
            )
        return text

    def _salvage_call(
        self, prompt: str, label: str, thinking_text: str, num_predict: int
    ) -> tuple[str, float]:
        start = time.monotonic()
        result = self._stream_once(
            prompt, label, num_predict, False, assistant_prefix=self._closed_think(thinking_text)
        )
        return result, time.monotonic() - start

    def _closed_think(self, thinking_text: str) -> str:
        return "<think" + ">\n" + thinking_text.strip() + "\n</think" + ">\n\n"

    def _continue_call(
        self, prompt: str, label: str, exc: BudgetCutOff, num_predict: int
    ) -> str:
        prefix = self._closed_think(exc.thinking_text) if exc.thinking_text else ""
        prefix += exc.partial_text
        return self._stream_once(
            prompt, label, num_predict, False, assistant_prefix=prefix
        )

    @staticmethod
    def _join_continuation(partial: str, continuation: str) -> str:
        if not continuation:
            return partial
        max_check = min(120, len(partial), len(continuation))
        for size in range(max_check, 5, -1):
            if partial[-size:] == continuation[:size]:
                return partial + continuation[size:]
        return partial + continuation

    def _record_continue(self, partial_tokens: int, elapsed_s: float) -> None:
        self.ui.continues += 1
        self.ui.continue_tokens += self.ui.last_output_tokens
        self.ui.continue_seconds += elapsed_s
        self.ui.console.print(
            "[yellow]Fortsetzung "
            + EM
            + f" Call 1 (Antwort-Teil): {partial_tokens} tok, Call 2 (Weiter): "
            f"{self.ui.last_output_tokens} tok, {elapsed_s:.1f}s[/yellow]"
        )

    def _record_salvage(self, think_tokens: int, elapsed_s: float) -> None:
        self.ui.salvage_calls += 1
        self.ui.salvage_answer_tokens += self.ui.last_output_tokens
        self.ui.salvage_seconds += elapsed_s
        self.ui.console.print(
            "[yellow]Salvage "
            + EM
            + f" Call 1 (Denken): {think_tokens} tok, Call 2 (Antwort): "
            f"{self.ui.last_output_tokens} tok, {elapsed_s:.1f}s[/yellow]"
        )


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


def summarize_chunks(
    llm: LLM, chunks: list[str], goal: str, language: str, chars_per_token: int
) -> list[str]:
    summaries: list[str] = []
    total = len(chunks)
    for index, chunk in enumerate(chunks, 1):
        prompt = MAP_PROMPT.format(
            language=language,
            goal_block=goal_block(goal),
            chunk=chunk,
        )
        summaries.append(llm.chat(prompt, label=f"Map {index}/{total}"))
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

        llm.ui.add_steps(len(batches), f"Reduce: Stufe {round_number}")
        merged: list[str] = []
        for index, group in enumerate(batches, 1):
            prompt = REDUCE_PROMPT.format(
                language=language,
                goal_block=goal_block(goal),
                summaries="\n\n".join(f"[{i}] {t}" for i, t in enumerate(group, 1)),
            )
            merged.append(llm.chat(prompt, label=f"Reduce {round_number} · {index}/{len(batches)}"))
        if len(merged) >= len(texts):
            break
        texts = merged
        round_number += 1
    return texts


def build_outline(
    llm: LLM, summaries: list[str], goal: str, language: str
) -> list[tuple[str, str]]:
    prompt = OUTLINE_PROMPT.format(
        language=language,
        goal_block=goal_block(goal),
        summaries="\n\n".join(summaries),
    )
    outline_text = llm.chat(prompt, label="Outline")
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
        parts.append(llm.chat(prompt, label=f"Expansion {index}/{total}: {title}"))
    return parts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lange Zusammenfassungen via Ollama (Outline + Expansion).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", type=Path, help="Eingabedatei mit dem Langtext (txt/md)")
    parser.add_argument(
        "-o", "--output", type=Path, help="Ausgabedatei (Markdown), Standard: <input>_summary.md"
    )
    parser.add_argument("--host", default="http://localhost:11434", help="Ollama-Server des entfernten Hosts")
    parser.add_argument("--model", default="qwen3.5:4b", help="Modellname auf dem Ollama-Server")
    parser.add_argument("--goal", default=None, help="Ziel/Fokus der Zusammenfassung, z. B. 'Fokus auf Risiken legen'")
    parser.add_argument("--language", default="Deutsch", help="Ausgabesprache")
    parser.add_argument("--num-ctx", type=int, default=8192, help="Kontextfenster je Aufruf")
    parser.add_argument("--num-predict", type=int, default=2048, help="Max. Ausgabe-Tokens je Aufruf")
    parser.add_argument("--chunk-tokens", type=int, default=3000, help="Zielgröße eines Chunks in Tokens")
    parser.add_argument("--overlap-tokens", type=int, default=200, help="Überlappung zwischen Chunks in Tokens")
    parser.add_argument("--target-words", type=int, default=3000, help="Grobe Ziellänge der Endzusammenfassung in Wörtern")
    parser.add_argument("--chars-per-token", type=int, default=4, help="Grobe Umrechnung Zeichen pro Token")
    parser.add_argument("--timeout", type=int, default=600, help="Timeout je Modellaufruf in Sekunden")
    parser.add_argument(
        "--think",
        action="store_true",
        help="Thinking-Modus des Modells aktivieren (Standard: aus)",
    )
    parser.add_argument(
        "--think-phases",
        default="outline,expansion",
        help="Phasen mit Thinking, wenn --think gesetzt ist (map,reduce,outline,expansion,all)",
    )
    parser.add_argument(
        "--max-num-predict",
        type=int,
        default=0,
        help="Harte Obergrenze fuer die num_predict-Automatik (0 = nur Kontext-Headroom)",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=1.0,
        help="Pause nach jedem Modellaufruf in Sekunden (0 = aus)",
    )
    parser.add_argument(
        "--cooldown-calls",
        type=int,
        default=10,
        help="Alle N Aufrufe eine laengere Pause einlegen (0 = nie)",
    )
    parser.add_argument(
        "--cooldown-long",
        type=float,
        default=8.0,
        help="Laenge der laengeren Pause alle --cooldown-calls Aufrufe in Sekunden",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    valid_phases = {"map", "reduce", "outline", "expansion"}
    if args.think_phases.strip().lower() == "all":
        think_phases = frozenset(valid_phases)
    else:
        think_phases = frozenset(
            phase.strip().lower() for phase in args.think_phases.split(",") if phase.strip()
        )
        unknown = think_phases - valid_phases
        if unknown:
            sys.exit(
                f"Unbekannte Phase(n) in --think-phases: {', '.join(sorted(unknown))}. "
                f"Erlaubt: {', '.join(sorted(valid_phases))} oder 'all'"
            )
        if not think_phases:
            think_phases = frozenset()

    text = args.input.read_text(encoding="utf-8")
    output = args.output or args.input.with_name(f"{args.input.stem}_summary.md")

    with Harness() as ui:
        ui.console.clear()
        ui.console.print(
            f"[bold]SLM Summarizer[/bold] — {args.input} "
            f"({len(text):,} Zeichen, ~{estimate_tokens(text, args.chars_per_token):,} Tokens) "
            f"→ {output}",
        )
        llm = LLM(
            client=Client(host=args.host, timeout=args.timeout),
            model=args.model,
            num_ctx=args.num_ctx,
            num_predict=args.num_predict,
            ui=ui,
            chars_per_token=args.chars_per_token,
            think=args.think,
            think_phases=think_phases,
            max_num_predict=args.max_num_predict,
            cooldown_s=args.cooldown,
            cooldown_calls=args.cooldown_calls,
            cooldown_long_s=args.cooldown_long,
        )

        ui.console.print("[bold blue]Schritt 1/4:[/bold blue] Chunks zusammenfassen (Map)")
        max_chunk_chars = args.chunk_tokens * args.chars_per_token
        chunks = chunk_text(text, max_chunk_chars, args.overlap_tokens * args.chars_per_token)
        ui.add_steps(len(chunks), "Map: Chunk-Zusammenfassungen")
        summaries = summarize_chunks(llm, chunks, args.goal, args.language, args.chars_per_token)

        ui.console.print("[bold blue]Schritt 2/4:[/bold blue] Zusammenfassungen verdichten (Reduce)")
        summary_budget = int(args.num_ctx * 0.3)
        summaries = fit_summaries(
            llm, summaries, args.goal, args.language, summary_budget, args.chars_per_token
        )

        ui.console.print("[bold blue]Schritt 3/4:[/bold blue] Gliederung erstellen (Outline)")
        ui.add_steps(1, "Outline: Gliederung")
        sections = build_outline(llm, summaries, args.goal, args.language)
        outline_lines = "\n".join(
            f"{i}. {title} — {description}" for i, (title, description) in enumerate(sections, 1)
        )

        ui.console.print("[bold blue]Schritt 4/4:[/bold blue] Abschnitte ausformulieren (Expansion)")
        ui.add_steps(len(sections), "Expansion: Abschnitte")
        parts = expand_sections(
            llm, sections, summaries, outline_lines, args.goal, args.language, args.target_words
        )

        document = f"# Zusammenfassung: {args.input.stem}\n\n" + "\n\n".join(parts) + "\n"
        output.write_text(document, encoding="utf-8")

    ui.console.print(f"[bold green]Fertig:[/bold green] {output} ({len(document.split()):,} Wörter)")
    ui.console.print(f"[dim]{ui.summary_line()}[/dim]")


if __name__ == "__main__":
    main()
