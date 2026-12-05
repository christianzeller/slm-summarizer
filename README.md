# SLM Summarizer — Long-Form Summaries with Outline + Expansion

Produces detailed, long summaries (several thousand words) from long documents
using a small local model served by [Ollama](https://ollama.com/) — for example
`qwen3.5:4b`, but any chat model available on your Ollama server works
(`llama3.2`, `gemma3`, `phi4-mini`, ...). The model is just an example; the
pipeline is model-agnostic.

```
Long input text ──▶ detailed, multi-thousand-word Markdown summary
```

The tool runs against a **remote Ollama server**, streams everything live to
your terminal, and deals with the classic small-model problems itself: context
window limits, thinking budgets, cut-off responses and hot/unstable servers.

## Why Outline + Expansion?

With Ollama, `num_ctx` limits **prompt + output combined**. A summary longer
than the context window can therefore never be produced "in one shot". This
script works around that by keeping every single model response short:

```
Long input text
   │
   ├── 1. Map:       The text is split into chunks (~3000 tokens, with overlap);
   │                 each chunk gets a detailed partial summary
   │
   ├── 2. Reduce:    Partial summaries are hierarchically condensed until
   │                 everything fits into the context window (facts are kept)
   │
   ├── 3. Outline:   The model creates a numbered outline (6–12 sections)
   │
   └── 4. Expansion: Each outline section gets its OWN model call that writes
                     only that section (~300–1200 words)
                     → all sections are joined into one Markdown document
```

The optional **goal** (`--goal`) is injected into every phase — Map, Reduce,
Outline and Expansion. For example:
`--goal "Focus on the financial risks and mention every number that appears"`.

## Requirements

- Python 3.10+ (`uv` can even install Python itself if needed)
- An Ollama server reachable on your network, e.g. `http://192.168.1.50:11434` (example — use your own address)
- A model pulled on that server, e.g. `ollama pull qwen3.5:4b`

## What is UV, and why?

[uv](https://docs.astral.sh/uv/) is a fast Python package and project manager
(written in Rust; think "pip + virtualenv + poetry in one tool"). It handles
everything needed here:

- **Virtualenv management**: automatically creates a per-project `.venv` — no more manual `python -m venv`
- **Dependencies**: installs packages from `pyproject.toml` automatically and produces a reproducible `uv.lock`
- **Python versions**: can download missing Python versions by itself (`uv python install 3.12`)
- **`uv run`**: runs scripts inside the project environment and **automatically installs missing dependencies first** — there is no separate "install" step

### Installing UV

**Linux / macOS:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Alternative via pip/pipx (works everywhere):**

```bash
pip install uv
```

Then open a new shell (or run `source $HOME/.local/bin/env`) so that `uv` is on your PATH.

## Installation & Usage

```bash
git clone https://github.com/christianzeller/slm-summarizer
cd slm-summarizer
uv sync            # creates .venv + installs 'ollama' and 'rich' (only needed the first time)
```

First run against your Ollama server:

```bash
uv run summarize.py path/to/text.md \
    --host http://192.168.1.50:11434 \
    --model qwen3.5:4b \
    --goal "Extract the key statements and all decisions"
```

The result is written next to the input file as `text_summary.md` by default.
Progress messages go to `stderr`. On startup the screen is cleared, then the
live harness takes over (see next section).

## Live Harness

While running, the terminal shows a live harness (the screen is cleared at
start):

- **Progress bar** with per-step counters and elapsed time (ticks even during
  long, silent phases).
- **Live preview** of the generated text: the last few lines, typed in real
  time as the tokens stream in. Older lines shift up and fade out. While the
  model thinks, the preview switches to the (italic) thinking stream.
- **Statistics panel**: TTFT, prefill and output tokens and tok/s (per call
  and cumulative, thinking and content counted separately), a stall indicator
  for silent phases (prefill / model reload), and counters for automatic
  interventions (see below).
- Yellow log lines for every automatic measure: salvages, output-budget
  boosts, thinking deactivations, server cooldowns and runner crashes.

## All Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `input` | – | Input file (`.txt`/`.md`) |
| `-o` / `--output` | `<input>_summary.md` | Output file |
| `--host` | `http://localhost:11434` | Address of the Ollama server |
| `--model` | `qwen3.5:4b` | Model name on the server (example — use any model you have) |
| `--goal` | – | Goal/focus of the summary (optional) |
| `--language` | `Deutsch` | Output language |
| `--num-ctx` | `8192` | Context window per call |
| `--num-predict` | `2048` | Max. output tokens per call — see [thinking budget](#thinking-mode-and-the-thinking-budget) |
| `--max-num-predict` | `0` | Hard ceiling for all automatic `num_predict` increases (0 = context headroom only) |
| `--chunk-tokens` | `3000` | Target chunk size in tokens |
| `--overlap-tokens` | `200` | Overlap between chunks |
| `--target-words` | `3000` | Rough target length of the final summary in words |
| `--chars-per-token` | `4` | Rough characters-per-token conversion |
| `--timeout` | `600` | Timeout per model call (seconds) |
| `--think` | off | Enable the model's thinking mode (Qwen3/3.5 etc.) |
| `--think-phases` | `outline,expansion` | Phases that think when `--think` is set (`map`,`reduce`,`outline`,`expansion` or `all`) |
| `--cooldown` | `1.0` | Pause after each model call in seconds (0 = off) |
| `--cooldown-calls` | `10` | Insert a longer pause every N calls (0 = never) |
| `--cooldown-long` | `8.0` | Length of that longer pause in seconds |

### Examples

Focused short version with a larger context window (if the server has RAM):

```bash
uv run summarize.py report.md \
    --host http://192.168.1.50:11434 \
    --num-ctx 16384 \
    --goal "Only extract the risks and open questions" \
    --target-words 1500
```

Very long, detailed summary:

```bash
uv run summarize.py book.txt \
    --host http://192.168.1.50:11434 \
    --target-words 6000 \
    -o book_detailed.md
```

## Thinking Mode and the Thinking Budget

### With and without thinking

*With thinking* (recommended for complex `--goal` analysis tasks):
`--think` activates thinking only for the `outline` and `expansion` phases by
default — mechanical phases (Map/Reduce) skip it, and the system prompt
automatically asks for a brief thinking phase so the answer does not get
crowded out. Other phase selections: `--think-phases all`,
`--think-phases outline` or `--think-phases map,reduce`.

*Without thinking* (recommended for plain summaries): simply omit `--think`.
The script then sends `think: false` explicitly on every call, so the model
answers directly.

In both cases, any reasoning the model still emits inside thinking tags is
automatically stripped. Requires Ollama 0.9+; older servers are handled
gracefully and the option is skipped.

### Two-step thinking budget (salvage)

When a thinking call is cut off at the output limit (`done_reason=length`)
while the model is still inside its thinking phase, simply raising
`num_predict` does not help — the model just thinks longer and gets cut
again. Instead the script follows the official Qwen two-step pattern:

1. **Call 1** runs with your `num_predict` as the thinking budget.
2. If it ends cut off mid-thinking, the reasoning collected so far is appended
   to the conversation as a *closed* assistant message (`<think>`…`</think>`) and **Call 2** runs with thinking disabled and the full
   output budget for the final answer.
3. If Call 2 is also cut off, it is retried once with a larger `num_predict`
   (capped by `--max-num-predict`), then the script fails with a clear error.

With thinking enabled, `num_predict` therefore acts as the *thinking budget*:
tune it to how long the model should be allowed to ponder, and the answer
itself always gets the same budget again. Every salvage is logged in yellow
(thinking tokens of Call 1 vs. answer tokens of Call 2 and its duration), and
the stats panel plus the final summary line show an aggregate so you can tune
the budget value:

- Salvage on **almost every** thinking call → budget too small, every salvage
  costs a second prefill → raise `--num-predict` a bit.
- Salvage **never** triggers → you can lower `--num-predict` to save thinking
  time and memory.

### Other cut-offs and small devices

If a call is cut off **after** answer text has already been produced (the
thinking phase was done, but the answer ran into the limit), the script does
not silently accept the truncated text: a continuation call appends the
closed thinking block plus the partial answer as an assistant message and
lets the model write on with a fresh output budget. The pieces are joined
(overlapping repeats are removed). If the continuation is cut off again or
fails, the script keeps the text produced so far and prints a yellow warning
instead of aborting the whole run.

If a call without thinking is cut off *before* any answer text arrives, the
script retries it once with `num_predict` doubled (capped by the remaining
context headroom and `--max-num-predict`). Every automatic measure is
printed in yellow and counted in the stats panel and the final summary line
(`Fortsetzung` / continuation calls included). Escalations only apply to the
affected call; your CLI parameters stay untouched.

On small devices (e.g. a Jetson with unified memory) a very large
`num_predict` can exhaust memory and crash the model runner. Set
`--max-num-predict 6144` (or lower) to cap all automatic retries at a value
your hardware can handle — if the cap is reached and the call still fails,
the script fails with a clear error instead of taking the server down.

## Tuning Tips for the Ollama Server

- **Recommended run for Qwen3.5-4B with thinking:**

  ```bash
  uv run summarize.py input.txt \
      --host http://servername:11434 \
      --model qwen3.5:4b \
      --goal "..." \
      -o zusammenfassung.md \
      --think --num-predict 4096 --num-ctx 16384 \
      --chunk-tokens 5000 --max-num-predict 6144
  ```

  If the model runner crashes repeatedly, reduce `--num-ctx` to `12288` and
  check the server logs (`journalctl -u ollama -n 100` or `docker logs`).
- **More context is cheap on Qwen3.5:** The 4B model uses a hybrid
  architecture (Gated DeltaNet, only every 4th layer is full attention), so
  the KV cache grows very slowly — measured with Ollama:

  | Context | KV cache (f16) |
  |---|---|
  | 4k | ~128 MiB |
  | 16k | ~512 MiB |
  | 32k | ~1 GiB |

  `--num-ctx 16384` with `--think` and `--num-predict 4096` therefore costs
  well under 1 GiB of extra memory. With older full-attention models (e.g.
  Qwen3) the same settings need several times more; there, flash attention
  and a quantized KV cache help — set on the server:
  `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`.
- **Don't set `--num-predict` too low** (in *non-thinking* mode), otherwise
  expansion sections get cut off mid-sentence — the default of 2048 matches
  the word targets.
- **Bigger chunks for bigger contexts:** A larger `--num-ctx` also allows
  bigger chunks (`--chunk-tokens 5000`), which reduces the number of Map
  calls. Note that Ollama defaults to a 4k context below 24 GiB of VRAM —
  this script always passes `num_ctx` explicitly, so the setting applies.
- **Token estimation:** The script estimates tokens without a tokenizer using
  `--chars-per-token` (default 4). For text with many umlauts/long words, `3`
  is more realistic — the estimate only affects chunk sizes, not the hard
  context limit enforced by Ollama.
- **Server cooling:** By default the script pauses 1s after every call and
  8s after every 10th call so the server can free memory and cool down —
  useful for small hosts running hot under sustained load. Disable with
  `--cooldown 0`.

## Error Handling

- Every model call is retried up to 3 times (e.g. for network issues or while
  the model is still loading).
- **Salvage failure:** a thinking call that is cut off twice even after the
  salvage and its retry aborts with a clear error naming the permanent fix
  (`--num-predict` up, or drop the phase from `--think-phases`).
- **Runner crash** (`model runner has unexpectedly stopped`, status 500): the
  script prints a hint (unload other models via `ollama stop`, reduce
  `--num-ctx`, check server logs, update Ollama) and waits longer before the
  next attempt so the runner can reload the model.
- If the outline cannot be parsed, the script aborts and prints the raw model
  response — then adjust the outline prompt wording or check the model.
