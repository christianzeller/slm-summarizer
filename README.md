# Qwen Summarizer — Lange Zusammenfassungen mit Outline + Expansion

Erzeugt ausführliche Zusammenfassungen (mehrere tausend Wörter) aus langen Texten
mit einem kleinen lokalen Modell (z. B. `qwen3:4b`), das nur ein begrenztes
Kontextfenster hat.

## Warum Outline + Expansion?

`num_ctx` begrenzt bei Ollama **Prompt + Ausgabe zusammen**. Eine
Zusammenfassung, die länger als das Kontextfenster ist, kann das Modell also
nicht "in einem Rutsch" erzeugen. Dieses Skript umgeht das, indem jede einzelne
Modellantwort kurz bleibt:

```
Langer Text
   │
   ├─ 1. Map:       Text wird in Chunks (~3000 Tokens, mit Überlappung) geteilt,
   │                jeder Chunk wird detailliert zusammengefasst
   │
   ├─ 2. Reduce:    Teil-Zusammenfassungen werden hierarchisch verdichtet,
   │                bis alles ins Kontextfenster passt (Fakten bleiben erhalten)
   │
   ├─ 3. Outline:   Modell erstellt eine nummerierte Gliederung (6–12 Abschnitte)
   │
   └─ 4. Expansion: Je Gliederungspunkt EIN eigener Modellaufruf, der nur diesen
                    Abschnitt ausformuliert (~300–1200 Wörter)
                    → Ergebnisse werden zu einem Markdown-Dokument verbunden
```

Das optionale **Ziel** (`--goal`) wird in jede Phase injiziert — Map, Reduce,
Outline und Expansion berücksichtigen es. So kannst du z. B. sagen:
`--goal "Fokus auf die finanziellen Risiken legen und alle genannten Zahlen nennen"`.

## Voraussetzungen

- Python 3.10+ (wird von `uv` bei Bedarf sogar automatisch installiert)
- Ein Ollama-Server im Netzwerk, z. B. `http://192.168.1.50:11434` (Beispiel — eigene IP eintragen)
- Das Modell muss auf dem Server vorhanden sein, z. B. `ollama pull qwen3:4b`

## Was ist UV und warum?

[uv](https://docs.astral.sh/uv/) ist ein schneller Python-Paket- und
Projektmanager (Rust-basiert, Nachfolger-Ansatz zu pip/virtualenv/poetry).
Es erledigt alles in einem Tool:

- **Virtualenv-Verwaltung**: legt pro Projekt automatisch eine `.venv` an — kein manuelles `python -m venv` mehr
- **Abhängigkeiten**: installiert Pakete aus `pyproject.toml` automatisch und erzeugt eine reproduzierbare `uv.lock`
- **Python-Versionen**: kann fehlende Python-Versionen selbst herunterladen (`uv python install 3.12`)
- **`uv run`**: führt Skripte im Projekt-Environment aus und installiert fehlende Abhängigkeiten **vorher automatisch** — es gibt keinen separaten "install"-Schritt mehr

### UV installieren

**Linux / macOS:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Alternativ via pip/pipx (funktioniert überall):**

```bash
pip install uv
```

Danach eine neue Shell öffnen (oder `source $HOME/.local/bin/env`), damit `uv` im PATH liegt.

## Installation & Start

```bash
cd qwen-summarizer
uv sync            # erstellt .venv + installiert 'ollama' (nur beim ersten Mal nötig)
```

Erster Testlauf gegen den Ollama-Server:

```bash
uv run summarize.py pfad/zum/text.md \
    --host http://192.168.1.50:11434 \
    --model qwen3:4b \
    --goal "Kernaussagen und alle Entscheidungen herausarbeiten"
```

Die Ausgabe landet standardmäßig neben der Eingabedatei als
`text_zusammenfassung.md`. Statusmeldungen erscheinen auf `stderr`.

## Alle Parameter

| Parameter | Standard | Bedeutung |
|---|---|---|
| `input` | – | Eingabedatei (`.txt`/`.md`) |
| `-o` / `--output` | `<input>_zusammenfassung.md` | Ausgabedatei |
| `--host` | `http://localhost:11434` | Adresse des Ollama-Servers |
| `--model` | `qwen3:4b` | Modellname auf dem Server |
| `--goal` | – | Ziel/Fokus der Zusammenfassung (optional) |
| `--language` | `Deutsch` | Ausgabesprache |
| `--num-ctx` | `8192` | Kontextfenster je Aufruf |
| `--num-predict` | `2048` | max. Ausgabe-Tokens je Aufruf |
| `--chunk-tokens` | `3000` | Zielgröße eines Chunks in Tokens |
| `--overlap-tokens` | `200` | Überlappung zwischen Chunks |
| `--target-words` | `3000` | grobe Ziellänge des Endtextes in Wörtern |
| `--chars-per-token` | `4` | Umrechnung Zeichen→Token (deutsche Texte: 3–4) |
| `--timeout` | `600` | Timeout je Modellaufruf (Sekunden) |

### Beispiele

Kurzfassung mit Fokus und größerem Kontextfenster (wenn der Server RAM hat):

```bash
uv run summarize.py bericht.md \
    --host http://192.168.1.50:11434 \
    --num-ctx 16384 \
    --goal "Nur die Risiken und offenen Fragen herausarbeiten" \
    --target-words 1500
```

Sehr lange, detaillierte Zusammenfassung:

```bash
uv run summarize.py buch.txt \
    --host http://192.168.1.50:11434 \
    --target-words 6000 \
    -o buch_detailliert.md
```

## Tuning-Tipps für den Ollama-Server

- **Mehr Kontext kostet RAM:** `--num-ctx 16384` geht bei Qwen3-4B meist gut.
  Mit Flash Attention und quantisiertem KV-Cache halbiert sich der
  KV-Speicherbedarf — auf dem Server setzen:
  `OLLAMA_FLASH_ATTENTION=1` und `OLLAMA_KV_CACHE_TYPE=q8_0`.
- **`--num-predict` nicht zu klein** wählen, sonst werden Expansions-Abschnitte
  mitten im Satz abgeschnitten (Standard 2048 passt zu den Wortvorgaben).
- **Token-Schätzung:** Das Skript rechnet ohne Tokenizer mit
  `--chars-per-token` (Standard 4). Bei sehr textlastigen Inhalten mit vielen
  Umlauten/Langwörtern eher `3` setzen — die Schätzung wirkt nur auf die
  Chunk-Größen, nicht auf die harte Kontextgrenze von Ollama.
- **Qwen3 Thinking-Modus:** Falls das Modell innerhalb spezieller Thinking-Tags
  "denkt", werden diese Blöcke automatisch aus der Antwort entfernt.

## Fehlerbehandlung

- Jeder Modellaufruf wird bis zu 3× wiederholt (z. B. bei Netzwerkproblemen oder
  während das Modell gerade geladen wird).
- Kann die Gliederung nicht geparst werden, bricht das Skript mit der rohen
  Modellantwort ab — dann Formulierung des Gliederungsschritts anpassen oder
  Modell prüfen.
