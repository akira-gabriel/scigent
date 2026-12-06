# scigent

AI-assisted scientific literature search, open-access PDF extraction, and evidence-grounded paper analysis CLI.

## Features

- **Query Translation & Expansion**: Translates research questions (in Portuguese, English, etc.) into concise English academic search keywords using Google Gemini (`gemini-3.5-flash-lite` by default), or accepts manual keywords via `--terms`.
- **Resilient Literature Search**: Queries the **Semantic Scholar Academic Graph API** (with automatic `arXiv` PDF URL resolution) and falls back to **OpenAlex** on rate limits or network failures.
- **Deduplicated Local SQLite Store**: Persists questions, ranked paper links, metadata (`s2_id`, case-insensitive `doi`, normalized `title + year`), structured analyses, and verbatim citations in `scigent.db`.
- **PDF Ingestion & Grounded Analysis**: Organizes verified open-access PDFs by question inside `pdfs/<pergunta>/`, extracts 1-indexed page text with `pypdf`, and uses Gemini Structured Outputs to extract `methodology`, `sample`, `variables`, `results`, `limitations`, and `conclusion` with verbatim `evidence` quotes and page numbers.

## Requirements & Setup

Requires Python `>=3.14` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

Set your Gemini API key (and optionally a Semantic Scholar API key for higher rate limits):

```bash
export GEMINI_API_KEY="your-gemini-api-key"
export S2_API_KEY="optional-semantic-scholar-key"
```

## Usage

Run a full literature search and AI analysis:

```bash
uv run scigent "Qual o impacto de células solares de perovskita na eficiência energética?"
```

Provide English search terms directly (skips AI term generation):

```bash
uv run scigent "Estabilidade térmica em células de perovskita" \
  --terms "perovskite solar cell thermal stability" \
  --limit 5
```

Search and download open-access PDFs without calling Gemini:

```bash
uv run scigent "perovskite solar cell stability" --terms "perovskite solar cell stability" --no-ai
```

Emit structured JSON output:

```bash
uv run scigent "Perovskite stability" --json
```

### CLI Options

| Flag | Description |
| --- | --- |
| `question` | Research question (positional) |
| `--terms` | Custom English search keywords (skips AI query translation) |
| `-n`, `--limit` | Maximum number of articles to retrieve (default: `5`) |
| `--model` | Gemini model name (default: `gemini-3.5-flash-lite`, or `GEMINI_MODEL`) |
| `--db` | Path to SQLite database file (default: `scigent.db`) |
| `--pdf-dir` | Directory for downloaded PDFs (default: `pdfs`) |
| `--no-ai` | Skip Gemini calls (search & PDF download only) |
| `--reanalyze` | Re-run AI analysis even if cached for `(article, model)` |
| `--json` | Output final results as JSON |

## Testing

```bash
uv run pytest -v
```
