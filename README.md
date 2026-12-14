# Documentation Protocol

**Documentation Protocol** is a frequency-agnostic, scalable Python package and CLI for **macroeconomic regime detection**, **leak-free walk-forward revenue forecasting**, and **transferable cross-customer model tuning**.

Instead of rebuilding and hand-tuning a separate pipeline for every company or product, Documentation Protocol separates:
1. **The Modeling Engine** (`src/documentation_protocol/engine/`) — stateless, frequency-agnostic feature selection (RF-RFE), dimensionality reduction (none / static PCA / R²-PCA), Gaussian HMM regime detection, and regime-aware forecasting.
2. **Customer / Product Profiles** (`profiles/`) — lightweight YAML specs declaring sector tags, time frequency (`D`, `W`, `M`, `Q`), structural breaks, and data connectors.
3. **The Protocol & Tuning Memory** (`knowledge_base/`) — structured search-space contracts and reusable experiment logs so tuning insights from one customer warm-start the next (Phase 2: LangGraph auto-tuning with pluggable Ollama / OpenAI / Anthropic / Gemini models).

---

## Quickstart

### 1. Install

```bash
pip install -e .
```

Optional extras:
```bash
pip install -e ".[agent]"   # Phase 2 LangGraph + pluggable LLM providers
pip install -e ".[dev]"     # Testing & plotting utilities
```

### 2. Add Local Data

No proprietary or cached datasets are committed to this repository. See [`data/README.md`](data/README.md) for the expected local folder layout and `.env.example` for API keys.

### 3. Run the CLI

```bash
# Inspect a profile's canonical target series and aligned macro indicators
docproto inspect --profile profiles/examples/walmart_quarterly.yaml

# Run a leak-free expanding-window walk-forward backtest
docproto backtest --profile profiles/examples/target_quarterly.yaml --test-periods 12 --show-steps

# Benchmark all profiles in a directory and append runs to knowledge_base/experiments.jsonl
docproto benchmark --profiles-dir profiles/examples --test-periods 12 --save-log
```

---

## Architecture Overview

```text
Documentation-Protocol/
├── pyproject.toml
├── .env.example
├── src/documentation_protocol/
│   ├── schemas.py              # Pydantic models (CustomerProfile, ModelConfig, BacktestReport)
│   ├── time_utils.py           # Frequency-agnostic time engine (D / W / M / Q + fiscal alignment)
│   ├── connectors/             # Pluggable macro & target adapters -> canonical [date, revenue, yoy_growth]
│   ├── engine/                 # Leak-free RF-RFE + PCA + Gaussian HMM + walk-forward backtester
│   └── cli.py                  # Typer CLI (`docproto` / `doc-protocol`)
├── profiles/examples/          # Declarative YAML customer/product profile templates
├── knowledge_base/             # Global capability contract (`protocol.yaml`) & tuning memory
├── data/                       # Local data directory (gitignored)
└── tests/                      # Unit & synthetic end-to-end tests
```

---

## Roadmap

- **Phase 1 (this PR)**: Frequency-agnostic core package, pluggable connectors, leak-free walk-forward backtester, starter profile templates, CLI, and synthetic tests.
- **Phase 2**: LangGraph auto-tuning workflow with pluggable LLM providers (`ollama`, `openai`, `anthropic`, `google_genai`) and cross-customer playbook RAG memory.
- **Phase 3**: Live FRED & SEC EDGAR data refresh commands and monthly/weekly adapter presets.
