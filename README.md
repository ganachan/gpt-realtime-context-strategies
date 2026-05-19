# GPT Realtime — Context Strategy Benchmark

**Azure AI Foundry v2 SDK · openai 2.x · Realtime WebSocket API**

Benchmarks **7 context-management strategies** (Modes A–G) against the same 10 multi-turn conversation turns, then compares total token consumption, prompt-cache hit rate, and estimated USD cost. A weighted-score formula declares a winner.

Designed as a customer-facing reference for teams building voice agents on the Azure OpenAI Realtime API who want to understand the cost trade-off between conversation memory and token efficiency.

---

## Why this matters

The OpenAI Realtime API charges per token — and in a voice agent, input tokens accumulate fast because the **entire conversation history is re-sent on every turn**. There are several ways to control that growth:

| Approach | Memory | Token growth | Cache friendliness |
|----------|--------|-------------|-------------------|
| Full history (baseline) | ✅ Perfect | Unbounded | ✅ High (stable prefix) |
| Stateless | ❌ None | Flat | ✅ High (same prefix every turn) |
| Sliding window | ⚠️ Last N turns | Bounded | ⚠️ Moderate |
| Compression | ⚠️ Summary | Bounded | ⚠️ Moderate |
| Server truncation | ⚠️ Server-managed | Bounded | ✅ High |
| In-session delete+summarise | ⚠️ Summary | Bounded | ⚠️ Moderate |

This repo runs all seven variants on the **same 10 questions** so the numbers are directly comparable.

---

## Modes

| Mode | Strategy | Description |
|------|----------|-------------|
| **A** | Full history *(baseline)* | Single persistent session — full conversation history re-sent every turn. Maximum context fidelity; unbounded token growth. |
| **B** | Stateless | Persistent session, all conversation items deleted after every turn. Each turn starts fresh. Lowest token count; no memory. |
| **C** | Sliding window | Persistent session, oldest items deleted so only the last `WINDOW_SIZE` Q+A pairs are kept. Bounded memory. |
| **D** | Compression | Persistent session, every `COMPRESS_EVERY` turns old items are replaced with a bullet-point summary injected into `session.instructions`. |
| **E** | Sliding + Compress | Persistent session, combines D (compression into instructions) with C (keep last `WINDOW_SIZE` turns). |
| **F** | Server truncation | Persistent session, `session.truncation` set to `retention_ratio=0.8` — the server automatically drops the oldest tokens. |
| **G** | In-session delete | Persistent session, token-triggered (`total_tokens ≥ SUMMARY_TRIGGER`) delete of old items + inline summary. |

All modes use a **persistent WebSocket connection** (`client.realtime.connect()`) opened once for the whole run.

---

## Benchmark results

> Scenario: 10-turn Abbott FreeStyle Libre 3 patient support conversation.
> Pricing: audio input rate ($32/1M) to model a real voice application.

| Rank | Mode | Strategy | Σ Tokens | Cache % | Est. Cost |
|------|------|----------|----------|---------|-----------|
| 🏆 1 | **B** | Stateless | 7,315 | 70.2 % | $0.3647 |
| 2 | D | Compression | 14,075 | 44.0 % | $0.4712 |
| 3 | E | Sliding + Compress | 15,606 | 37.6 % | $0.5228 |
| 4 | G | In-session delete | 14,787 | 26.3 % | $0.5273 |
| 5 | A | Full history | 17,312 | 45.7 % | $0.5356 |
| 6 | C | Sliding window | 13,766 | 18.6 % | $0.5371 |
| 7 | F | Server truncation | 18,719 | 45.9 % | $0.5764 |

**Winner scoring formula:** `token_rank × 0.60 + cache_rank × 0.40` (lower = better)

### Key take-aways

- **Mode B wins on cost** but has zero conversation memory — it works only when each question is independent.
- **Mode D (Compression)** is the best strategy that preserves memory, costing ~29% more than stateless but retaining conversational context.
- **Mode A (Full history)** is the natural baseline — surprisingly competitive on cost thanks to a high cache hit rate (the long stable prefix gets cached).
- **Mode F (Server truncation)** produced the *most* tokens in this run — the server's auto-drop logic discarded less than expected with only 10 turns.
- **Prompt caching** (Azure prefix cache at $0.40/1M vs $32/1M input) is the single biggest cost lever: Mode B achieves 70 % cache hits because its system prompt is identical every turn.

---

## Setup

```bash
git clone https://github.com/ganachan/gpt-realtime-context-strategies.git
cd gpt-realtime-context-strategies
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

Create a `.env` file (never committed — see `.gitignore`):

```env
AZURE_OPENAI_ENDPOINT=https://<your-foundry-resource>.services.ai.azure.com/
AZURE_OPENAI_DEPLOYMENT=gpt-realtime
AZURE_OPENAI_API_VERSION=2024-12-01-preview
AZURE_OPENAI_API_KEY=<your-key>          # leave blank to use az login

# Optional overrides
AZURE_SUMMARY_DEPLOYMENT=gpt-realtime-mini   # used by _make_summary()
SUMMARY_TRIGGER=600                           # token threshold for Mode G
```

### Auth

Priority order:

1. `AZURE_OPENAI_API_KEY` in `.env`
2. `DefaultAzureCredential` — picks up `az login`, managed identity, or environment variables

The scripts use `AsyncOpenAI` (not `AsyncAzureOpenAI`) with `base_url = {endpoint}/openai/v1` — required for Azure AI Foundry v2 AIServices resources.

---

## Scripts

### `realtime_compare_modes.py` — Strategy comparison *(main script)*

Runs all 7 context-management strategies and declares a winner.

```bash
python realtime_compare_modes.py
```

**Configurable constants** (top of file):

```python
COMPRESS_EVERY  = 5    # compress history after this many turns (Modes D & E)
WINDOW_SIZE     = 2    # prior Q+A pairs to keep in context  (Modes C & E)
SUMMARY_TRIGGER = 600  # total-token threshold that triggers Mode G prune
```

---

### `realtime_token_demo.py` — Basic token demo

Simpler script — runs 6 general-knowledge questions in a single session and prints a per-turn token breakdown table.

```bash
python realtime_token_demo.py
```

**Questions:** capital of France · 7 continents · quantum entanglement · haiku · 17 % of 520 · transformer architecture

**Output columns:** `↑ Input` · `Cached` · `↓ Txt` · `↓ Aud` · `Σ Total` · `⏱ ms`

---

## Token fields explained

| Field | Meaning |
|-------|---------|
| `↑ Input` | Tokens sent to the model (system prompt + history + new message) |
| `Cached` | Subset of input tokens served from Azure prompt cache (billed at ~50×  discount) |
| `↓ Txt` | Output text / transcript tokens |
| `↓ Aud` | Output audio synthesis tokens (~80 % of output, higher unit price) |
| `Σ Total` | `Input + Output` — what Azure bills for the turn |

---

## Pricing constants

| Token type | Rate ($/1M) | Notes |
|-----------|-------------|-------|
| Audio input | $32.00 | Used for input cost — models a real voice app |
| Audio input (cached) | $0.40 | ~98.75 % discount vs. fresh audio input |
| Text output | $16.00 | |
| Audio output | $64.00 | |

Input is priced at the **audio rate** throughout — even though this benchmark sends text — because the target application is a voice agent where customers *speak*. Using audio pricing makes the benchmark cost figures directly comparable to production costs.

---

## Dependencies

```
azure-ai-projects==2.1.0
azure-identity==1.25.3
openai==2.37.0
openai[realtime]
python-dotenv==1.2.2
rich==15.0.0
websockets==15.0.1
```

---

### `realtime_compare_modes.py` — Strategy comparison

Runs 5 context-management strategies against the same 10 questions and declares a winner based on total tokens and cache efficiency.

```bash
python realtime_compare_modes.py
```

**Default questions (10 turns):**

| # | Question | Category |
|---|----------|----------|
| 1 | What is the capital of France? | Geography |
| 2 | List the 7 continents from largest to smallest. | List |
| 3 | Explain quantum entanglement in one sentence. | Science |
| 4 | Write a haiku about autumn leaves. | Creative |
| 5 | What is 17% of 520? Show the calculation. | Math |
| 6 | Name three uses of transformer architecture in AI. | Tech list |
| 7 | What year was the Eiffel Tower built? | History |
| 8 | What is the speed of light in km/s? | Physics |
| 9 | Name the four blood types in humans. | Biology |
| 10 | What does CPU stand for and what does it do? | Computing |

**Strategies compared:**

| Mode | Strategy | How it works |
|------|----------|--------------|
| A | Full history (baseline) | Single session — complete conversation history every turn |
| B | Stateless | Fresh connection per turn — zero history |
| C | Sliding window | Fresh connection per turn — last 2 Q+A pairs injected |
| D | Compression | History replaced with bullet summary every 5 turns |
| E | Sliding + Compress | Sliding window of 2 + compression every 5 turns |

**Winner scoring:** `token_rank × 0.60 + cache_rank × 0.40` (lower = better)

**Configurable constants** (top of `realtime_compare_modes.py`):
```python
COMPRESS_EVERY = 5   # compress after this many turns (Modes D & E)
WINDOW_SIZE    = 2   # prior Q+A pairs to keep in context (Modes C & E)
```

---

## Token fields explained

| Field | Meaning |
|-------|---------|
| `↑ Input` | Total tokens sent to the model (system + history + new message) |
| `Cached` | Subset of input tokens served from Azure prompt cache (billed at ~50%) |
| `↓ Txt` | Output text/transcript tokens |
| `↓ Aud` | Output audio synthesis tokens (~80% of output, higher unit price) |
| `Σ Total` | `Input + Output` — what Azure bills for the turn |

---

## Auth

Priority order:
1. `AZURE_OPENAI_API_KEY` in `.env`
2. `DefaultAzureCredential` — picks up `az login`, managed identity, or env vars

The scripts use `AsyncOpenAI` (not `AsyncAzureOpenAI`) pointed at `{endpoint}/openai/v1` — required for Foundry v2 AIServices resources.
