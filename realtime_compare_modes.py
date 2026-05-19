"""
GPT Realtime — Context Strategy Comparison
===========================================
Azure AI Foundry v2 SDK · openai 2.x · Realtime WebSocket API

Runs 5 context-management strategies against the same 10 questions,
then compares total accumulated tokens, cache hit rates, and declares
a winner based on a weighted score.

Strategies
──────────
  A · Full history      — single session, complete history every turn (baseline)
  B · Stateless         — persistent session, items deleted after each turn (no memory)
  C · Sliding window    — persistent session, oldest items deleted to keep last 2 turns
  D · Compression       — persistent session, old items deleted + summary in instructions every 5 turns
  E · Sliding + Compress— persistent session, older items deleted, summary + last 2 turns kept
  F · Srv-truncation    — single session, server drops oldest items automatically
  G · In-session delete — single session, token-triggered delete + summarize

Winner scoring
──────────────
  • Total token rank   × 0.60   (lower tokens = better)
  • Cache hit rate rank × 0.40  (higher cache % = better)
  Lower combined score wins.

Compression note
────────────────
  Modes D and E use a Python extractive helper to compress history into a
  compact bullet list (no second model call required for the demo).
  In production, replace _make_summary() with a gpt-4o-mini
  chat.completions call for semantically richer summaries.
"""

import asyncio
import os
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import AsyncOpenAI

# ── Config ────────────────────────────────────────────────────────────────────

load_dotenv(override=True)  # .env overrides system env vars

ENDPOINT    = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/")
DEPLOYMENT  = os.environ["AZURE_OPENAI_DEPLOYMENT"]
API_VERSION = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
API_KEY     = os.environ.get("AZURE_OPENAI_API_KEY", "").strip()

COMPRESS_EVERY     = 5   # compress history after this many turns (Modes D & E)
WINDOW_SIZE        = 2   # number of prior Q+A pairs to keep (Modes C & E)
SUMMARY_TRIGGER    = int(os.environ.get("SUMMARY_TRIGGER", "600"))  # token threshold for Mode G in-session prune
SUMMARY_DEPLOYMENT = os.environ.get("AZURE_SUMMARY_DEPLOYMENT", "gpt-realtime-mini")

# ── Azure OpenAI Realtime API pricing (USD per 1M tokens) ────────────────────
# Rate card — gpt-realtime / gpt-realtime-mini-2025-12-15
#
#                              gpt-realtime    gpt-realtime-mini
#  Text  Input                 $  4.00 /1M     $  0.60 /1M
#  Text  Input (cached)        $  0.40 /1M     $  0.06 /1M
#  Text  Output                $ 16.00 /1M     $  2.40 /1M
#  Audio Input                 $ 32.00 /1M     $ 10.00 /1M
#  Audio Input (cached)        $  0.40 /1M     $  0.30 /1M
#  Audio Output                $ 64.00 /1M     $ 20.00 /1M
#
# WHY AUDIO PRICING FOR A TEXT DEMO?
# This benchmark sends text messages, but we price INPUT at the AUDIO rate
# ($32/1M instead of $4/1M) because the customer's real application is a
# VOICE agent — callers speak, the Realtime API transcribes speech to audio
# tokens, and audio tokens are 8x more expensive than text tokens.
# Using audio pricing here makes the cost figures directly comparable to
# what the customer will see in production.
#
# WHAT IS PROMPT CACHING?
# Azure OpenAI caches the leading (prefix) portion of a prompt once it has
# been seen before in the same session.  Cached tokens are billed at
# $0.40/1M instead of $32/1M — a 98.75% discount.  The longer and more
# stable the shared prefix (system prompt + early turns), the higher the
# cache hit rate and the lower the effective cost per turn.
# NOTE: The demo sends TEXT to the Realtime API but prices INPUT at the
# AUDIO rate — reflecting real voice applications where customers speak.
#
PRICE_INPUT_TEXT          = float(os.environ.get("PRICE_INPUT_TEXT",          "4.00"))   # $/1M (reference only)
PRICE_INPUT_AUDIO         = float(os.environ.get("PRICE_INPUT_AUDIO",        "32.00"))   # $/1M — used for input cost
PRICE_INPUT_AUDIO_CACHED  = float(os.environ.get("PRICE_INPUT_AUDIO_CACHED",  "0.40"))   # $/1M
PRICE_OUTPUT_TEXT         = float(os.environ.get("PRICE_OUTPUT_TEXT",        "16.00"))   # $/1M
PRICE_OUTPUT_AUDIO        = float(os.environ.get("PRICE_OUTPUT_AUDIO",       "64.00"))   # $/1M


def _calc_cost(
    input_tokens: int,
    input_cached_tokens: int,
    output_text_tokens: int,
    output_audio_tokens: int,
) -> float:
    """Return estimated USD cost for a single set of token counts.
    Input is priced at the AUDIO rate to model a real voice application
    where customers speak rather than type.
    """
    fresh_input = max(0, input_tokens - input_cached_tokens)
    return (
        fresh_input           * PRICE_INPUT_AUDIO        / 1_000_000
        + input_cached_tokens * PRICE_INPUT_AUDIO_CACHED / 1_000_000
        + output_text_tokens  * PRICE_OUTPUT_TEXT        / 1_000_000
        + output_audio_tokens * PRICE_OUTPUT_AUDIO       / 1_000_000
    )

BASE_INSTRUCTIONS = (
    "You are a medical information voice agent for Abbott. "
    "You are helping a patient who just received their first FreeStyle Libre 3 continuous glucose monitor. "
    "Give accurate, concise answers. Remember what was said earlier in the conversation. "
    "Always recommend consulting a healthcare professional for personal medical decisions."
)

console = Console()

# ── 10 synthetic turns — multi-turn follow-up conversation (FreeStyle Libre 3) ─
# Simulates a real patient call: each turn builds on the previous answer,
# referencing prior context. This is the canonical use case for context
# management — the model NEEDS prior turns to answer follow-ups correctly.

SYNTHETIC_TURNS = [
    # Turn 01 — opening question
    ("Hi, I just got my FreeStyle Libre 3 kit in the mail. How do I put the sensor on?",
     "Turn 01"),
    # Turn 02 — reacts to agent explaining placement
    ("OK I placed it on the back of my arm. It says warm-up period — how long do I have to wait?",
     "Turn 02"),
    # Turn 03 — reacts to agent saying 60 minutes
    ("Got it. Can I shower or go swimming while it is warming up?",
     "Turn 03"),
    # Turn 04 — warm-up done, problem noticed
    ("The 60 minutes are up but the number on the app looks a lot higher than my finger-stick meter. Why?",
     "Turn 04"),
    # Turn 05 — reacts to agent explaining calibration lag
    ("So I should keep checking with my meter too for now? How long until I can fully trust the sensor?",
     "Turn 05"),
    # Turn 06 — new issue introduced mid-call
    ("Understood. I also want to set a low glucose alarm. How do I do that in the LibreLink app?",
     "Turn 06"),
    # Turn 07 — follow-up on alarm thresholds
    ("My doctor said to alert below 70 mg/dL. Is that the default or do I need to change it?",
     "Turn 07"),
    # Turn 08 — shifting to data sharing
    ("Great. Can I share my readings and trends directly with my doctor from the app?",
     "Turn 08"),
    # Turn 09 — practical concern
    ("One more thing — I am flying to Europe next week. Will airport security scanners affect the sensor?",
     "Turn 09"),
    # Turn 10 — closing question referencing the whole conversation
    ("This has been really helpful. My 14-year-old son was just diagnosed too. Can he use the same FreeStyle Libre 3 or is there a version for his age?",
     "Turn 10"),
]

# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class TurnStats:
    turn: int
    label: str
    input_audio_tokens: int  = 0   # InputAudio  (0 in text demo; non-zero in voice)
    input_tokens: int        = 0   # InputText   (total input = audio + text)
    input_cached_tokens: int = 0   # InputCached
    output_audio_tokens: int = 0   # OutputAudio
    output_text_tokens: int  = 0   # OutputText
    total_tokens: int        = 0   # TotalTokens
    latency_ms: float        = 0.0
    note: str                = ""  # e.g. "compressed", "window=2"


@dataclass
class ModeResult:
    name: str    # "A" .. "E"
    label: str
    turns: list[TurnStats] = field(default_factory=list)

    @property
    def total_input(self)  -> int:   return sum(t.input_tokens for t in self.turns)
    @property
    def total_cached(self) -> int:   return sum(t.input_cached_tokens for t in self.turns)
    @property
    def total_output(self) -> int:
        return sum(t.output_text_tokens + t.output_audio_tokens for t in self.turns)
    @property
    def total_tokens(self) -> int:   return sum(t.total_tokens for t in self.turns)
    @property
    def cache_rate(self)   -> float:
        return (self.total_cached / self.total_input * 100) if self.total_input else 0.0
    @property
    def total_cost_usd(self) -> float:
        return sum(
            _calc_cost(
                t.input_tokens, t.input_cached_tokens,
                t.output_text_tokens, t.output_audio_tokens,
            )
            for t in self.turns
        )


@dataclass
class TrackedTurn:
    """A single Q+A exchange with server-assigned item IDs (used by Mode G)."""
    user_id:   str   # item_id supplied to conversation.item.create
    asst_id:   str   # item_id from response.done output[0].id
    user_text: str
    asst_text: str


# ── Client factory ────────────────────────────────────────────────────────────

def build_async_client(credential: DefaultAzureCredential) -> AsyncOpenAI:
    """AsyncOpenAI pointed at the Foundry v2 /openai/v1 base URL."""
    base_url = f"{ENDPOINT}/openai/v1"
    if API_KEY:
        return AsyncOpenAI(base_url=base_url, api_key=API_KEY)

    sync_tp = get_bearer_token_provider(credential, "https://ai.azure.com/.default")

    async def _tok() -> str:
        return sync_tp()

    return AsyncOpenAI(base_url=base_url, api_key=_tok)


# ── Shared helpers ────────────────────────────────────────────────────────────

async def _setup_session(conn, extra_instructions: str = "") -> None:
    """
    Configure the realtime session.
    extra_instructions is appended to BASE_INSTRUCTIONS — used by Modes D & E
    to inject a compressed history summary into the system prompt.
    The summary lands at the start of every prompt (prefix), making it
    highly cacheable across subsequent turns.

    HOW session.update WORKS:
    The Realtime API holds a server-side session object for the lifetime of
    the WebSocket connection.  session.update replaces the session fields you
    specify (here: instructions) while leaving all others unchanged.
    Because the instructions string appears at the very start of every
    prompt sent to the model, it forms the 'stable prefix' that Azure OpenAI
    caches — giving the high cache rates you see in the results table.
    """
    instructions = BASE_INSTRUCTIONS
    if extra_instructions:
        instructions += "\n\n" + extra_instructions
    await conn.session.update(session={
        "type": "realtime",
        "instructions": instructions,  # system prompt — cached across all turns
    })


async def _inject_history(conn, history: list[tuple[str, str]]) -> None:
    """
    Inject prior Q+A pairs as conversation items.
    Called by Modes C, D, and E to replay context into a fresh session.
    User content type  : input_text  (input buffer)
    Assistant content  : text        (already-generated output)
    """
    for user_q, asst_a in history:
        await conn.conversation.item.create(item={
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": user_q}],
        })
        await conn.conversation.item.create(item={
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": asst_a}],
        })


async def _do_turn(
    conn,
    user_msg: str,
    turn_num: int,
    label: str,
    note: str = "",
) -> tuple[TurnStats, str]:
    """
    Send one user message and collect token stats from response.done.
    Returns (TurnStats, response_text).
    response_text is captured from audio transcript delta events so it can
    be stored in Python history for subsequent injection.

    REALTIME API TURN FLOW (one turn = two API calls over the same WebSocket):

      1. conversation.item.create  — adds the user's message to the
         server-side conversation buffer.  The model does NOT process it yet.
         In a real voice app this would be audio; here we send input_text.

      2. response.create           — tells the server to run inference now.
         The server sees: [system prompt] + [all prior items] + [new message]
         and streams back the model's reply as a sequence of events.

      3. Event loop — we consume the server-sent events until response.done:
           • response.text.delta / response.output_audio_transcript.delta
             → streamed partial tokens of the model's reply (text or
               audio transcript).  We concatenate them to capture the full
               assistant response for later history injection.
           • response.done → final event; contains usage breakdown:
               input_tokens          — all tokens seen by the model this turn
                 input_token_details.cached_tokens — subset served from cache
               output_token_details.text_tokens  — text output tokens
               output_token_details.audio_tokens — audio output tokens

    WHY DOES INPUT GROW ACROSS TURNS IN MODE A?
    The server keeps every conversation item alive.  Each new response.create
    call therefore includes: system prompt + turn 1 + turn 2 + … + turn N.
    This is why the InputText column grows from 83 → 1,749 tokens over 10 turns.
    """
    stats = TurnStats(turn=turn_num, label=label, note=note)
    t_start = time.perf_counter()

    # Step 1 — push the user's message into the server-side conversation buffer
    await conn.conversation.item.create(item={
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": user_msg}],
    })

    # Step 2 — trigger inference; the model now sees all buffered items
    await conn.response.create()

    response_text = ""
    async for event in conn:
        # Step 3a — stream partial tokens of the model's reply
        if event.type in ("response.text.delta",
                          "response.output_audio_transcript.delta"):
            response_text += event.delta
        elif event.type == "error":
            console.print(f"   [red]⚠[/red] {event.error}")
        # Step 3b — response.done carries the final token usage breakdown
        elif event.type == "response.done":
            stats.latency_ms = (time.perf_counter() - t_start) * 1000
            if event.response.usage:
                u = event.response.usage
                # total input = system prompt + all prior items + new message
                stats.input_tokens = u.input_tokens or 0
                stats.total_tokens = u.total_tokens or 0
                if u.input_token_details:
                    # cached_tokens = tokens served from Azure cache (cheap)
                    stats.input_cached_tokens = u.input_token_details.cached_tokens or 0
                if u.output_token_details:
                    stats.output_text_tokens  = u.output_token_details.text_tokens  or 0
                    stats.output_audio_tokens = u.output_token_details.audio_tokens or 0
            break

    return stats, response_text


async def _do_turn_tracked(
    conn,
    user_msg: str,
    turn_num: int,
    label: str,
    user_item_id: str,
    note: str = "",
) -> tuple[TurnStats, str, str]:
    """
    Like _do_turn but supplies a caller-chosen item ID for the user message
    and returns the server-assigned assistant item ID from response.done.
    Used by Mode G to track items for later deletion.
    """
    stats   = TurnStats(turn=turn_num, label=label, note=note)
    t_start = time.perf_counter()

    await conn.conversation.item.create(item={
        "id": user_item_id,
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": user_msg}],
    })
    await conn.response.create()

    response_text = ""
    asst_item_id  = f"asst_{turn_num:03d}"   # fallback if SDK doesn't expose the ID

    async for event in conn:
        if event.type in ("response.text.delta",
                          "response.output_audio_transcript.delta"):
            response_text += event.delta
        elif event.type == "error":
            console.print(f"   [red]⚠[/red] {event.error}")
        elif event.type == "response.done":
            stats.latency_ms = (time.perf_counter() - t_start) * 1000
            if event.response.usage:
                u = event.response.usage
                stats.input_tokens        = u.input_tokens or 0
                stats.total_tokens        = u.total_tokens or 0
                if u.input_token_details:
                    stats.input_cached_tokens = u.input_token_details.cached_tokens or 0
                if u.output_token_details:
                    stats.output_text_tokens  = u.output_token_details.text_tokens  or 0
                    stats.output_audio_tokens = u.output_token_details.audio_tokens or 0
            try:
                asst_item_id = event.response.output[0].id
            except (AttributeError, IndexError, TypeError):
                pass
            break

    return stats, response_text, asst_item_id


async def _make_summary(
    client: AsyncOpenAI,
    history: list[tuple[str, str]],
) -> str:
    """
    Generate a compact bullet-list summary of Q+A history.

    Tries chat.completions first (works for text models like gpt-4o-mini).
    If the deployment only supports the Realtime WebSocket API (e.g.
    gpt-realtime-mini), falls back to a single-turn Realtime connection.
    Final fallback: extractive Python summary (no model call).
    """
    verbatim = "\n".join(
        f"User: {q}\nAssistant: {a}" for q, a in history
    )
    prompt = (
        "Summarise the following conversation as a compact bullet list. "
        "One bullet per exchange, max 20 words each. "
        "Focus on the key fact or answer only.\n\n" + verbatim
    )

    # ── Attempt 1: standard chat completions ─────────────────────────────────
    try:
        resp = await client.chat.completions.create(
            model=SUMMARY_DEPLOYMENT,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
        )
        summary = resp.choices[0].message.content.strip()
        console.print(
            f"   [dim]◈ Summary via {SUMMARY_DEPLOYMENT} (chat.completions): "
            f"{resp.usage.total_tokens} tokens[/dim]"
        )
        return f"[Compressed — {SUMMARY_DEPLOYMENT}]\n{summary}"
    except Exception:
        pass   # try realtime next

    # ── Attempt 2: single-turn Realtime WebSocket ────────────────────────────
    try:
        summary_text = ""
        async with client.realtime.connect(model=SUMMARY_DEPLOYMENT) as conn:
            await conn.session.update(session={
                "type": "realtime",
                "instructions": "You are a concise summariser. Reply with bullet points only.",
            })
            await conn.conversation.item.create(item={
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": prompt}],
            })
            await conn.response.create()
            tok_used = 0
            async for event in conn:
                if event.type in ("response.text.delta",
                                  "response.output_audio_transcript.delta"):
                    summary_text += event.delta
                elif event.type == "response.done":
                    if event.response.usage:
                        tok_used = event.response.usage.total_tokens or 0
                    break
        console.print(
            f"   [dim]◈ Summary via {SUMMARY_DEPLOYMENT} (realtime): "
            f"{tok_used} tokens[/dim]"
        )
        return f"[Compressed — {SUMMARY_DEPLOYMENT}]\n{summary_text.strip()}"
    except Exception as exc:
        console.print(
            f"   [yellow]⚠ Realtime summarisation also failed ({exc}); "
            f"using extractive fallback[/yellow]"
        )

    # ── Fallback: extractive (no model call) ──────────────────────────────────
    lines = ["[Compressed — extractive fallback]"]
    for user_q, asst_a in history:
        q = user_q[:60].rstrip()
        a = asst_a[:100].split("\n")[0].rstrip()
        lines.append(f"• Q: {q}")
        lines.append(f"  A: {a}")
    return "\n".join(lines)


def _print_mode_header(mode: str, label: str, description: str) -> None:
    console.rule(f"[bold magenta]Mode {mode} · {label}[/bold magenta]")
    console.print(f"  [dim]{description}[/dim]\n")
    console.print(
        f"  [dim]{'#':>3}  {'Label':<8}  "
        f"{'InpAudio':>9}  {'InputText':>9}  {'InpCached':>9}  "
        f"{'OutAudio':>8}  {'OutText':>7}  "
        f"{'TotalTok':>8}  {'CumulTok':>8}  {'ms':>5}  Note[/dim]"
    )


def _print_turn_line(mode: str, stats: TurnStats, cumul: int = 0) -> None:
    note = f"[magenta]{stats.note}[/magenta]" if stats.note else ""
    console.print(
        f"  [dim]{mode}[/dim]"
        f"  [dim]{stats.turn:>2}  {stats.label:<8}[/dim]"
        f"  [dim]{stats.input_audio_tokens:>9,}[/dim]"
        f"  [yellow]{stats.input_tokens:>9,}[/yellow]"
        f"  [dim]{stats.input_cached_tokens:>9,}[/dim]"
        f"  [cyan]{stats.output_audio_tokens:>8,}[/cyan]"
        f"  [green]{stats.output_text_tokens:>7,}[/green]"
        f"  [bold]{stats.total_tokens:>8,}[/bold]"
        f"  [bold cyan]{cumul:>8,}[/bold cyan]"
        f"  [dim]{stats.latency_ms:>5.0f}[/dim]"
        f"  {note}"
    )


# ── Mode A — Full history (baseline) ─────────────────────────────────────────

async def run_mode_A(client: AsyncOpenAI) -> ModeResult:
    """
    Mode A — Full history (baseline)
    ─────────────────────────────────
    Uses a SINGLE persistent WebSocket session for all 10 turns.
    The Realtime API accumulates conversation items server-side, so each
    new turn automatically sees the complete prior exchange.

    HOW IT WORKS — STEP BY STEP:

      1.  client.realtime.connect(model=DEPLOYMENT)
          Opens ONE WebSocket to Azure AI Foundry and keeps it alive for
          the entire 10-turn call.  This mirrors a real voice call where
          the phone line stays open from hello to goodbye.

      2.  _setup_session(conn)
          Sends a session.update event that sets the system prompt
          (BASE_INSTRUCTIONS).  This becomes the stable prefix at the
          head of every prompt from this point onward.

      3.  _do_turn(conn, user_msg, …)  [called 10 times]
          Each call:
            a) Appends the user's message to the server-side item buffer.
            b) Fires response.create — the model processes:
                 [system prompt] + [turn 1 Q+A] + … + [turn N-1 Q+A] + [turn N question]
            c) Collects usage stats from response.done.
          Because no items are ever deleted, the context window grows every
          turn — the defining characteristic of this baseline mode.

    WHAT THE NUMBERS SHOW (from the latest run):
      • Turn  1 input :    83 tokens  (system prompt + first question)
      • Turn 10 input : 1,749 tokens  (system prompt + 9 prior Q+A pairs + question)
      • Σ input       : 11,067 tokens across 10 turns
      • Cache %       : 45.7%  — the stable system-prompt prefix is cached;
                                  early turns enter the cache as they age
      • Total cost    : ~$0.54  (audio pricing)

    PROS:  Perfect memory · High cache rate · Simplest to implement
    CONS:  Highest token accumulation · Latency grows with context length
           · Session fragility (one dropped WebSocket = lost context)
    """
    _print_mode_header(
        "A", "Full history (baseline)",
        "Single session — model sees complete conversation every turn",
    )
    result = ModeResult(name="A", label="Full history")

    # ONE WebSocket connection for the entire call — no reconnects
    async with client.realtime.connect(model=DEPLOYMENT) as conn:
        # Set system prompt once; it becomes the cached stable prefix
        await _setup_session(conn)
        cumul = 0
        for idx, (user_msg, label) in enumerate(SYNTHETIC_TURNS, 1):
            # Each turn appends to the server buffer and fires inference.
            # The server-side item list grows by 2 items per turn
            # (one user message + one assistant response), so the next
            # turn's input = previous input + ~200-600 new tokens.
            stats, _ = await _do_turn(conn, user_msg, idx, label)
            cumul += stats.total_tokens
            result.turns.append(stats)
            _print_turn_line("A", stats, cumul)

    console.print()
    return result


# ── Mode B — Stateless ────────────────────────────────────────────────────────

async def run_mode_B(client: AsyncOpenAI) -> ModeResult:
    """
    Mode B — Stateless (no history)
    ────────────────────────────────
    Uses a SINGLE persistent WebSocket session. After each turn, both the
    user item and the assistant item are deleted via conversation.item.delete
    so the next turn sees only the system prompt and the new question.

    Behaviour:
      • Input tokens stay flat every turn (instructions + current question)
      • Deletion after each turn prevents any history from accumulating
      • Lowest total tokens; model has no memory between turns
      • Ideal for independent Q&A, search, single-shot tasks
      • Live-voice safe: single persistent connection, no reconnects
    """
    _print_mode_header(
        "B", "Stateless (no history)",
        "Persistent session — items deleted after each turn → model sees only current question",
    )
    result = ModeResult(name="B", label="Stateless")
    cumul  = 0

    async with client.realtime.connect(model=DEPLOYMENT) as conn:
        await _setup_session(conn)
        for idx, (user_msg, label) in enumerate(SYNTHETIC_TURNS, 1):
            user_item_id = f"user_{idx:03d}"
            stats, _, asst_item_id = await _do_turn_tracked(
                conn, user_msg, idx, label, user_item_id,
            )
            # Immediately delete this turn's items so the next turn is stateless
            for iid in (user_item_id, asst_item_id):
                try:
                    await conn.conversation.item.delete(item_id=iid)
                except Exception:
                    pass
            cumul += stats.total_tokens
            result.turns.append(stats)
            _print_turn_line("B", stats, cumul)

    console.print()
    return result


# ── Mode C — Sliding window ───────────────────────────────────────────────────

async def run_mode_C(client: AsyncOpenAI) -> ModeResult:
    """
    Mode C — Sliding window (last 2 turns)
    ───────────────────────────────────────
    Uses a SINGLE persistent WebSocket session. After each turn, if more than
    WINDOW_SIZE Q+A pairs are present, the oldest pair is deleted via
    conversation.item.delete, so the model always sees at most the last
    WINDOW_SIZE exchanges.

    Behaviour:
      • Input grows until window fills (turn 3), then stays bounded
      • Stable context (same 2-turn window) → cache hits stabilise
      • Model retains short-term memory for conversational continuity
      • Live-voice safe: single persistent connection, no reconnects
    """
    _print_mode_header(
        "C", f"Sliding window (last {WINDOW_SIZE} turns)",
        f"Persistent session — oldest items deleted to keep last {WINDOW_SIZE} Q+A pairs in context",
    )
    result  = ModeResult(name="C", label="Sliding window")
    history: list[TrackedTurn] = []
    cumul   = 0

    async with client.realtime.connect(model=DEPLOYMENT) as conn:
        await _setup_session(conn)
        for idx, (user_msg, label) in enumerate(SYNTHETIC_TURNS, 1):
            note         = f"win={len(history)}" if history else ""
            user_item_id = f"user_{idx:03d}"
            stats, response_text, asst_item_id = await _do_turn_tracked(
                conn, user_msg, idx, label, user_item_id, note,
            )
            history.append(TrackedTurn(user_item_id, asst_item_id, user_msg, response_text))

            # Prune: delete items beyond the sliding window
            while len(history) > WINDOW_SIZE:
                old = history.pop(0)
                for iid in (old.user_id, old.asst_id):
                    try:
                        await conn.conversation.item.delete(item_id=iid)
                    except Exception:
                        pass

            cumul += stats.total_tokens
            result.turns.append(stats)
            _print_turn_line("C", stats, cumul)

    console.print()
    return result


# ── Mode D — Compression ──────────────────────────────────────────────────────

async def run_mode_D(client: AsyncOpenAI) -> ModeResult:
    """
    Mode D — Compression (every COMPRESS_EVERY turns)
    ───────────────────────────────────────────────────
    Uses a SINGLE persistent WebSocket session. History accumulates until
    COMPRESS_EVERY turns are reached. At that point:
      1. All accumulated Q+A is summarised into a compact bullet list.
      2. The summary is written into the session instructions (prefix → cacheable).
      3. All old conversation items are deleted via conversation.item.delete.
    Post-compression turns accumulate fresh items on top of the summary prefix.

    Behaviour:
      • Turns 1-5: behaves like Mode A (full history)
      • Turn 6: compression fires — old items deleted, summary in instructions
      • Turns 6-10: summary (fixed prefix) + recent turns (growing delta)
      • Input token growth resets after compression; cache warms quickly
      • Live-voice safe: single persistent connection, no reconnects
    """
    _print_mode_header(
        "D", f"Compression (every {COMPRESS_EVERY} turns)",
        f"Persistent session — old items deleted + summary in instructions every {COMPRESS_EVERY} turns",
    )
    result           = ModeResult(name="D", label="Compression")
    history:           list[TrackedTurn] = []
    current_summary:   str               = ""
    cumul            = 0

    async with client.realtime.connect(model=DEPLOYMENT) as conn:
        await _setup_session(conn)

        for idx, (user_msg, label) in enumerate(SYNTHETIC_TURNS, 1):

            # ── Compression trigger ───────────────────────────────────────────
            if idx > 1 and (idx - 1) % COMPRESS_EVERY == 0 and history:
                current_summary = await _make_summary(
                    client, [(t.user_text, t.asst_text) for t in history]
                )
                n_words = len(current_summary.split())
                console.print(
                    f"\n  [bold magenta]◉ Turn {idx}: Compressed {len(history)} turns "
                    f"→ ~{n_words}-word summary injected into instructions[/bold magenta]\n"
                )
                # Promote summary into the session instructions (prefix)
                await conn.session.update(session={
                    "type": "realtime",
                    "instructions": BASE_INSTRUCTIONS + "\n\n" + current_summary,
                })
                # Delete superseded conversation items server-side
                deleted = 0
                for old in history:
                    for iid in (old.user_id, old.asst_id):
                        try:
                            await conn.conversation.item.delete(item_id=iid)
                            deleted += 1
                        except Exception:
                            pass
                console.print(f"   [dim]↳ deleted {deleted} items[/dim]\n")
                history = []

            note         = "post-compress" if current_summary and not history else ""
            user_item_id = f"user_{idx:03d}"
            stats, response_text, asst_item_id = await _do_turn_tracked(
                conn, user_msg, idx, label, user_item_id,
            )
            stats.note = note
            history.append(TrackedTurn(user_item_id, asst_item_id, user_msg, response_text))
            cumul += stats.total_tokens
            result.turns.append(stats)
            _print_turn_line("D", stats, cumul)

    console.print()
    return result


# ── Mode E — Sliding window + Compression ────────────────────────────────────

async def run_mode_E(client: AsyncOpenAI) -> ModeResult:
    """
    Mode E — Sliding window (2) + Compression (every 5 turns)
    ───────────────────────────────────────────────────────────
    Uses a SINGLE persistent WebSocket session. Combines both strategies:
      • At compression time, turns older than the window are summarised and
        the summary is promoted to session instructions (stable prefix →
        maximum cache efficiency); old items are deleted server-side.
      • The last WINDOW_SIZE Q+A pairs are kept as live conversation items
        (short-term memory for conversational continuity).

    Behaviour:
      • Turns 1-5 : history accumulates (like Mode A)
      • Turn 6    : turns 1-3 compressed → summary in instructions,
                    turns 4-5 kept as conversation items, old items deleted
      • Turns 6+  : [summary prefix] + [last 2 turns] + [new question]
      • Tightest input growth of all modes; best cache/token tradeoff
      • Live-voice safe: single persistent connection, no reconnects
    """
    _print_mode_header(
        "E", f"Sliding({WINDOW_SIZE}) + Compress({COMPRESS_EVERY})",
        f"Persistent session — older items deleted, summary in instructions + last {WINDOW_SIZE} turns kept",
    )
    result           = ModeResult(name="E", label="Sliding+Compress")
    history:           list[TrackedTurn] = []
    current_summary:   str               = ""
    cumul            = 0

    async with client.realtime.connect(model=DEPLOYMENT) as conn:
        await _setup_session(conn)

        for idx, (user_msg, label) in enumerate(SYNTHETIC_TURNS, 1):

            # ── Compression trigger: compress items older than the window ─────
            if idx > 1 and (idx - 1) % COMPRESS_EVERY == 0:
                older = history[:-WINDOW_SIZE] if len(history) > WINDOW_SIZE else []
                if older:
                    current_summary = await _make_summary(
                        client, [(t.user_text, t.asst_text) for t in older]
                    )
                    n_words = len(current_summary.split())
                    console.print(
                        f"\n  [bold magenta]◉ Turn {idx}: Compressed {len(older)} old turns "
                        f"→ ~{n_words}-word summary; last {WINDOW_SIZE} turns kept as "
                        f"sliding window[/bold magenta]\n"
                    )
                    # Promote summary into session instructions (prefix)
                    await conn.session.update(session={
                        "type": "realtime",
                        "instructions": BASE_INSTRUCTIONS + "\n\n" + current_summary,
                    })
                    # Delete old items (beyond window) server-side
                    deleted = 0
                    for old in older:
                        for iid in (old.user_id, old.asst_id):
                            try:
                                await conn.conversation.item.delete(item_id=iid)
                                deleted += 1
                            except Exception:
                                pass
                    console.print(
                        f"   [dim]↳ deleted {deleted} items; "
                        f"kept {WINDOW_SIZE} verbatim turns[/dim]\n"
                    )
                    history = list(history[-WINDOW_SIZE:])

            # Build note reflecting what is in context before this turn
            parts = []
            if current_summary:
                parts.append("compressed")
            if history:
                parts.append(f"win={len(history)}")
            note         = "+".join(parts)
            user_item_id = f"user_{idx:03d}"
            stats, response_text, asst_item_id = await _do_turn_tracked(
                conn, user_msg, idx, label, user_item_id,
            )
            stats.note = note
            history.append(TrackedTurn(user_item_id, asst_item_id, user_msg, response_text))
            cumul += stats.total_tokens
            result.turns.append(stats)
            _print_turn_line("E", stats, cumul)

    console.print()
    return result


# ── Mode F — Server-side truncation ──────────────────────────────────────────

async def run_mode_F(client: AsyncOpenAI) -> ModeResult:
    """
    Mode F — Server-side truncation (retention_ratio=0.8)
    ──────────────────────────────────────────────────────
    Single persistent session like Mode A, but configures session.truncation
    so the server automatically drops the oldest conversation items when the
    post-instructions token count exceeds the configured limit, retaining
    80% of the window (dropping 20% extra as headroom).

    Behaviour:
      • Identical to Mode A until the post-instructions window fills
      • On truncation: server drops oldest items + 20% buffer
      • Truncation busts cache near the removal point → short-term dip
      • No Python history management; ideal for long-running sessions
      • NOTE: Azure Foundry may ignore the truncation parameter — if so
               this mode behaves identically to Mode A.
    """
    _print_mode_header(
        "F", "Server truncation (retention=0.8)",
        "Single session — server drops oldest items when post-instructions > 8k tokens",
    )
    result = ModeResult(name="F", label="Srv-truncation")

    async with client.realtime.connect(model=DEPLOYMENT) as conn:
        truncation_applied = False
        try:
            await conn.session.update(session={
                "type": "realtime",
                "instructions": BASE_INSTRUCTIONS,
                "truncation": {
                    "type": "retention_ratio",
                    "retention_ratio": 0.8,
                    "token_limits": {"post_instructions": 8000},
                },
            })
            truncation_applied = True
        except Exception:
            await _setup_session(conn)
            console.print(
                "  [yellow]⚠ truncation param rejected by endpoint — "
                "running without server truncation (same as Mode A)[/yellow]\n"
            )

        if truncation_applied:
            console.print(
                "  [dim]✓ truncation: retention_ratio=0.8  "
                "post_instructions=8,000[/dim]\n"
            )

        cumul = 0
        for idx, (user_msg, label) in enumerate(SYNTHETIC_TURNS, 1):
            stats, _ = await _do_turn(conn, user_msg, idx, label)
            cumul += stats.total_tokens
            result.turns.append(stats)
            _print_turn_line("F", stats, cumul)

    console.print()
    return result


# ── Mode G — In-session delete + summarize (OpenAI cookbook) ─────────────────

async def run_mode_G(client: AsyncOpenAI) -> ModeResult:
    """
    Mode G — In-session delete + summarize (OpenAI cookbook pattern)
    ─────────────────────────────────────────────────────────────────
    Single persistent session. After each turn, checks whether the token
    window (response.done → usage.total_tokens) exceeds SUMMARY_TRIGGER.
    When triggered:
      1. Compresses all turns older than the last WINDOW_SIZE into a summary.
      2. Deletes the old items server-side via conversation.item.delete.
      3. Inserts the summary as a new system message at the current position.
      4. Keeps the most recent WINDOW_SIZE turns verbatim.

    Tracks server-assigned item IDs per turn so deletions are precise.
    The session stays alive — no reconnect overhead, safe for real voice apps
    where dropping the WebSocket mid-call is not an option.

    Behaviour:
      • Turns 1-N : full history accumulates (same as Mode A)
      • On trigger: old items deleted, summary inserted, window kept verbatim
      • SUMMARY_TRIGGER = {SUMMARY_TRIGGER} tokens (env: SUMMARY_TRIGGER)
    """
    _print_mode_header(
        "G", f"In-session delete+summarize (trigger≥{SUMMARY_TRIGGER})",
        f"Persistent session — conversation.item.delete + summary when >{SUMMARY_TRIGGER} tok",
    )
    result        = ModeResult(name="G", label="InSess-delete")
    history:      list[TrackedTurn] = []
    summarising   = False
    summary_count = 0
    cumul         = 0

    async with client.realtime.connect(model=DEPLOYMENT) as conn:
        await _setup_session(conn)

        for idx, (user_msg, label) in enumerate(SYNTHETIC_TURNS, 1):
            user_item_id = f"user_{idx:03d}"
            stats, response_text, asst_item_id = await _do_turn_tracked(
                conn, user_msg, idx, label, user_item_id,
            )
            history.append(
                TrackedTurn(user_item_id, asst_item_id, user_msg, response_text)
            )

            note = ""

            # ── Token-count trigger ───────────────────────────────────────────
            if (stats.total_tokens >= SUMMARY_TRIGGER
                    and len(history) > WINDOW_SIZE
                    and not summarising):
                summarising  = True
                old_turns    = history[:-WINDOW_SIZE]
                recent_turns = history[-WINDOW_SIZE:]

                summary_text = await _make_summary(
                    client, [(t.user_text, t.asst_text) for t in old_turns]
                )
                n_words       = len(summary_text.split())
                summary_count += 1
                summary_id    = f"sum_{summary_count:03d}"

                console.print(
                    f"\n  [bold magenta]◉ Turn {idx}: window ≈{stats.total_tokens} tok "
                    f"≥ {SUMMARY_TRIGGER} — compressing {len(old_turns)} turns "
                    f"→ ~{n_words}-word summary; deleting old items[/bold magenta]\n"
                )

                # Insert summary as a system message in the live conversation
                try:
                    await conn.conversation.item.create(item={
                        "id": summary_id,
                        "type": "message",
                        "role": "system",
                        "content": [{"type": "input_text", "text": summary_text}],
                    })
                except Exception as exc:
                    console.print(f"   [yellow]⚠ summary insert failed: {exc}[/yellow]")

                # Delete superseded items server-side
                deleted = 0
                for old in old_turns:
                    for iid in (old.user_id, old.asst_id):
                        try:
                            await conn.conversation.item.delete(item_id=iid)
                            deleted += 1
                        except Exception:
                            pass
                console.print(
                    f"   [dim]↳ deleted {deleted} items; "
                    f"kept {len(recent_turns)} verbatim turns[/dim]\n"
                )

                history     = list(recent_turns)
                summarising = False
                note        = f"pruned→{len(old_turns)}"

            stats.note = note
            cumul += stats.total_tokens
            result.turns.append(stats)
            _print_turn_line("G", stats, cumul)

    console.print()
    return result


# ── Final comparison table ────────────────────────────────────────────────────

def _print_final_comparison(results: list[ModeResult]) -> None:
    """Side-by-side totals for all modes."""
    console.rule("[bold cyan]Strategy Comparison — All Turns Summary[/bold cyan]")

    table = Table(
        box=box.DOUBLE_EDGE,
        header_style="bold cyan",
        show_lines=True,
        min_width=80,
    )
    table.add_column("Mode",      justify="center", min_width=4,  no_wrap=True, style="bold magenta")
    table.add_column("Strategy",  min_width=20, no_wrap=True)
    table.add_column("↑ Input",   justify="right", min_width=8,  no_wrap=True, style="yellow")
    table.add_column("Cached",    justify="right", min_width=7,  no_wrap=True, style="dim")
    table.add_column("Cache %",   justify="right", min_width=7,  no_wrap=True, style="cyan")
    table.add_column("↓ Output",  justify="right", min_width=8,  no_wrap=True, style="green")
    table.add_column("Σ Total",   justify="right", min_width=8,  no_wrap=True, style="bold")
    table.add_column("Est. Cost", justify="right", min_width=10, no_wrap=True, style="magenta")
    table.add_column("vs Base",   justify="right", min_width=8,  no_wrap=True)

    baseline       = next(r for r in results if r.name == "A").total_tokens
    baseline_cost  = next(r for r in results if r.name == "A").total_cost_usd

    for r in results:
        diff = r.total_tokens - baseline
        if diff == 0:
            diff_str = "[dim]baseline[/dim]"
        elif diff < 0:
            pct = abs(diff) / baseline * 100
            diff_str = f"[bold green]−{abs(diff):,} ({pct:.0f}%↓)[/bold green]"
        else:
            pct = diff / baseline * 100
            diff_str = f"[red]+{diff:,} ({pct:.0f}%↑)[/red]"

        cost_vs_base = baseline_cost - r.total_cost_usd
        if cost_vs_base == 0:
            cost_vs_str = "[dim]baseline[/dim]"
        elif cost_vs_base > 0:
            cost_vs_str = f"[bold green]saves ${cost_vs_base:.4f}[/bold green]"
        else:
            cost_vs_str = f"[yellow]+${abs(cost_vs_base):.4f}[/yellow]"

        table.add_row(
            r.name,
            r.label,
            f"{r.total_input:,}",
            f"{r.total_cached:,}",
            f"{r.cache_rate:.1f}%",
            f"{r.total_output:,}",
            f"{r.total_tokens:,}",
            f"${r.total_cost_usd:.4f}",
            diff_str,
        )

    console.print("\n")
    console.print(table)

    # Per-turn breakdown for each mode
    console.print("\n[bold]Per-turn input token breakdown by mode:[/bold]")
    breakdown = Table(box=box.SIMPLE, header_style="dim", show_lines=False)
    breakdown.add_column("Turn", justify="center", style="dim", min_width=4)
    for r in results:
        breakdown.add_column(f"[magenta]{r.name}[/magenta] ↑In", justify="right", min_width=7)

    for i in range(len(SYNTHETIC_TURNS)):
        row = [str(i + 1)]
        for r in results:
            row.append(f"{r.turns[i].input_tokens:,}")
        breakdown.add_row(*row)

    # Totals row
    totals_row = ["Σ"]
    for r in results:
        totals_row.append(f"[bold]{r.total_input:,}[/bold]")
    breakdown.add_row(*totals_row)

    console.print(breakdown)


# ── Winner declaration ────────────────────────────────────────────────────────

def _declare_winner(results: list[ModeResult]) -> None:
    """
    Score each mode on two dimensions:
      1. Total token rank   (lower tokens → lower rank number → better)
      2. Cache hit rate rank (higher cache% → lower rank number → better)

    Final score = token_rank × 0.60 + cache_rank × 0.40
    Lowest score wins.
    """
    console.rule("[bold cyan]Winner Declaration[/bold cyan]")

    token_ranks = {
        r.name: rank
        for rank, r in enumerate(sorted(results, key=lambda x: x.total_tokens), 1)
    }
    cache_ranks = {
        r.name: rank
        for rank, r in enumerate(
            sorted(results, key=lambda x: x.cache_rate, reverse=True), 1
        )
    }
    scores = {
        r.name: token_ranks[r.name] * 0.6 + cache_ranks[r.name] * 0.4
        for r in results
    }
    sorted_results = sorted(results, key=lambda r: scores[r.name])
    winner = sorted_results[0]

    score_table = Table(
        box=box.ROUNDED,
        header_style="bold",
        show_lines=True,
        min_width=72,
    )
    score_table.add_column("Mode",       justify="center", min_width=4,  style="bold magenta")
    score_table.add_column("Strategy",   min_width=20, no_wrap=True)
    score_table.add_column("Σ Total",    justify="right", min_width=8,  style="yellow")
    score_table.add_column("Cache %",    justify="right", min_width=7,  style="cyan")
    score_table.add_column("Est. Cost",  justify="right", min_width=10, style="magenta")
    score_table.add_column("Tok rank",   justify="center", min_width=8, style="dim")
    score_table.add_column("Cache rank", justify="center", min_width=9, style="dim")
    score_table.add_column("Score",      justify="right", min_width=6,  style="bold")

    for r in sorted_results:
        trophy = "🏆 " if r.name == winner.name else "   "
        score_table.add_row(
            r.name,
            trophy + r.label,
            f"{r.total_tokens:,}",
            f"{r.cache_rate:.1f}%",
            f"${r.total_cost_usd:.4f}",
            f"#{token_ranks[r.name]}",
            f"#{cache_ranks[r.name]}",
            f"{scores[r.name]:.2f}",
        )

    console.print("\n")
    console.print(score_table)

    savings = sorted_results[0].total_tokens
    baseline = next(r for r in results if r.name == "A").total_tokens
    pct_saved = (baseline - savings) / baseline * 100 if baseline else 0
    baseline_cost = next(r for r in results if r.name == "A").total_cost_usd
    cost_delta    = baseline_cost - winner.total_cost_usd
    if cost_delta > 0:
        cost_cmp = f"saves [bold green]${cost_delta:.4f}[/bold green] vs Mode A"
    elif cost_delta < 0:
        cost_cmp = f"[yellow]${abs(cost_delta):.4f} more than Mode A[/yellow]"
    else:
        cost_cmp = "[dim]same as Mode A[/dim]"

    console.print(
        Panel.fit(
            f"[bold green]\U0001f3c6  Winner: Mode {winner.name} \u2014 {winner.label}[/bold green]\n\n"
            f"  [dim]\u03a3 Total tokens  : [bold]{winner.total_tokens:,}[/bold]"
            f"  ({pct_saved:.0f}% fewer than Mode A baseline)[/dim]\n"
            f"  [dim]Cache hit rate  : [bold]{winner.cache_rate:.1f}%[/bold][/dim]\n"
            f"  [dim]Est. cost        : [bold magenta]${winner.total_cost_usd:.4f}[/bold magenta]"
            f"  ({cost_cmp})[/dim]\n"
            f"  [dim]Pricing basis   : in-aud ${PRICE_INPUT_AUDIO}/1M  "
            f"in-aud-cached ${PRICE_INPUT_AUDIO_CACHED}/1M  "
            f"out-txt ${PRICE_OUTPUT_TEXT}/1M  "
            f"out-aud ${PRICE_OUTPUT_AUDIO}/1M[/dim]\n"
            f"  [dim](Input priced at audio rate — models real voice application)[/dim]\n"
            f"  [dim]Scoring formula : token_rank × 0.60 + cache_rank × 0.40[/dim]\n\n"
            f"  [dim italic]Interpretation: this strategy delivers the best balance of[/dim italic]\n"
            f"  [dim italic]low accumulated token cost and high prompt cache reuse.[/dim italic]",
            border_style="green",
            title="[bold green]Result[/bold green]",
        )
    )


# ── Main ──────────────────────────────────────────────────────────────────────

async def main() -> None:
    console.print(Panel.fit(
        "[bold cyan]GPT Realtime — Context Strategy Comparison[/bold cyan]\n"
        "[dim]7 strategies · 10 turns each · Azure AI Foundry v2 + openai 2.x[/dim]",
        border_style="cyan",
    ))

    console.print("\n[bold]Initialising client…[/bold]")
    credential = DefaultAzureCredential()
    client     = build_async_client(credential)
    auth       = "API key" if API_KEY else "DefaultAzureCredential (az login)"

    console.print(f"  [green]✓[/green] Endpoint   : [dim]{ENDPOINT}[/dim]")
    console.print(f"  [green]✓[/green] Deployment : [cyan]{DEPLOYMENT}[/cyan]")
    console.print(f"  [green]✓[/green] Auth       : [dim]{auth}[/dim]")
    console.print(
        f"  [green]✓[/green] Settings   : "
        f"[dim]compress_every={COMPRESS_EVERY}  window_size={WINDOW_SIZE}  "
        f"summary_trigger={SUMMARY_TRIGGER}  turns={len(SYNTHETIC_TURNS)}[/dim]\n"
    )

    results: list[ModeResult] = []
    for runner in (run_mode_A, run_mode_B, run_mode_C, run_mode_D, run_mode_E,
                   run_mode_F, run_mode_G):
        results.append(await runner(client))

    _print_final_comparison(results)
    _declare_winner(results)


if __name__ == "__main__":
    asyncio.run(main())
