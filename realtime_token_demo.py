"""
GPT Realtime Token Demo
========================
Azure AI Foundry v2 SDK (azure-ai-projects 2.1.0) + openai 2.x Realtime API

Sends synthetic text turns to the deployed gpt-realtime model and displays
the per-turn + cumulative token consumption in a live rich table.

Auth precedence:
  1. AZURE_OPENAI_API_KEY  (set in .env)
  2. DefaultAzureCredential (az login / managed identity)
"""

import asyncio
import os
import time
from dataclasses import dataclass

from dotenv import load_dotenv
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import AsyncOpenAI

# ── Config ────────────────────────────────────────────────────────────────────

load_dotenv(override=True)  # .env takes precedence over system env vars

ENDPOINT   = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/")
DEPLOYMENT = os.environ["AZURE_OPENAI_DEPLOYMENT"]
API_VERSION = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
API_KEY    = os.environ.get("AZURE_OPENAI_API_KEY", "").strip()

console = Console()

# ── Synthetic conversation turns ──────────────────────────────────────────────

SYNTHETIC_TURNS = [
    ("What is the capital of France?",                       "Simple geography"),
    ("List the 7 continents from largest to smallest.",      "List response"),
    ("Explain quantum entanglement in exactly one sentence.","Science, terse"),
    ("Write a haiku about autumn leaves.",                   "Creative writing"),
    ("What is 17% of 520? Show the calculation.",            "Math step-by-step"),
    ("Name three uses of transformer architecture in AI.",   "Technical list"),
]

# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class TurnStats:
    turn: int
    label: str
    user_message: str
    assistant_response: str = ""
    input_tokens: int       = 0
    output_tokens: int      = 0
    total_tokens: int       = 0
    input_text_tokens: int  = 0
    input_cached_tokens: int= 0
    output_text_tokens: int = 0
    output_audio_tokens: int= 0
    latency_ms: float       = 0.0

# ── Client factory ────────────────────────────────────────────────────────────

def build_async_client(credential: DefaultAzureCredential) -> AsyncOpenAI:
    """
    Returns an AsyncOpenAI pointed at the Foundry v2 /openai/v1 base URL.

    Mirrors what AIProjectClient.get_openai_client() does internally:
      - base_url  = {endpoint}/openai/v1
      - api_key   = callable token provider  (scope: https://ai.azure.com/.default)
                    or plain API key if AZURE_OPENAI_API_KEY is set.

    AsyncOpenAI accepts Callable[[], Awaitable[str]] for api_key; the sync
    azure-identity provider is wrapped in a thin async function.

    Realtime WebSocket URL produced:
      wss://{resource}.services.ai.azure.com/openai/v1/realtime?model={deployment}
    """
    base_url = f"{ENDPOINT}/openai/v1"

    if API_KEY:
        return AsyncOpenAI(base_url=base_url, api_key=API_KEY)

    # Azure AI Services (Foundry v2) scope
    sync_token_provider = get_bearer_token_provider(
        credential, "https://ai.azure.com/.default"
    )

    # AsyncOpenAI requires an async callable — wrap the sync provider
    async def _async_token() -> str:
        return sync_token_provider()

    return AsyncOpenAI(base_url=base_url, api_key=_async_token)

# ── Demo ───────────────────────────────────────────────────────────────────────

async def run_demo() -> None:
    console.print(Panel.fit(
        "[bold cyan]GPT Realtime Token Demo[/bold cyan]\n"
        "[dim]Azure AI Foundry v2 SDK  ·  openai 2.x  ·  Realtime WebSocket API[/dim]",
        border_style="cyan",
    ))

    # ── Foundry v2 SDK — AIProjectClient ─────────────────────────────────────
    console.print("\n[bold]① Initialising Azure AI Foundry v2 client (AIProjectClient)…[/bold]")
    credential = DefaultAzureCredential()

    project_client = AIProjectClient(endpoint=ENDPOINT, credential=credential)
    # get_openai_client() returns a configured sync OpenAI client pointing to
    # {endpoint}/openai/v1 — useful for REST/chat completions flows
    sync_oai = project_client.get_openai_client()

    console.print(f"   [green]✓[/green] Foundry base_url : [dim]{sync_oai.base_url}[/dim]")
    console.print(f"   [green]✓[/green] Deployment       : [cyan]{DEPLOYMENT}[/cyan]")
    console.print(f"   [green]✓[/green] API version      : [dim]{API_VERSION}[/dim]")
    auth_method = "API key" if API_KEY else "DefaultAzureCredential (az login)"
    console.print(f"   [green]✓[/green] Auth             : [dim]{auth_method}[/dim]")

    # ── Async Realtime client ─────────────────────────────────────────────────
    console.print("\n[bold]② Opening Realtime WebSocket connection…[/bold]")
    async_client = build_async_client(credential)

    all_stats: list[TurnStats] = []

    async with async_client.beta.realtime.connect(model=DEPLOYMENT) as conn:
        # gpt-4o-realtime defaults to audio+text — the model responds with audio
        # and a simultaneous text transcript (response.output_audio_transcript.delta).
        # We capture the transcript for display and report both text and audio tokens.
        await conn.session.update(session={
            "type": "realtime",
            "instructions": (
                "You are a helpful, concise assistant. "
                "Give accurate but brief answers."
            ),
        })
        console.print("   [green]✓[/green] Session ready (modality: audio + text transcript)\n")

        # ── Conversation loop ─────────────────────────────────────────────────
        for idx, (user_msg, label) in enumerate(SYNTHETIC_TURNS, 1):
            stats = TurnStats(turn=idx, label=label, user_message=user_msg)

            console.rule(f"[bold blue]Turn {idx}[/bold blue]  [dim]{label}[/dim]")
            console.print(Panel(
                f"[bold blue]User:[/bold blue]  {user_msg}",
                border_style="blue", padding=(0, 1),
            ))

            t_start = time.perf_counter()

            # Send user message and request a response
            await conn.conversation.item.create(item={
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": user_msg}],
            })
            await conn.response.create()

            # Stream response events
            response_text = ""
            async for event in conn:
                # Text modality → response.text.delta
                # Audio modality → response.output_audio_transcript.delta (transcript)
                if event.type in ("response.text.delta",
                                  "response.output_audio_transcript.delta"):
                    response_text += event.delta

                elif event.type == "error":
                    console.print(f"   [red]⚠ server error:[/red] {event.error}")

                elif event.type == "response.done":
                    stats.latency_ms = (time.perf_counter() - t_start) * 1000
                    stats.assistant_response = response_text

                    if event.response.usage:
                        u = event.response.usage
                        stats.input_tokens        = u.input_tokens  or 0
                        stats.output_tokens       = u.output_tokens or 0
                        stats.total_tokens        = u.total_tokens  or 0
                        if u.input_token_details:
                            stats.input_text_tokens   = u.input_token_details.text_tokens   or 0
                            stats.input_cached_tokens = u.input_token_details.cached_tokens or 0
                        if u.output_token_details:
                            stats.output_text_tokens  = u.output_token_details.text_tokens  or 0
                            stats.output_audio_tokens = u.output_token_details.audio_tokens or 0
                    break

            # Print assistant reply
            console.print(Panel(
                f"[bold green]Assistant:[/bold green]  {stats.assistant_response}",
                border_style="green", padding=(0, 1),
            ))

            # Inline token line
            console.print(
                f"   [yellow]↑ Input[/yellow] {stats.input_tokens:>5,} tok"
                f"  [dim](text {stats.input_text_tokens:,}  cached {stats.input_cached_tokens:,})[/dim]"
                f"   [green]↓ Output[/green] {stats.output_tokens:>4,} tok"
                f"  [dim](txt {stats.output_text_tokens:,}  aud {stats.output_audio_tokens:,})[/dim]"
                f"   [bold]Σ {stats.total_tokens:,}[/bold]"
                f"   [dim]⏱ {stats.latency_ms:.0f} ms[/dim]\n"
            )

            all_stats.append(stats)

    # ── Summary ───────────────────────────────────────────────────────────────
    _print_summary(all_stats)


def _print_summary(all_stats: list[TurnStats]) -> None:
    table = Table(
        title="[bold]Token Consumption — All Turns[/bold]",
        box=box.ROUNDED,
        header_style="bold cyan",
        show_lines=True,
        min_width=90,
    )
    table.add_column("#",        justify="center", min_width=3,  no_wrap=True, style="dim")
    table.add_column("Label",    min_width=18, no_wrap=True)
    table.add_column("↑ Input",  justify="right",  min_width=7,  no_wrap=True, style="yellow")
    table.add_column("Cached",   justify="right",  min_width=6,  no_wrap=True, style="dim")
    table.add_column("↓ Txt",    justify="right",  min_width=5,  no_wrap=True, style="green")
    table.add_column("↓ Aud",    justify="right",  min_width=5,  no_wrap=True, style="cyan")
    table.add_column("Σ Total",  justify="right",  min_width=7,  no_wrap=True, style="bold")
    table.add_column("⏱ ms",    justify="right",  min_width=5,  no_wrap=True, style="dim")

    total_in = total_out = total_all = 0

    for s in all_stats:
        table.add_row(
            str(s.turn),
            s.label,
            f"{s.input_tokens:,}",
            f"{s.input_cached_tokens:,}",
            f"{s.output_text_tokens:,}",
            f"{s.output_audio_tokens:,}",
            f"{s.total_tokens:,}",
            f"{s.latency_ms:.0f}",
        )
        total_in  += s.input_tokens
        total_out += s.output_tokens
        total_all += s.total_tokens

    table.add_section()
    table.add_row(
        "Σ",
        "[bold]TOTALS[/bold]",
        f"[bold yellow]{total_in:,}[/bold yellow]",
        "",
        "",
        "",
        f"[bold]{total_all:,}[/bold]",
        "",
    )

    console.print("\n")
    console.print(table)
    console.print(f"\n[dim]Endpoint   : {ENDPOINT}[/dim]")
    console.print(f"[dim]Deployment : {DEPLOYMENT}[/dim]")
    console.print(f"[dim]Turns      : {len(all_stats)}   "
                  f"Total tokens : {total_all:,}[/dim]\n")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    asyncio.run(run_demo())
