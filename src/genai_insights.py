"""
genai_insights.py

Optional layer that turns the already-computed, rule-based metrics into a
plain-English commentary using Claude. The LLM is explicitly NOT the source
of the BUY/HOLD/SELL decision — it only narrates numbers that were already
computed deterministically in sentiment_engine.py / signal_engine.py. This
keeps the system auditable: the decision doesn't change depending on how the
model feels like phrasing things.

Requires ANTHROPIC_API_KEY to be set. If it isn't, callers should treat this
as optional and skip it gracefully.
"""
from __future__ import annotations

import json
import os


SYSTEM_PROMPT = (
    "You are a markets commentator writing a short, balanced note for a retail "
    "audience. You are given pre-computed metrics (sentiment score, technicals, "
    "a forecast, and a rule-based signal). Summarize them in plain English in "
    "4-6 sentences. Do not invent numbers that are not in the input. Do not "
    "give new advice beyond what the signal already states. Always end with a "
    "one-line reminder that this is educational, not financial advice."
)

SYSTEM_PROMPT_METADATA = (
    "You are a quantitative market analyst. You are given a JSON array summarizing market-regime clusters. "
    "For each cluster, analyze its characteristics (sentiment, returns, volatility) and generate metadata. "
    "You MUST return a pure JSON object (and nothing else) mapping the cluster ID (as a string) to an object with 3 keys: "
    "'name' (a descriptive name like 'Bullish Momentum' or 'Panic Capitulation'), "
    "'confidence' (a percentage or qualitative score of how distinct this cluster is based on its separation from others), and "
    "'implications' (a 1-sentence trading implication, e.g., 'Expect choppy price action, favor mean-reversion strategies.'). "
    "Ensure the output is valid, parsable JSON."
)

def is_configured() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def generate_commentary(metrics: dict) -> str | None:
    """Call Claude to narrate the metrics dict. Returns None if no API key is
    configured or the call fails, so the rest of the pipeline never depends
    on this succeeding."""
    if not is_configured():
        return None

    try:
        import anthropic
    except ImportError:
        print("[warn] anthropic package not installed; skipping GenAI commentary.")
        return None

    try:
        client = anthropic.Anthropic()
        message = client.messages.create(
            model="claude-3-5-sonnet-20240620",
            max_tokens=400,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"Here are the computed metrics as JSON:\n{json.dumps(metrics, indent=2, default=str)}",
                }
            ],
        )
        return "".join(block.text for block in message.content if block.type == "text").strip()
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] GenAI commentary call failed: {exc}")
        return None

def generate_cluster_metadata(summary_df_json: str) -> dict | None:
    """Call Claude to generate structured names and implications for clusters. 
    Returns a dict mapping cluster ID to its metadata."""
    if not is_configured():
        return None

    try:
        import anthropic
    except ImportError:
        print("[warn] anthropic package not installed; skipping GenAI metadata.")
        return None

    try:
        client = anthropic.Anthropic()
        message = client.messages.create(
            model="claude-3-5-sonnet-20240620",
            max_tokens=800,
            system=SYSTEM_PROMPT_METADATA,
            messages=[
                {
                    "role": "user",
                    "content": f"Here is the cluster summary dataframe as JSON:\n{summary_df_json}\n\nReturn strictly JSON.",
                }
            ],
        )
        response_text = "".join(block.text for block in message.content if block.type == "text").strip()
        # Clean up any potential markdown wrapping
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.startswith("```"):
            response_text = response_text[3:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
            
        return json.loads(response_text.strip())
    except Exception as exc:
        print(f"[warn] GenAI cluster metadata call failed: {exc}")
        return None
