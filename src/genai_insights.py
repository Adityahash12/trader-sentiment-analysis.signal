"""
genai_insights.py

Optional layer that turns the already-computed, rule-based metrics into a
plain-English commentary using a local Hugging Face LLM. The LLM is explicitly NOT the source
of the BUY/HOLD/SELL decision — it only narrates numbers that were already
computed deterministically in sentiment_engine.py / signal_engine.py. This
keeps the system auditable: the decision doesn't change depending on how the
model feels like phrasing things.

Requires `transformers` and `torch` to be installed. If they aren't, callers should treat this
as optional and skip it gracefully. No API keys are required.
"""
from __future__ import annotations

import json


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

# Load the pipeline lazily to avoid loading the model on every import if not used
_pipeline = None

def get_pipeline():
    global _pipeline
    if _pipeline is None:
        try:
            from transformers import pipeline
            import torch
            # Qwen2.5-0.5B-Instruct (~1GB) fits in RAM on a MacBook Air.
            # The 1.5B version gets offloaded to disk and takes 10+ min.
            model_id = "Qwen/Qwen2.5-0.5B-Instruct"
            print(f"[info] Loading local model {model_id} for GenAI insights...")
            _pipeline = pipeline(
                "text-generation",
                model=model_id,
                dtype=torch.float32,
            )
        except ImportError:
            print("[warn] transformers or torch not installed.")
            return None
    return _pipeline

def is_configured() -> bool:
    """Return True only if both transformers and torch are importable."""
    try:
        import transformers  # noqa: F401
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def generate_commentary(metrics: dict) -> str | None:
    """Call a local Hugging Face model to narrate the metrics dict. Returns None if 
    transformers is not installed or the call fails, so the rest of the pipeline never depends
    on this succeeding."""
    if not is_configured():
        print("[warn] transformers package not installed; skipping GenAI commentary.")
        return None

    try:
        pipe = get_pipeline()
        if pipe is None:
            return None
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Here are the computed metrics as JSON:\n{json.dumps(metrics, indent=2, default=str)}"}
        ]
        outputs = pipe(messages, max_new_tokens=400, return_full_text=False, do_sample=False)
        return outputs[0]["generated_text"].strip()
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] GenAI commentary call failed: {exc}")
        return None

def generate_cluster_metadata(summary_df_json: str) -> dict | None:
    """Call a local Hugging Face model to generate structured names and implications for clusters. 
    Returns a dict mapping cluster ID to its metadata."""
    if not is_configured():
        print("[warn] transformers package not installed; skipping GenAI metadata.")
        return None

    try:
        pipe = get_pipeline()
        if pipe is None:
            return None
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_METADATA},
            {"role": "user", "content": f"Here is the cluster summary dataframe as JSON:\n{summary_df_json}\n\nReturn strictly JSON."}
        ]
        outputs = pipe(messages, max_new_tokens=800, return_full_text=False, do_sample=False)
        response_text = outputs[0]["generated_text"].strip()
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
