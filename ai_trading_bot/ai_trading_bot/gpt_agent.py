# gpt_agent.py
from gpt4all import GPT4All
import json
import numpy as np

class GPTAgent:
    def __init__(self, model_dir):
        # use exact filenames in your folder
        self.fast = GPT4All("Phi-3-mini-4k-instruct-q4.gguf", model_path=model_dir)
        self.deep = GPT4All("mistral-7b-instruct-v0.2.Q4_K_M.gguf", model_path=model_dir)

    def ask_fast(self, prompt):
        # quick short answer
        with self.fast.chat_session() as s:
            return s.generate(prompt, max_tokens=120)

    def ask_deep(self, prompt):
        with self.deep.chat_session() as s:
            return s.generate(prompt, max_tokens=240)

    def get_signal(self, market_snapshot):
        """
        market_snapshot: dict with features (price, sma, rsi, etc).
        Returns: dict {action: 'buy'|'sell'|'hold', confidence: 0-1, reason: str}
        """
        # convert to JSON-safe types
        snapshot_safe = {
            k: (v.item() if isinstance(v, (np.integer, np.floating)) else v)
            for k, v in market_snapshot.items()
        }

        # short prompt to fast model
        p_fast = (
            f"Short suggestion for this market:\n{json.dumps(snapshot_safe)}\n"
            "Reply in one line: action (buy/sell/hold), confidence 0-1, one short reason."
        )

        # ⚡ generate from fast model
        fast_out = self.ask_fast(p_fast)

        # parse fast_out (robust parsing)
        try:
            # expected like: buy,0.7,price broke resistance
            parts = [p.strip() for p in fast_out.replace("\n", " ").split(",")]
            action = parts[0].lower()
            confidence = float(parts[1])
            reason = ",".join(parts[2:]).strip()
        except Exception:
            # fallback - ask deep
            deep_prompt = (
                f"Analyze market snapshot and give action, confidence (0-1), one-line reason:\n"
                f"{json.dumps(snapshot_safe)}"
            )
            deep_out = self.ask_deep(deep_prompt)
            # naive parse
            parts = [p.strip() for p in deep_out.replace("\n", " ").split(",")]
            action = parts[0].lower() if parts else "hold"
            confidence = float(parts[1]) if len(parts) > 1 else 0.5
            reason = ",".join(parts[2:]).strip() if len(parts) > 2 else deep_out

        # clamp
        if action not in ("buy", "sell", "hold"):
            action = "hold"
        confidence = max(0.0, min(1.0, confidence))

        return {
            "action": action,
            "confidence": confidence,
            "reason": reason,
            "fast_out": fast_out,
        }
