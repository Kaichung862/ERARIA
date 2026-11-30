import json
import re
from typing import Any, Dict, Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class LocalHuggingFaceLLM:
    """
    WBS 3.1: Local Open-Weight Hugging Face Backbone for ERARIA.
    Configured for Apple Silicon (MPS), CUDA, or CPU execution with
    structured JSON schema enforcement for routing and auditing.
    """

    def __init__(
    self,
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
    max_new_tokens: int = 1200,
):
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens

        if torch.backends.mps.is_available():
            self.device = "mps"
            self.dtype = torch.float16
        elif torch.cuda.is_available():
            self.device = "cuda"
            self.dtype = torch.float16
        else:
            self.device = "cpu"
            self.dtype = torch.float32

        print(f"[ERARIA LLM] Loading {self.model_id} on {self.device} ({self.dtype})...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.model.eval()
        print(f"[ERARIA LLM] {self.model_id} ready.")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_new_tokens: Optional[int] = None,
    ) -> str:
        """Generates a deterministic-leaning response using chat templates."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([prompt_text], return_tensors="pt").to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or self.max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        # Slice off prompt tokens
        generated_ids = output_ids[0][inputs.input_ids.shape[1] :]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        if self.device == "mps":
            torch.mps.empty_cache()
        return text

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        fallback: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Enforces structured JSON output for the LangGraph Intent Router (WBS 3.2)
        and Auditor-Critic Evaluator (WBS 4.1).
        """
        strict_system = (
            f"{system_prompt}\n\n"
            "CRITICAL OUTPUT RULE: Respond with ONLY a single valid JSON object. "
            "Do not include markdown code fences, commentary, or extra text."
        )
        raw = self.generate(strict_system, user_prompt, temperature=0.0, max_new_tokens=600)

        # Strip optional ```json ... ``` wrappers if emitted
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            cleaned = match.group(0)

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            if fallback is not None:
                return fallback
            raise ValueError(f"Model failed to return valid JSON. Raw output:\n{raw}")


