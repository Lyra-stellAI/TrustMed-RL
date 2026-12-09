"""Minimal standalone model adapter used by the query-planning CLIs."""

import os
from concurrent.futures import ThreadPoolExecutor, as_completed


class LocalPlannerModel:
    def __init__(self, model_id: str, batch_size: int = 2, device: str = "cuda"):
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoTokenizer,
        )

        self.model_id = model_id
        self.batch_size = batch_size
        self.device = device
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.bfloat16
            )
        except ValueError:
            model = AutoModelForImageTextToText.from_pretrained(
                model_id, torch_dtype=torch.bfloat16
            )
        self.model = model.to(device).eval()

    def chat(self, conversations: list, max_new: int = 1024, desc: str = "") -> list[str]:
        outputs = []
        for start in range(0, len(conversations), self.batch_size):
            chunk = conversations[start : start + self.batch_size]
            prompts = [
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for messages in chunk
            ]
            encoded = self.tokenizer(
                prompts, return_tensors="pt", padding=True
            ).to(self.device)
            with self.torch.no_grad():
                generated = self.model.generate(
                    **encoded, max_new_tokens=max_new, do_sample=False
                )
            outputs.extend(
                self.tokenizer.batch_decode(
                    generated[:, encoded.input_ids.shape[1] :],
                    skip_special_tokens=True,
                )
            )
            if desc:
                print(f"{desc} {start + len(chunk)}/{len(conversations)}", flush=True)
        return outputs


class APIPlannerModel:
    def __init__(self, model_id: str, batch_size: int = 2):
        from openai import OpenAI

        self.model_id = model_id
        self.batch_size = batch_size
        self.client = OpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            base_url=os.environ.get("OPENAI_BASE_URL"),
            max_retries=5,
        )

    def _one(self, messages: list, max_new: int) -> str:
        from openai import BadRequestError

        try:
            response = self.client.chat.completions.create(
                model=self.model_id,
                messages=messages,
                temperature=0,
                max_completion_tokens=max_new,
            )
        except BadRequestError as error:
            if "temperature" not in str(error):
                raise
            # Reasoning-tier models accept only the default temperature.
            response = self.client.chat.completions.create(
                model=self.model_id,
                messages=messages,
                max_completion_tokens=max_new,
            )
        return response.choices[0].message.content or ""

    def chat(self, conversations: list, max_new: int = 1024, desc: str = "") -> list[str]:
        outputs = [None] * len(conversations)
        with ThreadPoolExecutor(max_workers=self.batch_size) as pool:
            pending = {
                pool.submit(self._one, messages, max_new): index
                for index, messages in enumerate(conversations)
            }
            for done, future in enumerate(as_completed(pending), 1):
                outputs[pending[future]] = future.result()
                if desc:
                    print(f"{desc} {done}/{len(conversations)}", flush=True)
        return outputs


def make_planner_model(model_id: str, batch_size: int = 2, backend: str = "local"):
    """Construct the planner adapter without importing another baseline."""

    if backend == "local":
        return LocalPlannerModel(model_id, batch_size)
    if backend == "api":
        return APIPlannerModel(model_id, batch_size)
    raise ValueError(f"unknown backend {backend!r}")
