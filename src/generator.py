from vllm import LLM, SamplingParams
import torch
import json
from typing import Any


def contextualizer(prompt: str, context: list[Any]) -> str:
    source = {
        "file_path": "data/raw/vllm-0.10.1/vllm/model_executor/layers/fused_moe/fused_batched_moe.py",
        "first_character_index": 28001,
        "last_character_index": 30000
    }
    add_info = ""
    index = ""
    with open("data/processed/index.json", "r", encoding="utf-8") as file:
        index = json.load(file)
    for chunk in index:
        if source["file_path"] != chunk["path"]:
            continue
        if source["first_character_index"] != chunk["start_i"]:
            continue
        add_info = chunk["content"]
    context = f"Using this extra data: {add_info},\n Complete the response to this query: {prompt},\n Answer: "
    return context


class MiniVLLM():
    def __init__(self,
                 model_name: str = "Qwen/Qwen3-0.6B",
                 device: str | None = None,
                 dtype: torch.dtype | None = None,
                 trust_remote_code: bool = True) -> LLM:

        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

        dtype = torch.float16 if device in ["cuda", "mps"] else torch.float32

        gpu_use = 0.5
        limiter = {"image": 0, "video": {"count": 0, "allow_embeds": False}}
        model_len = 1900

        self.llm = LLM(
            model_name,
            trust_remote_code=trust_remote_code,
            tokenizer=model_name,
            dtype=dtype,
            gpu_memory_utilization=gpu_use,
            enforce_eager=True,
            enable_mm_embeds=True,
            limit_mm_per_prompt=limiter,
            max_model_len=model_len
            )


def generator() -> str:
    prompt = "What activation formats does the fused batched MoE layer return in vLLM?"
    context = contextualizer(prompt, [])

    mini_llm = MiniVLLM()
    outputs = mini_llm.llm.generate(context)
    for output in outputs:
        # prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")

def main() -> None:
    generator()


if __name__ == "__main__":
    main()
