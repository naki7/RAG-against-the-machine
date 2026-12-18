from vllm import LLM, SamplingParams
import torch
import json
from typing import Any
from utilities import read_json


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
        self.model_len = 1900
        self.max_output_tokens = 64

        self.llm = LLM(
            model_name,
            trust_remote_code=trust_remote_code,
            tokenizer=model_name,
            dtype=dtype,
            gpu_memory_utilization=gpu_use,
            enforce_eager=True,
            enable_mm_embeds=True,
            limit_mm_per_prompt=limiter,
            max_model_len=self.model_len,
            )

        self.tokenizer = self.llm.get_tokenizer()

    def prompt_token_count(self, message: list[Any]):
        token_ids = self.tokenizer.apply_chat_template(
            message,
            tokenize=True,
            add_generation_prompt=True
        )
        return len(token_ids['input_ids'])


def make_message(context: str, prompt: str) -> list[Any]:
    system = {
        "role": "system",
        "content": (
            "Answer using the supplied context. "
            "If it does not contain the answer, say 'Insufficient evidence.' "
            "Give one concise sentence."
        )
    }
    message = {
        "role": "user",
        "content": f"Context:\n{context}\n\nQuestion: {prompt}"
    }

    return [system, message]


def contextualizer(prompt: str, sources: list[Any], llm: MiniVLLM) -> dict[str, str]:
    add_info = ""
    index = ""
    with open("data/processed/index.json", "r", encoding="utf-8") as file:
        index = json.load(file)
    for source in sources:
        for chunk in index:
            if source["file_path"] != chunk["path"]:
                continue
            if source["first_character_index"] != chunk["start_i"]:
                continue
            add_info = f'{add_info}\n{chunk["content"]}'

    model_len = llm.model_len
    max_output_tokens = llm.max_output_tokens
    context_ids = llm.tokenizer.encode(add_info, add_special_tokens=False)

    empty_message = make_message("", "")
    available_len = max(0, model_len - max_output_tokens - llm.prompt_token_count(empty_message))
    kept_ids = context_ids[:available_len]

    while True:
        kept_context = llm.tokenizer.decode(kept_ids, skip_special_tokens=True)
        message = make_message(kept_context, prompt)
        input_tokens = llm.prompt_token_count(message)

        if input_tokens + max_output_tokens <= model_len:
            break
        if not kept_ids:
            raise ValueError("Question and prompt exceed max model tokens")
        kept_ids = kept_ids[:-32]

    return message


def generator(input_path: str, output_path: str) -> list[str]:
    search_results = read_json(input_path)["search_results"]
    messages = []
    results = []

    mini_llm = MiniVLLM()
    for question in search_results:
        message = contextualizer(question["question"], question["retrieved_sources"], mini_llm)
        messages.append(message)
    params = SamplingParams(
        temperature=0,
        max_tokens=64,
        repetition_penalty=1.05,
    )
    outputs = mini_llm.llm.chat(messages[0: 5], params, chat_template_kwargs={"enable_thinking": False})
    for output in outputs:
        answer = output.outputs[0].text.strip()
        print(answer)

    return results


def main() -> None:
    generator("data/output/search_results/UnansweredQuestions/dataset_docs_public.json",
              "data/output/search_results_and_answer/UnansweredQuestions")


if __name__ == "__main__":
    main()
