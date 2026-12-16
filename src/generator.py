from vllm import LLM, SamplingParams
import torch
import json
from typing import Any
from utilities import read_json


# def contextualizer(prompt: str, sources: list[Any]) -> str:
#     # source = {
#     #     "file_path": "data/raw/vllm-0.10.1/vllm/model_executor/layers/fused_moe/fused_batched_moe.py",
#     #     "first_character_index": 28001,
#     #     "last_character_index": 30000
#     # }
#     add_info = ""
#     index = ""
#     with open("data/processed/index.json", "r", encoding="utf-8") as file:
#         index = json.load(file)
#     for source in sources:
#         for chunk in index:
#             if source["file_path"] != chunk["path"]:
#                 continue
#             if source["first_character_index"] != chunk["start_i"]:
#                 continue
#             add_info = f'{add_info}\n{chunk["content"]}'
#     context = f"Using this extra context: [{add_info}]"
#     return f"{context[0: 1900 - 8 - len(prompt)]}\n\nGive a single sentence answer to this prompt without extra whitespace: {prompt}"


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

        self.vocab = self.llm.get_tokenizer().get_vocab()

    def decode(self, context: list[Any]) -> str:
        decoded_text = ""
        vocab = self.vocab.keys()
        for token in context:
            decoded_text += vocab[token]
        return decoded_text


def contextualizer(prompt: str, sources: list[Any], llm: MiniVLLM) -> dict[str, str]:
    message = {
        "role": "user",
        "content": ""
    }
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
    context_tokens = llm.llm.encode(add_info)
    num_prompt_tokens = len(llm.llm.encode(prompt))
    usable_tokens = 1900 - num_prompt_tokens
    context = llm.decode(context_tokens[0: usable_tokens])
    message["content"] = f"Context:\n{context}\n\nQuestion: {prompt}"

    return message


def generator(input_path: str, output_path: str) -> list[str]:
    # prompt = "What activation formats does the fused batched MoE layer return in vLLM?"
    search_results = read_json(input_path)["search_results"]
    # context = contextualizer(prompt, [])
    contexts = []
    messages = [{
        "role": "system",
        "content": (
            "Answer using the supplied context. "
            "If it does not contain the answer, say 'Insufficient evidence.' "
            "Give one concise sentence."
        ),
    }]
    results = []

    mini_llm = MiniVLLM()
    for question in search_results:
        # context = contextualizer(question["question"], question["retrieved_sources"])
        # contexts.append(context)
        message = contextualizer(question, question["retrieved_sources"], mini_llm)
        messages.append(message)
        # print(context)
    # sampling_params = SamplingParams(
    #     temperature=0.2,
    #     top_p=0.8,
    #     top_k=10,
    #     repetition_penalty=1.05,
    #     detokenize=True,
    #     max_tokens=128
    # )
    # outputs = mini_llm.llm.generate(contexts[0: 5], sampling_params)
    params = SamplingParams(
        temperature=0,
        max_tokens=64,
        repetition_penalty=1.05,
    )
    outputs = mini_llm.llm.chat(messages[0: 5], params)
    # for output in outputs:
    #     prompt = output.prompt
    #     generated_text = output.outputs[0].text
    #     print(f"Prompt:\n{prompt!r}")
    #     print("+" * 60)
    #     print(f"Output:\n{generated_text!r}")
    #     print("-" * 60)
    # answer = outputs[0].outputs[0].text.strip()
    print(outputs)
    # print(outputs[0].outputs[0].text)
    # print(type(outputs[0].outputs[0].text))
    # for output in outputs:
    #     print(type(output))
    #     results.append(output.outputs[0].text)
    # print(results)
    # outputs = mini_llm.llm.generate(context)
    # for output in outputs:
    #     # prompt = output.prompt
    #     generated_text = output.outputs[0].text
    #     print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")

    return results

def main() -> None:
    generator("data/output/search_results/UnansweredQuestions/dataset_docs_public.json",
              "data/output/search_results_and_answer/UnansweredQuestions")


if __name__ == "__main__":
    main()
