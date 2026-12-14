from vllm import LLM, SamplingParams
import torch
import json
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer
from typing import Any
from utilities import read_json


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


# class MiniLLM():
#     def __init__(self,
#                  model_name: str = "Qwen/Qwen3-0.6B",
#                  device: str | None = None,
#                  dtype: torch.dtype | None = None,
#                  trust_remote_code: bool = True) -> None:
#         self._model_name = model_name

#         if device is None:
#             if torch.backends.mps.is_available():
#                 device = "mps"
#             elif torch.cuda.is_available():
#                 device = "cuda"
#             else:
#                 device = "cpu"
#         self._device = device

#         if dtype is None:
#             dtype = torch.float16 if self._device in ["cuda", "mps"] else torch.float32
#         self._dtype = dtype

#         self._tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
#             model_name, trust_remote_code=trust_remote_code
#         )
#         if self._tokenizer.pad_token_type_id is None:
#             self._tokenizer.pad_token_type_id = self._tokenizer.eos_token_id

#         self._model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
#             model_name,
#             dtype=self._dtype,
#             device_map="auto" if self._device == "cuda" else None,
#             trust_remote_code=trust_remote_code
#         )
#         self._model.to(self._device)
#         self._model.eval()

#         for param in self._model.parameters():
#             param.requires_grad = False

#     def gen_response(self, prompt: str) -> str:
#         id_tensor = torch.tensor(
#             [self._tokenizer.encode(prompt, add_special_tokens=False)],
#             device=self._device,
#             dtype=torch.long
#         )
#         with torch.no_grad():
#             output = self._model(input_ids=id_tensor)
#         logits = output.logits[0, -1].tolist()
#         float_logits = [float(x) for x in logits]
#         vocab_name = self._tokenizer.vocab_files_names.get('vocab_file', "vocab.json")
#         vocab_path = hf_hub_download(
#             repo_id=self._model_name,
#             filename=vocab_name
#         )
#         with open(vocab_path, "r", encoding="utf-8") as vocab_file:
#             vocab = json.load(vocab_file)
#         # print(type(vocab), len(vocab))
#         tokenized = {
#             token_id: float_logits[token_id] for token_id in vocab.values() if 0 <= token_id < len(vocab)
#         }
#         top_token = max(tokenized, key=lambda token: tokenized[token])
#         # print(top_token)
#         # print(self._tokenizer.decode(top_token, skip_special_tokens=True))
#         return self._tokenizer.decode(top_token, skip_special_tokens=True)


class MiniVLLM():
    def __init__(self,
                 model_name: str = "Qwen/Qwen3-0.6B",
                 device: str | None = None,
                 dtype: torch.dtype | None = None,
                 trust_remote_code: bool = True) -> None:
        self._model_name = model_name

        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        self._device = device

        if dtype is None:
            dtype = torch.float16 if self._device in ["cuda", "mps"] else torch.float32
        self._dtype = dtype

        self._tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=trust_remote_code
        )
        if self._tokenizer.pad_token_type_id is None:
            self._tokenizer.pad_token_type_id = self._tokenizer.eos_token_id

        self._model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=self._dtype,
            device_map="auto" if self._device == "cuda" else None,
            trust_remote_code=trust_remote_code
        )
        self._model.to(self._device)
        self._model.eval()

        for param in self._model.parameters():
            param.requires_grad = False

    def gen_response(self, prompt: str) -> str:
        id_tensor = torch.tensor(
            [self._tokenizer.encode(prompt, add_special_tokens=False)],
            device=self._device,
            dtype=torch.long
        )
        with torch.no_grad():
            output = self._model(input_ids=id_tensor)
        logits = output.logits[0, -1].tolist()
        float_logits = [float(x) for x in logits]
        vocab_name = self._tokenizer.vocab_files_names.get('vocab_file', "vocab.json")
        vocab_path = hf_hub_download(
            repo_id=self._model_name,
            filename=vocab_name
        )
        with open(vocab_path, "r", encoding="utf-8") as vocab_file:
            vocab = json.load(vocab_file)
        # print(type(vocab), len(vocab))
        tokenized = {
            token_id: float_logits[token_id] for token_id in vocab.values() if 0 <= token_id < len(vocab)
        }
        top_token = max(tokenized, key=lambda token: tokenized[token])
        # print(top_token)
        # print(self._tokenizer.decode(top_token, skip_special_tokens=True))
        return self._tokenizer.decode(top_token, skip_special_tokens=True)


def generator() -> str:
    # prompt = "What activation formats does the fused batched MoE layer return in vLLM?"
    # context = contextualizer(prompt, [])

    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is",
    ]
    sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    dtype = torch.float16 if device in ["cuda", "mps"] else torch.float32

    llm = LLM(
        "Qwen/Qwen3-0.6B",
        trust_remote_code=True,
        tokenizer="Qwen/Qwen3-0.6B",
        dtype=dtype,
        gpu_memory_utilization=0.5,
        enforce_eager=True,
        enable_mm_embeds=True,
        limit_mm_per_prompt={"image": 0, "video": {"count": 0, "allow_embeds": False}},
        max_model_len=1900
        )
    outputs = llm.generate(prompts)
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")

    # First LLM Implementation attempt with the small_llm

    # llm = MiniLLM()
    # full_response = ""
    # full_context = context
    # for i in range(0, 20):
    #     response = llm.gen_response(full_context)
    #     full_response += f"{response}"
    #     full_context += f"{context}{full_response}"
    #     print(full_response)

def main() -> None:
    generator()


if __name__ == "__main__":
    main()
