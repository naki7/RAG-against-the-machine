import fire
import argparse
from pathlib import Path
from models import StudentSearchResults, StudentSearchResultsAndAnswer
from utilities import read_json, write_json
from indexer import indexer
from retriever import retriever
from generator import generator



def parse_args() -> argparse.Namespace:
    """
    Get command-line args and parse them.
    Also validate minor input values.
    """
    parsed = argparse.ArgumentParser(
        description="Retrieval Augmented Generation system that provides" \
        "multiple individual steps that can be used as one pipeline."
    )

    parsed.add_argument(
        "--max_chunk_size",
        default=2000,
        help="specifies the number of characters that can be used per chunk" \
        "during indexing. This should not be less than 1 nor greater than 2000"
    )

    return parsed.parse_args()



class RAG():
    def index(self, max_chunk_size: int) -> str:
        indexer(max_chunk_size)
        return "Ingestion complete! Indices saved under data/processed/"

    def search(self, query: str, k: int) -> str:
        search_results = retriever(query, k)
        results_return = ""
        for result in search_results:
            results_return += result['file_path']
            results_return += f" [{result['first_character_index']}:"
            results_return += f"{result['last_character_index']}]"
            k -= 1
            if k != 0:
                results_return += '\n'
        return results_return

    def search_dataset(self, dataset_path: str, k: int,
                       save_directory: str) -> str:
        dataset = read_json(dataset_path)
        search_results = {"search_results": retriever(dataset, k), "k": k}
        StudentSearchResults.model_validate(search_results)
        file_name = f'{save_directory}/{Path(dataset_path).name}'
        write_json(search_results, file_name)
        return f"Saved student_search_results to {file_name}"

    def answer(self, query: str, k: int) -> str:
        context = self.search(query, k)
        context = context.split('\n')
        sources = {"question_id": 'q1', "question": query,
                   "retrieved_sources": []}
        for source in context:
            temp = source.split(' ')
            temp_source = {}
            temp_source["file_path"] = temp[0]
            temp = temp[1].strip('[]').split(':')
            temp_source["first_character_index"] = int(temp[0])
            temp_source["last_character_index"] = int(temp[1])
            sources["retrieved_sources"].append(temp_source)

        return generator(sources)

    def answer_dataset(self, student_search_results_path: str,
                       save_directory: str) -> None:
        student_search_results = read_json(student_search_results_path)
        search_results = student_search_results["search_results"]
        search_k = student_search_results["k"]
        search_answers = {"search_results": generator(search_results), "k": search_k}
        StudentSearchResultsAndAnswer.model_validate(search_answers)
        file_name = f'{save_directory}/{Path(student_search_results_path).name}'
        write_json(search_answers, file_name)
        return f"Saved student_search_results_and_answer to {file_name}"

    # def evaluate(student_search_results_path: str, dataset_path: str) -> str:


if __name__ == "__main__":
    fire.Fire(RAG)
