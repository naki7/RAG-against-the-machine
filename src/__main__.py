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
    def index(self, max_chunk_size: int) -> None:
        indexer(max_chunk_size)
        print("Ingestion complete! Indices saved under data/processed/")

    def search_dataset(self, dataset_path: str, k: int,
                       save_directory: str) -> None:
        dataset = read_json(dataset_path)
        search_results = {"search_results": retriever(dataset, k), "k": k}
        StudentSearchResults.model_validate(search_results)
        file_name = f'{save_directory}/{Path(dataset_path).name}'
        write_json(search_results, file_name)
        print(f"Saved student_search_results to {file_name}")

    # def evaluate_student_search_results()

    def answer_dataset(self, student_search_results_path: str,
                       save_directory: str) -> None:
        student_search_results = read_json(student_search_results_path)
        search_results = student_search_results["search_results"]
        search_k = student_search_results["k"]
        search_answers = {"search_results": generator(search_results), "k": search_k}
        StudentSearchResultsAndAnswer.model_validate(search_answers)
        file_name = f'{save_directory}/{Path(student_search_results_path).name}'
        write_json(search_answers, file_name)
        print(f"Saved student_search_results_and_answer to {file_name}")


if __name__ == "__main__":
    fire.Fire(RAG)
