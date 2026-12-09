import fire
import argparse
from pathlib import Path
from models import StudentSearchResults
from utilities import read_json, write_json
from indexer import indexer
from retriever import retriever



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
        # arguments = parse_args()
        # chunk_size = arguments.max_chunk_size
        indexer(max_chunk_size)
        print("Ingestion complete! Indices saved under data/processed/")

    def search_dataset(self, dataset_path: str, k: int,
                       save_directory: str) -> None:
        # Now do POST
        dataset = read_json(dataset_path)
        search_results = {"search_results": retriever(dataset, k), "k": k}
        validated_results = StudentSearchResults.model_validate(search_results)
        file_name = f'{save_directory}/{Path(dataset_path).name}'
        write_json(search_results, file_name)
        print(f"Saved student_search_results to {file_name}")


if __name__ == "__main__":
    fire.Fire(RAG)
