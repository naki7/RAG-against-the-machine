from typing import Any


def bm_retriever() -> list[Any]:
    documents = [
        "The server starts using the start method.",
        "The database connection is configured here.",
        "The API server handles incoming requests.",
    ]
    query = "How does the server start?"

    return documents


def main() -> None:
    results = bm_retriever()

    print(results)


if __name__ == "__main__":
    main()
