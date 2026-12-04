import json
from typing import Any
from math import log


def load_chunks(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)



def bm_retriever(k: int) -> list[Any]:
    chunks = load_chunks('./data/processed/index.json')
    documents = [
        "The server starts using the start method.",
        "The database connection is configured here.",
        "The API server handles incoming requests.",
    ]
    query = "How does the server start?"
    results = {}

    """
    get average field length
    get number of term occurances per document
    get field length per document

    IDF[inverse-document frequency] = log(numDoc/numDoc with term)[avoid 0 denom by adding 1 to both nom and denom]

    inverse(
        1 +
            (totalDocCount - f(qi)[frequency(curr index of term)] + 0.5)/
            /f(qi) + 0.5
        )
        *
            f(qi,D)[f(qi of CurrDoc)] * (k1[1.2] + 1)/
            /f(qi,D) + k1 * (1 - b[0.75] + b * (currFieldLen/totalAvgFieldLen))
    """
    query = query.rstrip('?')
    query = query.lower()
    terms = query.split()
    norm_chunks = []
    # terms[-1] = terms[-1].rstrip('?')
    # num_terms = len(terms)
    num_chunks = 0
    for file in chunks:
        num_chunks += len(file)
    idfs = {}

    avg_len = 0
    for chunk in chunks:
        norm_chunks.append(chunk['content'].lower())
        avg_len += len(chunk)
    avg_len = avg_len / num_chunks

    for term in terms:
        total = 0
        for chunk in norm_chunks:
            if chunk.count(term) > 0:
                total += 1
        idfs[term] = total

    i = 0
    for chunk in norm_chunks:
        results[i] = 0
        # print(doc)
        for idf in idfs:
            count = chunk.count(idf)
            # print(idf, count)
            if count != 0:
                value = log((num_chunks + 1) / (idfs[idf] + 1))
                # print(num_chunks, idfs[idf], value)
                result = value * ((count * (2.2)) / (count) + 1.2 * (1 - 0.75 + (0.75 * (len(chunk) / avg_len))))
                # print(result)
                results[i] += result
        i += 1

    filtered = {key: value for key, value in filter(lambda item: item[1] > 0, results.items())}
    sorted_results = {key: value for key, value in sorted(filtered.items(), key=lambda item: item[1], reverse= True)}

    top_k = []
    for curr_k in sorted_results.items():
        top_k.append(chunks[curr_k[0]])
        k -= 1
        if k == 0:
            break

    return top_k


def main() -> None:
    results = bm_retriever(5)

    # print(results)


if __name__ == "__main__":
    main()
