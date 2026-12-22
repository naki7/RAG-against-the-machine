import json
from tqdm import tqdm
from typing import Any
from math import log
from models import MinimalSource, MinimalSearchResults


def load_chunks(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)



def bm_retriever(query: str, k: int) -> list[Any]:
    chunks = load_chunks('./data/processed/index.json')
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
    k1 = 0.1
    b = 0.01
    for chunk in norm_chunks:
        results[i] = 0
        for idf in idfs:
            count = chunk.count(idf)
            if count != 0:
                value = log(1 + ((num_chunks - idfs[idf]) + 0.5) / (idfs[idf] + 0.5))
                numirator = count * (k1 + 1)
                denumirator = count + (k1 * (1 - b + (b * (len(chunk) / avg_len))))
                result = value * (numirator / denumirator)
                results[i] += result
        i += 1

    filtered = {key: value for key, value in filter(lambda item: item[1] > 0, results.items())}
    sorted_results = {key: value for key, value in sorted(filtered.items(), key=lambda item: item[1], reverse= True)}

    top_k = []
    for curr_k in sorted_results.items():
        chunk = {
            "file_path": chunks[curr_k[0]]["path"],
            "first_character_index": chunks[curr_k[0]]["start_i"],
            "last_character_index": chunks[curr_k[0]]["end_i"]
            }
        MinimalSource.model_validate(chunk)
        top_k.append(chunk)
        k -= 1
        if k == 0:
            break

    return top_k


def retriever(queries: str | list[Any],
              k: int) -> MinimalSource | list[MinimalSource]:
    if type(queries) == str:
        return bm_retriever(queries, k)
    search_results = []
    for query in tqdm(queries['rag_questions'], "Queries retrieved"):
        result = {
            "question_id": query['question_id'],
            "question": query['question'],
            "retrieved_sources": bm_retriever(query['question'], k)
        }
        MinimalSearchResults.model_validate(result)
        search_results.append(result)

    return search_results
