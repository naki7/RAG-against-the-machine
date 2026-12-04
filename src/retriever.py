from typing import Any
from math import log


def bm_retriever() -> list[Any]:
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
    norm_docs = []
    # terms[-1] = terms[-1].rstrip('?')
    # num_terms = len(terms)
    num_docs = len(documents)
    idfs = {}

    avg_len = 0
    for doc in documents:
        norm_docs.append(doc.lower())
        avg_len += len(doc)
    avg_len = avg_len / num_docs

    for term in terms:
        total = 0
        for doc in norm_docs:
            if doc.count(term) > 0:
                total += 1
        idfs[term] = total

    i = 0
    for doc in norm_docs:
        results[i] = 0
        # print(doc)
        for idf in idfs:
            count = doc.count(idf)
            # print(idf, count)
            if count != 0:
                value = log((num_docs + 1) / (idfs[idf] + 1))
                # print(num_docs, idfs[idf], value)
                result = value * ((count * (2.2)) / (count) + 1.2 * (1 - 0.75 + (0.75 * (len(doc) / avg_len))))
                # print(result)
                results[i] += result
        i += 1

    results = {key: value for key, value in filter(lambda item: item[1] > 0, results.items())}
    results = {key: value for key, value in sorted(results.items(), key=lambda item: item[1] > 0)}

    return results


def main() -> None:
    results = bm_retriever()

    print(results)


if __name__ == "__main__":
    main()
