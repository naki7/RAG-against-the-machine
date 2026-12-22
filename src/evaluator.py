from utilities import read_json
from typing import Any


def IoU(found: dict[Any], og: dict[Any]) -> float:
    start_found, end_found = found["first_character_index"], found["last_character_index"]
    start_og, end_og = og["first_character_index"], og["last_character_index"]
    union = max(end_og, end_found) - min(start_og, start_found)
    if union == 0:
        return 0.0
    intersect = max(0, (min(end_og, end_found) - max(start_og, start_found)))
    return float(intersect / union)


def validate_sources(retrieved_sources: list[Any], original: list[Any], k: int) -> int:
    if len(original) < 1:
        return 0
    correct = 0
    for og in original:
        for found in retrieved_sources:
            if found["file_path"] == og["file_path"] and IoU(found, og) >= 0.05:
                correct += 1
                break

    return correct / len(original)


def recall_k(produced: str, original: str) -> list[Any]:
    total_num_questions = len(original)
    total_num_produced = len(produced)
    num_correct = 0
    k_vals = {1: 0, 3: 0, 5: 0, 10: 0}
    k_count = {1: 0, 3: 0, 5: 0, 10: 0}

    for question in original:
        q_id = question["question_id"]
        for prod_q in produced:
            if prod_q["question_id"] == q_id:
                curr_checked = False
                for k in k_vals:
                    k_count[k] += 1
                    accuracy = validate_sources(prod_q["retrieved_sources"][0: k],
                                                question["sources"], k)
                    if accuracy > 0 and curr_checked is False:
                        curr_checked = True
                        k_vals[k] += accuracy
                break

    results = {
        'Student data is valid': True,
        'Total number of questions': total_num_questions,
        'Total number of questions with student sources': total_num_produced,
        'Evaluation Results': '========================================',
        'Questions evaluated': total_num_questions,
        'Recall@1': f'{(k_vals[1] / k_count[1]):.3f} ({((k_vals[1] / k_count[1]) * 100):.1f}%)',
        'Recall@3': f'{(k_vals[3] / k_count[3]):.3f} ({((k_vals[3] / k_count[3]) * 100):.1f}%)',
        'Recall@5': f'{(k_vals[5] / k_count[5]):.3f} ({((k_vals[5] / k_count[5]) * 100):.1f}%)',
        'Recall@10': f'{(k_vals[10] / k_count[10]):.3f} ({((k_vals[10] / k_count[10]) * 100):.1f}%)'
    }
    return results


def main():
    results_path = "data/output/search_results/AnsweredQuestions/dataset_code_public.json"
    results_file = read_json(results_path)
    results = results_file["search_results"]
    dataset_path = "data/datasets/AnsweredQuestions/dataset_code_public.json"
    dataset_file = read_json(dataset_path)
    dataset = dataset_file["rag_questions"]
    recall_k(results, dataset)


main()
