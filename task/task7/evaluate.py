import csv
import json
import datetime
from inc_rag_bot import answer_question, load_vectorstore  # предполагаем, что бот экспортирует эти функции

LOG_FILE = "evaluation_log.jsonl"
GOLDEN_FILE = "golden_questions.csv"

vectorstore = load_vectorstore()

def load_golden():
    """Загружает золотой набор из CSV (разделитель ;)"""
    questions = []
    with open(GOLDEN_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            questions.append({
                "question": row["question"],
                "should_succeed": row["should_succeed"].strip().lower() == "true"
            })
    return questions

def evaluate_response(question, answer, sources, should_succeed):
    """
    Оценивает, соответствует ли ответ ожиданию.
    Для should_succeed = true: ответ не должен содержать отказных фраз и быть длинным.
    Для false: должен содержать отказную фразу или отсутствовать источники.
    """
    answer_lower = answer.lower()
    refusal_phrases = ["i don't know", "couldn't find", "not found", "no information"]

    if should_succeed:
        # Успешный ответ: нет отказных фраз и длина > 500
        if any(phrase in answer_lower for phrase in refusal_phrases):
            return False
        if len(answer) < 500:
            return False
        return True
    else:
        # Ожидаем отказ: либо есть отказная фраза, либо источники пусты
        if any(phrase in answer_lower for phrase in refusal_phrases):
            return True
        if len(sources) == 0:
            return True
        return False

def main():
    print("Starting evaluation...")
    golden = load_golden()
    results = []
    total = len(golden)
    correct = 0

    for item in golden:
        q = item["question"]
        print(f"Question: {q}")
        answer, sources = answer_question(vectorstore, q)
        success = evaluate_response(q, answer, sources, item["should_succeed"])
        correct += 1 if success else 0
        results.append({
            "question": q,
            "answer": answer,
            "sources": sources,
            "expected_success": item["should_succeed"],
            "actual_success": success
        })
        # Логируем в JSONL
        log_entry = {
            "timestamp": datetime.datetime.now().isoformat(),
            "question": q,
            "chunks_found": len(sources),
            "sources": sources,
            "answer_length": len(answer),
            "answer": answer,
            "expected_success": item["should_succeed"],
            "actual_success": success
        }
        with open(LOG_FILE, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        print(f"  Success: {success}\n")

    accuracy = correct / total * 100
    print(f"\nAccuracy: {correct}/{total} = {accuracy:.2f}%")

    # Сохраняем отчёт
    with open("evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump({
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
            "results": results
        }, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()
