import os
import json
import re
from pathlib import Path

INPUT_DIR = "raw_base"
OUTPUT_DIR = "knowledge_base"
TERMS_MAP_FILE = "terms_map.json"


def load_terms_map():
    with open(TERMS_MAP_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def create_replacements(terms_map):
    """Создаёт список замен с сортировкой по длине (самые длинные сначала)"""
    sorted_terms = sorted(terms_map.items(), key=lambda x: len(x[0]), reverse=True)
    replacements = []
    for original, fake in sorted_terms:
        escaped = re.escape(original)
        pattern = r'' + escaped + r''
        replacements.append((re.compile(pattern, re.IGNORECASE), fake))
    return replacements


def process_files(input_dir, output_dir, replacements):
    Path(output_dir).mkdir(exist_ok=True)

    files_processed = 0
    for filename in os.listdir(input_dir):
        if not filename.endswith(".txt"):
            continue

        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, str(files_processed) + '.txt')

        with open(input_path, "r", encoding="utf-8") as f:
            text = f.read()

        for pattern, fake in replacements:
            text = pattern.sub(fake, text)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text)

        files_processed += 1
        print(f"Обработан: {filename}")

    return files_processed


def main():
    print("Загрузка словаря замен...")
    terms_map = load_terms_map()
    print(f"Загружено {len(terms_map)} терминов для замены")

    print("Подготовка шаблонов замен...")
    replacements = create_replacements(terms_map)

    print(f"Обработка файлов из {INPUT_DIR}...")
    count = process_files(INPUT_DIR, OUTPUT_DIR, replacements)

    print(f"Готово! Обработано {count} файлов. Результат сохранён в {OUTPUT_DIR}")


if __name__ == "__main__":
    main()