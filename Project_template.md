## **Список задач** 
### [Задание 1. Исследование моделей и инфраструктуры](task/task1.md)
### Задание 2. Подготовка базы знаний
* Предметная область - **Star Wars**
* Папка с 30+ уникальными документами - [папка](task/task2/raw_base)
* Скрипт подмены терминов - [replace.py](task/task2/replace.py)
* Словарь замен - [terms_map.json](task/task2/terms_map.json)
* Финальная база - [папка](task/task2/knowledge_base)
### Задание 3. Создание векторного индекса базы знаний
* Созданный индекс - [chroma_db](task/task3/chroma_db)
* Код, с помощью которого создавался и сохранялся индекс - [build_index.py](task/task3/build_index.py)
* Пример запроса - ![examples.png](task/task3/examples.png)
* README.md - [README.md](task/task3/README.md)
### Задание 4. Реализация RAG-бота с техниками промптинга
* Код бота - [rag_bot.py](task/task4/rag_bot.py)
* Телеграм бот - [telegram_bot.py](task/task4/telegram_bot.py)
* Примеры запросов (успех и "не знаю") - ![examples.png](task/task4/examples.png)
### Задание 5. Запуск и демонстрация работы бота
* "Плохой" файл - [_malicious.txt](task/task2/knowledge_base/_malicious.txt)
* Код бота с безопасностью - [seq_rag_bot.py](task/task5/seq_rag_bot.py)
* Телеграм бот с безопасностью - [seq_telegram_bot.py](task/task5/seq_telegram_bot.py)
* Примеры запросов (успех) - [success.md](task/task5/success.md)
* Примеры "плохих запросов" с разными степенями защиты - [bad.md](task/task5/bad.md)
* Использовались:
  * пост-фильтрация - эффективно удаляет опасные чанки, гарантируя, что они не попадут в промпт. Однако список паттернов нужно регулярно обновлять. Кроме того, можно удалить полезную выдачу. 
  * Pre-prompt guard - добавляет дополнительный уровень безопасности, указывая модель игнорировать инструкции из документов. Но применимость сильно зависит от модели, тесты показывают, что mistal все равно выводит пользователю потенциально чувствительную информацию.
### Задание 6. Автоматическое ежедневное обновление базы знаний
* Диаграмма - [diagram.puml](task/task6/diagram.puml)
* Скрипт - [update_index.py](task/task6/update_index.py)
* Сохраняет состояния файлов в словаре имя файла: хэш - [index_state.json](task/task6/index_state.json)
* Cron предлагается настроить так:
  * будем запускать скрипт каждый день в 6:00 утра
  * crontab -e
  * 0 6 * * * cd <PATHTOPROJECT>/sprint7/task/task6 && python update_index.py >> <PATHTOPROJECT>/sprint7/task/task6/cron.log 2>&1
* Скрипт ведёт два вида логов:
  * update.log – подробный лог операций с временными метками. 
  * cron.log – перенаправленный вывод скрипта (включая возможные ошибки) для мониторинга через cron.
* Пример лога - [update.log](task/task6/update.log)
  * Три запуска (можно ориентировать по Starting index update) 
    * первичный для сохранения состояний файлов
      - Starting index update...
      - Loaded state with 0 files.
      - New files: 36
      - Changed files: 0
      - Deleted files: 0
      - ... 
      - State updated with 36 files.
      - Update completed in 77.68 seconds.
      - Total chunks added: 22490
    * без обновлений
      - Starting index update...
      - Loaded state with 36 files.
      - New files: 0
      - Changed files: 0
      - Deleted files: 0
      - No changes detected. Exiting.
    * после изменения одного файла
      - Starting index update...
      - Loaded state with 36 files.
      - New files: 0
      - Changed files: 1
      - Deleted files: 0
      - Removing old chunks for changed file 0.txt
      - Added 357 chunks from 0.txt
      - State updated with 36 files.
      - Update completed in 8.76 seconds.
      - Total chunks added: 357
### Задание 7. Аналитика покрытия и качества базы знаний
* Accuracy: 11/13 = 84.62% модель пытается ответить хоть что-то, даже если не знает.
* Человекочитаемый лог от evaluate.py - [evaluation_report.json](task/task7/evaluation_report.json)
* Лог от бота - [query_log.jsonl](task/task7/query_log.jsonl)
* Ожидаемые ответы в формате вопрос;true/false - [golden_questions.csv](task/task7/golden_questions.csv)
* Скрипт тестирования - [evaluate.py](task/task7/evaluate.py)
* Диаграмма - [diagram.puml](task/task7/diagram.puml)
* Рекомендации
  * Не использовать fandom wiki как источник данных, она очень плохо размечена и заниматься ее разметкой руками - не хочется.
  * Но общие рекомендации такие:
    * Добавить недостающие документы – если по какой-то теме информация есть, но бот её не находит, проверить разбивку на чанки (возможно, чанки слишком мелкие или крупные). 
    * Улучшить метаданные – добавить теги или категории для лучшей фильтрации. 
    * Повысить качество эмбеддингов – использовать более мощную модель (например, bge-large-en) для лучшего semantic search. 
    * Регулярно обновлять золотой набор по мере расширения базы. 
    * Внедрить мониторинг реальных запросов пользователей (из логов) для выявления частых тем, по которым бот не отвечает, и добавлять соответствующие документы.


