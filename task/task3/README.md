# Векторный индекс базы знаний для RAG-бота

## Модель эмбеддингов
- **Название:** `all-MiniLM-L6-v2`
- **Размерность:** 384
- **Репозиторий:** [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

## База знаний
- **Источник:** 35 текстовых файлов (.txt)
- **Содержание:** персонажи, планеты, технологии, организации и события вселенной "Synth Flux"
- **Язык:** английский

## Процесс индексации
- **Разбиение на чанки:** `RecursiveCharacterTextSplitter` (chunk_size=500, overlap=50)
- **Генерация эмбеддингов:** локальная модель `all-MiniLM-L6-v2` через `sentence-transformers`
- **Векторное хранилище:** ChromaDB (персистентная директория `chroma_db/`)

## Характеристики индекса
- **Количество чанков:** 22489
- **Время индексации:** 73.43 секунд
- **Метод поиска:** косинусное расстояние

## Примеры поиска
- `Who is Xarn Velgor?` → возвращает чанки из файлов Darth_Vader.txt, Anakin_Skywalker.txt
- `What happened during the Schism Wars?` → возвращает чанки из Galactic_Civil_War.txt, Clone_troopers.txt, Clone_Wars.txt

## Использование
```python
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer

class LocalEmbeddings(Embeddings):
    def __init__(self, model_name):
        self.model = SentenceTransformer(model_name)
    def embed_documents(self, texts):
        return self.model.encode(texts).tolist()
    def embed_query(self, text):
        return self.model.encode([text]).tolist()[0]

vectorstore = Chroma(
    persist_directory="task/task3/chroma_db",
    embedding_function=LocalEmbeddings("all-MiniLM-L6-v2"),
    collection_name="knowledge_base_collection"
)
# Поиск
results = vectorstore.similarity_search_with_score("Who is Xarn Velgor?", k=3)