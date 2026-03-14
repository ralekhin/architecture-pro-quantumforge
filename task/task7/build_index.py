import os
import time
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
import shutil

# ===== НАСТРОЙКИ =====
KNOWLEDGE_BASE_DIR = "../task7/knowledge_base_incomplete"       # папка с текстовыми файлами
CHROMA_PERSIST_DIR = "chroma_db"                                # директория для сохранения БД
COLLECTION_NAME = "knowledge_incomplete_collection"
CHUNK_SIZE = 500                                                # размер чанка в символах
CHUNK_OVERLAP = 50                                              # перекрытие между чанками
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
# =====================

def load_documents(kb_dir):
    docs = []
    for filename in os.listdir(kb_dir):
        if filename.endswith(".txt"):
            filepath = os.path.join(kb_dir, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read().strip()
                if text:
                    docs.append((filename, text))
    print(f"Загружено {len(docs)} документов.")
    return docs

def split_documents(docs, chunk_size, chunk_overlap):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    documents = []
    for source, text in docs:
        split_texts = text_splitter.split_text(text)
        for i, chunk_text in enumerate(split_texts):
            doc = Document(
                page_content=chunk_text,
                metadata={"source": source, "chunk_id": i}
            )
            documents.append(doc)
    print(f"Создано {len(documents)} чанков.")
    return documents

class LocalEmbeddings(Embeddings):
    def __init__(self, model_name):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        return self.model.encode(texts, show_progress_bar=False).tolist()

    def embed_query(self, text):
        return self.model.encode([text], show_progress_bar=False).tolist()[0]

def create_chroma_index(documents, persist_dir, collection_name, model_name):
    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)
        print(f"Старая директория {persist_dir} удалена.")

    embeddings = LocalEmbeddings(model_name)
    print("Создание индекса...")
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name
    )
    print(f"Индекс сохранён в {persist_dir}")
    return vectorstore

def test_search(vectorstore, query, k=3):
    results = vectorstore.similarity_search_with_score(query, k=k)
    print("\n=== РЕЗУЛЬТАТЫ ПОИСКА ===")
    print(f"Запрос: {query}\n")
    for i, (doc, score) in enumerate(results):
        print(f"Результат {i+1} (дистанция: {score:.4f})")
        print(f"Источник: {doc.metadata['source']}, чанк {doc.metadata['chunk_id']}")
        print(f"Текст: {doc.page_content[:300]}..." if len(doc.page_content) > 300 else doc.page_content)
        print("-" * 60)

def main():
    start_total = time.time()
    docs = load_documents(KNOWLEDGE_BASE_DIR)
    if not docs:
        print("Нет документов для обработки.")
        return
    documents = split_documents(docs, CHUNK_SIZE, CHUNK_OVERLAP)
    vectorstore = create_chroma_index(
        documents=documents,
        persist_dir=CHROMA_PERSIST_DIR,
        collection_name=COLLECTION_NAME,
        model_name=EMBEDDING_MODEL_NAME
    )
    elapsed = time.time() - start_total
    print(f"\nОбщее время индексации: {elapsed:.2f} секунд.")
    print(f"Количество чанков в индексе: {len(documents)}")
    test_query = "Who is Xarn Velgor?"
    test_search(vectorstore, test_query)
    test_query = "What happened during the Schism Wars?"
    test_search(vectorstore, test_query)

if __name__ == "__main__":
    main()