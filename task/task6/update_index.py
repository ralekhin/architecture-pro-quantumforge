import os
import hashlib
import json
import time
import logging
from datetime import datetime
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

# ===== НАСТРОЙКИ =====
KNOWLEDGE_BASE_DIR = "../task2/knowledge_base"      # папка с документами
CHROMA_PERSIST_DIR = "../task3/chroma_db"           # директория индекса
COLLECTION_NAME = "knowledge_base_collection"
STATE_FILE = "index_state.json"                     # файл состояния
LOG_FILE = "update.log"                             # файл лога
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
# =====================

# Настройка логирования
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger().addHandler(console)

class LocalEmbeddings(Embeddings):
    def __init__(self, model_name):
        self.model = SentenceTransformer(model_name)
    def embed_documents(self, texts):
        return self.model.encode(texts, show_progress_bar=False).tolist()
    def embed_query(self, text):
        return self.model.encode([text], show_progress_bar=False).tolist()[0]

def compute_file_hash(filepath):
    """Вычисляет MD5-хеш содержимого файла."""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def load_state():
    """Загружает словарь {filename: hash} из файла состояния."""
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    return {}

def save_state(state):
    """Сохраняет словарь состояния."""
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)

def split_into_chunks(text, source):
    """Разбивает текст на чанки и возвращает список Document."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = text_splitter.split_text(text)
    docs = []
    for i, chunk in enumerate(chunks):
        docs.append(Document(
            page_content=chunk,
            metadata={"source": source, "chunk_id": i}
        ))
    return docs

def update_index():
    start_time = time.time()
    logging.info("=" * 50)
    logging.info("Starting index update...")

    # 1. Загружаем состояние
    old_state = load_state()
    logging.info(f"Loaded state with {len(old_state)} files.")

    # 2. Сканируем папку и вычисляем хеши
    current_files = {}
    for filename in os.listdir(KNOWLEDGE_BASE_DIR):
        if filename.endswith(".txt"):
            filepath = os.path.join(KNOWLEDGE_BASE_DIR, filename)
            file_hash = compute_file_hash(filepath)
            current_files[filename] = file_hash

    # 3. Определяем изменения
    new_files = [f for f in current_files if f not in old_state]
    changed_files = [f for f in current_files if f in old_state and current_files[f] != old_state[f]]
    deleted_files = [f for f in old_state if f not in current_files]

    logging.info(f"New files: {len(new_files)}")
    logging.info(f"Changed files: {len(changed_files)}")
    logging.info(f"Deleted files: {len(deleted_files)}")

    if not (new_files or changed_files or deleted_files):
        logging.info("No changes detected. Exiting.")
        return

    # 4. Инициализируем векторное хранилище
    embeddings = LocalEmbeddings(EMBEDDING_MODEL_NAME)
    vectorstore = Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )

    # 5. Обрабатываем удалённые файлы
    for filename in deleted_files:
        logging.info(f"Deleting chunks for {filename}")
        vectorstore.delete(where={"source": filename})

    # 6. Обрабатываем новые и изменённые файлы
    files_to_process = new_files + changed_files
    total_chunks = 0
    for filename in files_to_process:
        filepath = os.path.join(KNOWLEDGE_BASE_DIR, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read().strip()
        if not text:
            logging.warning(f"File {filename} is empty, skipping.")
            continue

        # Удаляем старые чанки (если файл был изменён)
        if filename in changed_files:
            logging.info(f"Removing old chunks for changed file {filename}")
            vectorstore.delete(where={"source": filename})

        # Разбиваем на чанки и добавляем
        docs = split_into_chunks(text, filename)
        vectorstore.add_documents(docs)
        total_chunks += len(docs)
        logging.info(f"Added {len(docs)} chunks from {filename}")

    # 7. Сохраняем новое состояние
    save_state(current_files)
    logging.info(f"State updated with {len(current_files)} files.")

    elapsed = time.time() - start_time
    logging.info(f"Update completed in {elapsed:.2f} seconds.")
    logging.info(f"Total chunks added: {total_chunks}")
    logging.info("=" * 50)

if __name__ == "__main__":
    update_index()