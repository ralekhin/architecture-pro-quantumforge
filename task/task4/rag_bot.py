import requests
from sentence_transformers import SentenceTransformer
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

# ===== НАСТРОЙКИ =====
CHROMA_PERSIST_DIR = "../task3/chroma_db"               # папка с индексом
COLLECTION_NAME = "knowledge_base_collection"           # имя коллекции
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"               # модель эмбеддингов
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "mistral"
#OLLAMA_MODEL = "tinyllama"                              # для тестов
TOP_K = 3                                               # количество чанков в контексте
# =====================

class LocalEmbeddings(Embeddings):
    def __init__(self, model_name):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        return self.model.encode(texts, show_progress_bar=False).tolist()

    def embed_query(self, text):
        return self.model.encode([text], show_progress_bar=False).tolist()[0]

def load_vectorstore():
    """Загружает существующий индекс ChromaDB"""
    print("Loading vector index...")
    embeddings = LocalEmbeddings(EMBEDDING_MODEL_NAME)
    vectorstore = Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )
    print("Index loaded.")
    return vectorstore

def query_ollama(prompt):
    """Отправляет запрос в локальную модель Ollama"""
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_predict": 600
        }
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        response.raise_for_status()
        return response.json()["response"]
    except Exception as e:
        print(f"Error querying Ollama: {e}")
        return None

def build_prompt(question, context_docs):
    """
    Формирует промпт с системными инструкциями, few-shot примерами,
    Chain-of-Thought и контекстом.
    """
    few_shot_examples = """
Example 1:
Question: Who is Xarn Velgor?
Answer: Let's think step by step. First, I need to find information about Xarn Velgor. According to the context, Xarn Velgor was an Aethel knight who was seduced by the Void Current of Synth Flux. After his defeat on Pyrexis, he became a cybernetically enhanced Morathi Warlord and served Overlord Malakor. Therefore, Xarn Velgor is a fallen Aethel knight turned Morathi Warlord.

Example 2:
Question: What is the Void Core?
Answer: Let's think step by step. Looking at the context, the Void Core is a superweapon built by the Stellar Dominion. It can destroy planets using a focused beam of Void energy. Its weakness is a small exhaust port leading to the main reactor. So, the Void Core is a planet-destroying weapon.
"""

    context = "\n\n".join([
        f"Source {i+1} ({doc.metadata.get('source', 'unknown')}):\n{doc.page_content}"
        for i, doc in enumerate(context_docs)
    ])

    prompt = f"""You are a helpful assistant. You answer questions based on the provided context. Always reason step by step before giving the final answer and mark steps with numbers. If you don't know the answer, just say "I don't know". Use the examples below as a guide for the style and depth of reasoning.

{few_shot_examples}

Now, here is the context relevant to the user's question:
{context}

Question: {question}

Let's think step by step:"""
    return prompt

def answer_question(vectorstore, question):
    """Ищет чанки, формирует промпт, вызывает LLM и возвращает ответ + источники"""
    docs_with_scores = vectorstore.similarity_search_with_score(question, k=TOP_K)
    docs = [doc for doc, _ in docs_with_scores]

    if not docs:
        return "I couldn't find any relevant information in the knowledge base.", []

    prompt = build_prompt(question, docs)
    answer = query_ollama(prompt)

    if not answer:
        answer = "Sorry, I encountered an error while generating the answer."

    sources = list(set([doc.metadata.get("source", "unknown") for doc in docs]))
    return answer, sources

def main():
    vectorstore = load_vectorstore()
    print("\n=== RAG Bot with Few-Shot and Chain-of-Thought ===")
    print("Type your question in English, or 'quit' to exit.\n")

    while True:
        question = input("Question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        answer, sources = answer_question(vectorstore, question)
        print("\nAnswer:", answer)
        if sources:
            print("Sources:", ", ".join(sources))
        print()

if __name__ == "__main__":
    main()
