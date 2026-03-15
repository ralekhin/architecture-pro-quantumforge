import asyncio
import logging
from functools import partial

from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from sentence_transformers import SentenceTransformer
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
import requests

# ===== НАСТРОЙКИ =====
CHROMA_PERSIST_DIR = "../task3/chroma_db"               # путь к индексу
COLLECTION_NAME = "knowledge_base_collection"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "mistral"                                # tinyllama
TOP_K = 3
TOKEN = "8720157336:AAE6rl1Q7H4nVXtbAABug851bTrD3wwuWR4"
# =====================

# Настройка логирования
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)

class LocalEmbeddings(Embeddings):
    def __init__(self, model_name):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        return self.model.encode(texts, show_progress_bar=False).tolist()

    def embed_query(self, text):
        return self.model.encode([text], show_progress_bar=False).tolist()[0]

logger.info("Loading vector index...")
embeddings = LocalEmbeddings(EMBEDDING_MODEL_NAME)
vectorstore = Chroma(
    persist_directory=CHROMA_PERSIST_DIR,
    embedding_function=embeddings,
    collection_name=COLLECTION_NAME
)
logger.info("Index loaded.")

def query_ollama(prompt):
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 600}
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        response.raise_for_status()
        return response.json()["response"]
    except Exception as e:
        logger.error(f"Ollama error: {e}")
        return None

def build_prompt(question, context_docs):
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
    prompt = f"""You are a helpful assistant. You answer questions based on the provided context. Always reason step by step before giving the final answer. If you don't know the answer, just say "I don't know". Use the examples below as a guide for the style and depth of reasoning.

{few_shot_examples}

Now, here is the context relevant to the user's question:
{context}

Question: {question}

Let's think step by step:"""
    return prompt

def answer_question(question):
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

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Hello! I am a RAG. I can answer questions about our knowledge base.\n"
        "Please ask your question in English."
    )

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Just send me a question, and I'll try to find an answer in the knowledge base.\n"
        "Example: 'Who is Xarn Velgor?'\n"
        "Commands: /start, /help"
    )

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    question = update.message.text.strip()
    if not question:
        await update.message.reply_text("Please send a non-empty message.")
        return

    await update.message.chat.send_action(action="typing")

    loop = asyncio.get_running_loop()
    answer, sources = await loop.run_in_executor(None, partial(answer_question, question))

    response = f"Answer:\n{answer}\n"
    if sources:
        response += f"\nSources: {', '.join(sources)}"
    else:
        response += "\n(No sources found)"

    await update.message.reply_text(response)

async def error_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    logger.error(msg="Exception while handling an update:", exc_info=context.error)
    if update and update.message:
        await update.message.reply_text("An internal error occurred. Please try again later.")

def main():
    application = Application.builder().token(TOKEN).build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    application.add_error_handler(error_handler)

    logger.info("Bot started. Press Ctrl+C to stop.")
    application.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    main()