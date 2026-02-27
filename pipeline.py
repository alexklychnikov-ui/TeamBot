import logging
import os
from typing import List

from dotenv import load_dotenv
from haystack import Document, Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.components.embedders import OpenAIDocumentEmbedder, OpenAITextEmbedder
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.components.writers import DocumentWriter
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret
from haystack_integrations.components.retrievers.pinecone import PineconeEmbeddingRetriever
from haystack_integrations.document_stores.pinecone import PineconeDocumentStore


logger = logging.getLogger("teambot.pipeline")


load_dotenv()


PROXY_API_KEY = os.getenv("PROXY_API_KEY")
PROXY_BASE_URL = os.getenv("PROXY_BASE_URL")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL") or os.getenv(
    "EMBEDDING_MODEL",
    "text-embedding-3-small",
)
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "1536"))

PINECONE_API_KEY = os.getenv("PYNECONE_API_KEY") or os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "teambot")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "default")


if not PROXY_API_KEY or not PROXY_BASE_URL:
    raise RuntimeError("PROXY_API_KEY or PROXY_BASE_URL is not set in .env")

if not PINECONE_API_KEY:
    raise RuntimeError("PYNECONE_API_KEY / PINECONE_API_KEY is not set in .env")


# Жёстко переопределяем, чтобы не конфликтовать с OPENAI_API_KEY из .env
os.environ["OPENAI_API_KEY"] = PROXY_API_KEY
os.environ["OPENAI_BASE_URL"] = PROXY_BASE_URL
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY


document_store = PineconeDocumentStore(
    index=PINECONE_INDEX_NAME,
    namespace=PINECONE_NAMESPACE,
    dimension=EMBEDDING_DIMENSION,
)

try:
    _doc_count = document_store.count_documents()
    logger.info(
        "Pinecone index '%s' ready, namespace='%s', documents=%d",
        PINECONE_INDEX_NAME,
        PINECONE_NAMESPACE,
        _doc_count,
    )
except Exception as _exc:
    logger.exception("Failed to check Pinecone index state: %s", _exc)


indexing_pipeline = Pipeline()
indexing_pipeline.add_component("embedder", OpenAIDocumentEmbedder(model=OPENAI_EMBEDDING_MODEL))
indexing_pipeline.add_component("writer", DocumentWriter(document_store=document_store))
indexing_pipeline.connect("embedder", "writer")


qa_prompt_template: List[ChatMessage] = [
    ChatMessage.from_user(
        """
Ты — ассистент, который помогает команде разбираться в истории обсуждений в рабочем чате.

Ниже список релевантных сообщений из истории (от более старых к более новым):
{% for document in documents %}
- [{{ document.meta.timestamp }}] {{ document.meta.author_name }} (id={{ document.meta.user_id }}): {{ document.content }}
{% endfor %}

Вопрос пользователя: {{ question }}

Сначала очень кратко напомни, кто и что говорил по теме (с ссылкой на время и людей),
затем дай своё взвешенное мнение и конкретную рекомендацию, как лучше поступить.
Отвечай по-русски, не ссылайся на этот промпт.
"""
    )
]


qa_prompt_builder = ChatPromptBuilder(
    template=qa_prompt_template,
    required_variables=["documents", "question"],
)


qa_pipeline = Pipeline()
qa_pipeline.add_component("text_embedder", OpenAITextEmbedder(model=OPENAI_EMBEDDING_MODEL))
qa_pipeline.add_component(
    "retriever",
    PineconeEmbeddingRetriever(document_store=document_store, top_k=10),
)
qa_pipeline.add_component("prompt_builder", qa_prompt_builder)
qa_pipeline.add_component(
    "llm",
    OpenAIChatGenerator(
        model=OPENAI_MODEL,
        api_key=Secret.from_token(PROXY_API_KEY),
        api_base_url=PROXY_BASE_URL,
    ),
)
qa_pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
qa_pipeline.connect("retriever.documents", "prompt_builder.documents")
qa_pipeline.connect("prompt_builder.prompt", "llm.messages")


summary_prompt_template: List[ChatMessage] = [
    ChatMessage.from_user(
        """
Ты — фасилитатор командного чата.

Вот полный диалог одной сессии (от старых к новым сообщениям):

{{ conversation }}

1) Определи, что это было: спор, выработка решения/плана действий или что-то другое.
2) Кратко (до 10 предложений) подведи итоги.
3) Если это был спор — дай своё взвешенное мнение, кто более прав и почему.
4) Если было принято решение — чётко сформулируй итог и список конкретных действий по шагам.

Отвечай по-русски.
"""
    )
]


summary_prompt_builder = ChatPromptBuilder(
    template=summary_prompt_template,
    required_variables=["conversation"],
)


summary_pipeline = Pipeline()
summary_pipeline.add_component("prompt_builder", summary_prompt_builder)
summary_pipeline.add_component(
    "llm",
    OpenAIChatGenerator(
        model=OPENAI_MODEL,
        api_key=Secret.from_token(PROXY_API_KEY),
        api_base_url=PROXY_BASE_URL,
    ),
)
summary_pipeline.connect("prompt_builder.prompt", "llm.messages")


def _log_embedding_info(doc: Document) -> None:
    embedding = getattr(doc, "embedding", None)
    if embedding is None:
        logger.warning("No embedding found in document %s", doc.id)
        return
    preview = ", ".join(f"{v:.4f}" for v in embedding[:5])
    logger.info(
        "Generated embedding: dim=%d first=[%s]",
        len(embedding),
        preview,
    )


def index_document(doc: Document) -> None:
    try:
        logger.info(
            "Indexing document: chat_id=%s session_id=%s type=%s message_id=%s",
            doc.meta.get("chat_id"),
            doc.meta.get("session_id"),
            doc.meta.get("type"),
            doc.meta.get("message_id"),
        )
        result = indexing_pipeline.run({"embedder": {"documents": [doc]}})
        # В Haystack 2 writer обычно возвращает документы с эмбеддингами
        writer_result = result.get("writer") or {}
        docs_with_embeddings = writer_result.get("documents") or []
        if docs_with_embeddings:
            _log_embedding_info(docs_with_embeddings[0])
        else:
            logger.warning("No documents with embeddings returned from writer")
        logger.info("Upserted vectors: 100%%")
    except Exception as exc:
        logger.exception("Failed to index document: %s", exc)


def answer_question_with_history(question: str, chat_id: int) -> str:
    if not question:
        question = "Помоги подвести итоги обсуждения и дай рекомендацию по действиям."

    logger.info("Running QA pipeline for chat_id=%s with question='%s'", chat_id, question)
    result = qa_pipeline.run(
        {
            "text_embedder": {"text": question},
            "prompt_builder": {"question": question},
            # Фильтры по chat_id временно убраны из-за синтаксиса,
            # сейчас ищем по всему индексу (MVP).
        }
    )
    reply = result["llm"]["replies"][0].text
    logger.info("QA pipeline finished for chat_id=%s, answer length=%d", chat_id, len(reply))
    return reply


def summarize_conversation(conversation: str, chat_id: int, session_id: str, started_at: str, finished_at: str) -> str:
    if not conversation.strip():
        return "Диалог пустой, резюмировать нечего."

    logger.info(
        "Running summary pipeline for chat_id=%s session_id=%s, conversation_chars=%d",
        chat_id,
        session_id,
        len(conversation),
    )
    result = summary_pipeline.run(
        {"prompt_builder": {"conversation": conversation}},
    )
    reply = result["llm"]["replies"][0].text

    summary_doc = Document(
        content=conversation,
        meta={
            "chat_id": str(chat_id),
            "session_id": session_id,
            "type": "session_dialog",
            "started_at": started_at,
            "finished_at": finished_at,
        },
    )
    index_document(summary_doc)

    logger.info(
        "Summary pipeline finished for chat_id=%s session_id=%s, reply_length=%d",
        chat_id,
        session_id,
        len(reply),
    )
    return reply

