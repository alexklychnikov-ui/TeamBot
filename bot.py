import logging
import os
import re
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import telebot
from dotenv import load_dotenv
from haystack import Document

from pipeline import answer_question_with_history, index_document, summarize_conversation


load_dotenv()


logger = logging.getLogger("teambot")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

if not TELEGRAM_BOT_TOKEN:
    raise RuntimeError("TELEGRAM_BOT_TOKEN is not set in .env")


bot = telebot.TeleBot(TELEGRAM_BOT_TOKEN)


class ChatSession:
    def __init__(self, chat_id: int) -> None:
        self.chat_id = chat_id
        self.active: bool = False
        self.session_id: Optional[str] = None
        self.started_at: Optional[str] = None
        self.messages: List[Dict] = []

    def start(self) -> None:
        self.active = True
        self.session_id = f"{self.chat_id}-{int(time.time())}"
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.messages.clear()

    def stop(self) -> None:
        self.active = False


sessions: Dict[int, ChatSession] = {}
bot_username: Optional[str] = None


def get_session(chat_id: int) -> ChatSession:
    if chat_id not in sessions:
        sessions[chat_id] = ChatSession(chat_id)
    return sessions[chat_id]


def iso_timestamp_from_unix(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def store_message(message: telebot.types.Message, session: ChatSession) -> None:
    if not message.text:
        return

    author = message.from_user
    if author is None:
        return

    full_name = " ".join(filter(None, [author.first_name, author.last_name]))
    author_name = full_name or (author.username or f"id-{author.id}")

    ts_iso = iso_timestamp_from_unix(message.date)

    session.messages.append(
        {
            "timestamp": ts_iso,
            "user_id": author.id,
            "author_name": author_name,
            "text": message.text,
            "message_id": message.message_id,
        }
    )

    doc = Document(
        content=message.text,
        meta={
            "chat_id": str(message.chat.id),
            "message_id": message.message_id,
            "user_id": author.id,
            "username": author.username,
            "author_name": author_name,
            "timestamp": ts_iso,
            "session_id": session.session_id,
            "type": "message",
        },
    )

    index_document(doc)


def build_conversation_text(session: ChatSession) -> str:
    lines = []
    for item in session.messages:
        lines.append(
            f"[{item['timestamp']}] {item['author_name']} (id={item['user_id']}): {item['text']}"
        )
    return "\n".join(lines)


def summarize_session(session: ChatSession) -> str:
    conversation = build_conversation_text(session)
    if not conversation.strip():
        return "Диалог пустой, резюмировать нечего."

    result = summary_pipeline.run(
        {"prompt_builder": {"conversation": conversation}},
    )
    reply = result["llm"]["replies"][0].text

    summary_doc = Document(
        content=conversation,
        meta={
            "chat_id": str(session.chat_id),
            "session_id": session.session_id,
            "type": "session_dialog",
            "started_at": session.started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    index_document(summary_doc)

    return reply


def is_mention_to_bot(message: telebot.types.Message) -> bool:
    global bot_username
    if not message.text:
        return False
    if not bot_username:
        me = bot.get_me()
        bot_username = me.username or ""
    if not bot_username:
        return False
    pattern = re.compile(rf"@{re.escape(bot_username)}\b", flags=re.IGNORECASE)
    return bool(pattern.search(message.text))


def extract_question_text(message: telebot.types.Message) -> str:
    global bot_username
    text = message.text or ""
    if bot_username:
        text = re.sub(
            rf"@{re.escape(bot_username)}\b",
            "",
            text,
            flags=re.IGNORECASE,
        )
    return text.strip()


@bot.message_handler(commands=["listen_start", "start"])
def handle_listen_start(message: telebot.types.Message) -> None:
    chat_id = message.chat.id
    session = get_session(chat_id)
    if session.active:
        bot.reply_to(message, "Уже слушаю этот чат и пишу контекст в базу.")
        return

    session.start()
    logger.info("Listening started for chat_id=%s session_id=%s", chat_id, session.session_id)
    bot.reply_to(
        message,
        "Ок, начинаю слушать этот чат. Все последующие сообщения до /listen_stop уйдут в Pinecone и в контекст.",
    )


@bot.message_handler(commands=["listen_stop", "stop"])
def handle_listen_stop(message: telebot.types.Message) -> None:
    chat_id = message.chat.id
    session = get_session(chat_id)
    if not session.active:
        bot.reply_to(message, "Сейчас я не веду активное слушание этого чата.")
        return

    logger.info("Listening stopped for chat_id=%s session_id=%s", chat_id, session.session_id)
    session.stop()
    conversation = build_conversation_text(session)
    summary = summarize_conversation(
        conversation=conversation,
        chat_id=session.chat_id,
        session_id=session.session_id or "",
        started_at=session.started_at or "",
        finished_at=datetime.now(timezone.utc).isoformat(),
    )
    bot.reply_to(message, summary)


@bot.message_handler(content_types=["text"])
def handle_text(message: telebot.types.Message) -> None:
    logger.info(
        "Incoming message: chat_id=%s chat_type=%s message_id=%s from=%s is_bot=%s text=%r",
        message.chat.id,
        getattr(message.chat, "type", None),
        getattr(message, "message_id", None),
        getattr(message.from_user, "id", None) if message.from_user else None,
        getattr(message.from_user, "is_bot", None) if message.from_user else None,
        message.text,
    )

    session = get_session(message.chat.id)
    logger.info(
        "Session state before handling: chat_id=%s active=%s session_id=%s",
        session.chat_id,
        session.active,
        session.session_id,
    )

    if is_mention_to_bot(message):
        question = extract_question_text(message)
        logger.info("Mention detected in chat_id=%s: %s", message.chat.id, question)
        try:
            answer = answer_question_with_history(question, message.chat.id)
        except Exception as exc:
            logger.exception("Failed to answer question: %s", exc)
            answer = "Что-то пошло не так при обращении к контексту. Попробуй ещё раз чуть позже."
        bot.reply_to(message, answer)

    if session.active and message.text and not message.text.startswith("/"):
        if message.from_user and not message.from_user.is_bot:
            logger.info(
                "Session is active, storing message chat_id=%s message_id=%s",
                message.chat.id,
                message.message_id,
            )
            store_message(message, session)


def main() -> None:
    logger.info("Starting TeamBot with Pinecone + Haystack + OpenAI (proxyapi.ru)...")
    bot.infinity_polling(timeout=60, long_polling_timeout=60)


if __name__ == "__main__":
    main()

