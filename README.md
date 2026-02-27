# TeamBot – Telegram контекстный ассистент для чатов компании

## Запуск проекта

1. **Создать и активировать venv** (если ещё нет):
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

2. **Установить зависимости**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Заполнить `.env`** (см. `.env.example`):
   - `TELEGRAM_BOT_TOKEN` – токен бота от BotFather.
   - `PROXY_API_KEY` – ключ OpenAI через `proxyapi.ru`.
   - `PROXY_BASE_URL` – `https://openai.api.proxyapi.ru/v1`.
   - `OPENAI_MODEL` – модель для генерации (например `gpt-4o-mini`).
   - `PYNECONE_API_KEY` – ключ Pinecone.
   - `PINECONE_INDEX_NAME` – имя индекса (по умолчанию `teambot`).
   - `EMBEDDING_MODEL` / `OPENAI_EMBEDDING_MODEL` – `text-embedding-3-small`.
   - `EMBEDDING_DIMENSION` – `1536`.

4. **Настроить бота у BotFather**:
   - `Allow Groups` – **ON**.
   - `Group Privacy` – **disabled** (privacy mode off).

5. **Создать/привязать группу обсуждения к каналу и добавить туда бота**:
   - В настройках канала → `Обсуждение` → создать/привязать группу.
   - Открыть эту группу и добавить бота как обычного участника.

6. **Запуск бота**:
   ```bash
   venv\Scripts\python.exe bot.py
   ```

## Поведение бота

- **/start или /listen_start**  
  Включает «режим слушания» в чате. Все новые текстовые сообщения (не команды, не боты) логируются, векторизуются через OpenAI и пишутся в Pinecone через Haystack.

- **/listen_stop или /stop**  
  Останавливает слушание. Бот собирает весь диалог с момента последнего старта, отправляет его в LLM через Haystack и:
  - определяет, был ли это спор / выработка решения / другое;
  - даёт краткое резюме и рекомендации;
  - сохраняет полный диалог как отдельный документ в Pinecone.

- **Ответ по упоминанию `@bot`**  
  Когда бота упоминают в групповом чате с вопросом, он:
  - делает embedding вопроса;
  - пробегается по всей векторной базе Pinecone;
  - строит ответ с отсылками к тому, кто и что говорил раньше, и даёт свою рекомендацию.

## Технические детали

- Фреймворк для Telegram: **PyTelegramBotAPI**.
- RAG и пайплайны: **Haystack 2.x** (`haystack-ai`).
- Векторное хранилище: **Pinecone** (`pinecone-haystack`).
- Эмбеддинги и LLM: **OpenAI через `proxyapi.ru`** (все запросы идут на `PROXY_BASE_URL`).
- Основная логика пайплайнов вынесена в `pipeline.py`, Telegram‑логика в `bot.py`.

