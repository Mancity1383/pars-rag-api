# Retrieval، ترکیب نتایج و رتبه‌بندی

## retrieval دقیقاً چه می‌کند؟

retrieval سؤال را پاسخ نمی‌دهد؛ از میان chunkهای فعال، مجموعهٔ کوچک و مرتبطی از
evidence را انتخاب می‌کند. کیفیت این مرحله سقف کیفیت پاسخ است: LLM چیزی را که در
context نرسیده نمی‌تواند به‌طور مستند بازیابی کند.

```mermaid
flowchart TD
    Q["پرسش"] --> N["normalize + metadata filters"]
    N --> SQL{"سؤال تحلیلی spreadsheet؟"}
    SQL -->|بله| T["Text-to-SQL / relational result"]
    SQL -->|خیر| X["cross-language + query expansion"]
    X --> V["Vector search"]
    X --> K["Keyword / BM25 search"]
    V --> F["Weighted RRF fusion"]
    K --> F
    F --> R["reranker اجباری"]
    R --> QG["quality penalty + dedup + source cap"]
    QG --> E["neighbor / group / parent expansion"]
    T --> B["strict context budget"]
    E --> B
```

## ۱. نرمال‌سازی و scope

ابتدا query و تنظیمات پروژه خوانده می‌شوند. فقط سندهای completed، enabled و دارای
generation فعال در همان project قابل جست‌وجو هستند. filterها می‌توانند document،
file/source/content type، زبان، tag، section prefix یا تاریخ را محدود کنند.
سازگاری embedding query با signature index قبل از vector search بررسی می‌شود.

## ۲. vector و keyword چرا هر دو؟

- vector برای مفهوم و paraphrase خوب است؛ مثلاً «مهلت خاتمه» و «دورهٔ فسخ».
- keyword برای نام محصول، شماره ماده، کد خطا و عبارت دقیق بهتر است.

ترکیب این دو robustتر از اتکا به یک نوع search است. query دارای identifier ممکن
است وزن keyword بیشتری بگیرد و query مفهومی وزن vector بیشتری. تنظیمات project
می‌توانند وزن‌ها را override کنند و وزن نهایی normalize می‌شود.

## ۳. Weighted RRF

امتیازهای خام دو backend مقیاس یکسانی ندارند. Reciprocal Rank Fusion بر رتبه تکیه
می‌کند:

```text
score(d) = Σ backend_weight / (60 + rank_backend(d) + 1)
```

پس candidateای که در چند لیست رتبهٔ خوب دارد تقویت می‌شود، بدون اینکه cosine و
BM25 را مستقیم با هم مقایسه کنیم.

## ۴. reranker

مدل BGE، query و candidateهای top-N را دقیق‌تر cross-encode می‌کند. این مرحله
همیشه اجرا می‌شود و تنظیم project/playground اجازهٔ خاموش‌کردن آن را ندارد.
برای ایمنی حافظه در subprocess اجرا می‌شود؛ اگر خود مدل crash کند، همان درخواست
با ترتیب retrieval قبلی ادامه می‌یابد و failure در log ثبت می‌شود.

## ۵. quality، dedup و تنوع منبع

خروجی‌های دارای OCR noise، متن بسیار کم یا مقدار عددی نامعتبر penalty می‌گیرند.
duplicate دقیق و near-duplicate با شباهت token/Jaccard حذف می‌شوند؛ سقف پیش‌فرض
هر source چهار chunk است تا یک فایل کل context را اشغال نکند. source priority
اثر محدود دارد و نباید relevance را دور بزند.

## ۶. expansion پس از انتخاب

برای candidateهای برنده ممکن است موارد زیر اضافه شوند:

- همسایهٔ لازم برای ادامهٔ جمله یا بخش؛
- اعضای context group مانند caption و جدول؛
- parent وقتی چند child مرتبط آن پیدا شده‌اند.

expansion همیشه پس از retrieval اصلی و زیر token budget انجام می‌شود؛ chunkهای
گسترشی نباید نتیجهٔ اصلی را بی‌دلیل کنار بزنند.

## fallback و fail-safe

Oracle backend در صورت failure فنی و فعال‌بودن fallback می‌تواند به local search
برگردد. «backend خطا داد» با «هیچ evidence مرتبط نبود» دو حالت متفاوت‌اند و باید
در log/metric جدا دیده شوند. نبود evidence به پاسخ no-context منتهی می‌شود، نه
حدس عمومی مدل.

## تنظیمات نمونه

```dotenv
RETRIEVAL_VECTOR_BACKEND=oracle_exact
RETRIEVAL_KEYWORD_BACKEND=local_bm25
KEYWORD_SCORING_ENGINE=bm25s
RETRIEVAL_DEDUP_ENABLED=true
RETRIEVAL_DEDUP_JACCARD_THRESHOLD=0.7
RETRIEVAL_MAX_CHUNKS_PER_SOURCE=4
RERANKER_CANDIDATE_COUNT=30
```

## فایل‌های کلیدی

- `src/rag/retrieval/index.py`
- `src/rag/retrieval/search_backends.py`
- `src/rag/retrieval/fusion.py`
- `src/rag/retrieval/quality.py`
- `src/rag/retrieval/reranker.py`
- `src/rag/retrieval/expansion.py`

بعدی: [Context، تولید پاسخ و citation](08_CONTEXT_GENERATION_CITATIONS.md)

[بازگشت به فهرست](README.md)
