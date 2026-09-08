# راهنمای توسعه‌دهنده

## از کجا شروع کنم؟

1. [نصب صفر تا صد](../SETUP_FA.md) را اجرا کنید.
2. [معماری کل سیستم](01_SYSTEM_ARCHITECTURE.md) را بخوانید.
3. فصل مربوط به تغییری که می‌خواهید بدهید باز کنید.
4. ابتدا تست نزدیک همان بخش، سپس کد و در پایان regression test را تغییر دهید.

## نقشهٔ پوشه‌ها

| مسیر | مسئولیت |
|---|---|
| `src/server.py` | ساخت FastAPI، middleware، health و route registration |
| `src/routes/` | قرارداد HTTP، validation و orchestration سطح API |
| `src/rag/ingestion/` | parser، OCR، normalization، chunk و vectorization |
| `src/rag/retrieval/` | search، fusion، rerank، context و citation |
| `src/services/` | Oracle، Celery، LLM و سرویس‌های application/provider |
| `src/config/` | env parsing، default و validation |
| `tests/` | unit، policy، integration و evaluation tests |
| `scripts/` | setup، checks، benchmark و عملیات تکرارشونده |
| `evaluation/` | dataset/annotation/metrics مقاله |
| `docs/` | مستندات کاربر و معماری |

## جریان تغییر بر اساس نوع feature

```mermaid
flowchart TD
    CH["Change request"] --> API{"API contract عوض می‌شود؟"}
    API -->|بله| RT["route + schema + contract test"]
    API -->|خیر| CORE["core module"]
    RT --> CORE
    CORE --> DATA{"stored representation عوض می‌شود؟"}
    DATA -->|بله| MIG["migration/generation/re-ingestion plan"]
    DATA -->|خیر| TEST["targeted tests"]
    MIG --> TEST
    TEST --> DOC["config/docs/changelog"]
```

## قراردادهای مهمی که نباید شکسته شوند

- route نباید query یا ownership را بدون project scope اجرا کند؛
- ingestion فقط generation کامل را فعال می‌کند؛
- canonical element مرز مشترک همهٔ parserهاست؛
- chunk searchable باید provenance معتبر داشته باشد؛
- generated summary جای original evidence را نمی‌گیرد؛
- retrieval failure با no-result یکی نیست؛
- context budget قبل از provider enforce می‌شود؛
- citation فقط به source موجود در context اشاره می‌کند؛
- SQL فقط پس از plan/policy validation و با bind اجرا می‌شود.

## افزودن parser یا OCR جدید

adapter را پشت interface موجود بسازید و خروجی را به canonical element تبدیل کنید.
resource limit، timeout، language، page provenance و failure fallback را تعریف
کنید. سپس روی fixtureهای digital، scan، table، mixed RTL و malformed تست کنید.
مستقیماً نوع اختصاصی parser را وارد chunker نکنید.

## افزودن retrieval backend

خروجی backend باید شناسهٔ chunk، score/rank، provenance و failure صریح داشته باشد.
scale score خام را به fusion تحمیل نکنید؛ RRF بر rank کار می‌کند. scope generation،
enabled و project را داخل backend و testهای policy بررسی کنید.

## تغییر database

migration/schema update باید forward، idempotent تا حد لازم و قابل مشاهده باشد. index/vector
dimension و Oracle version را صریح کنید. عملیات destructive یا reset خودکار برای
حل mismatch مجاز نیست؛ راه re-index و rollback را مستند کنید.

## کیفیت کد و بررسی قبل از commit

```powershell
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m mypy
.\.venv\Scripts\python.exe -m compileall -q src scripts
.\.venv\Scripts\python.exe -m pytest tests/path/to/affected_tests.py -q
.\.venv\Scripts\python.exe scripts/check_setup.py
.\.venv\Scripts\python.exe scripts/github_readiness.py
```

همهٔ test suite را فقط وقتی dependencyهای integration و زمان کافی دارید اجرا
کنید. فایل generated، upload، model weight، secret و dataset خصوصی را commit نکنید.

## مستندسازی تغییر

اگر env جدید اضافه شد، هم `src/config/index.py` و هم `.env.sample` و فصل مربوط را
به‌روزرسانی کنید. اگر flow عوض شد Mermaid و failure behavior را اصلاح کنید. command
باید copy/paste‌پذیر باشد و dependency اختیاری صریحاً «اختیاری» نامیده شود.

## تعریف Done

- رفتار موفق و شکست مشخص است؛
- تست regression هدفمند پاس شده است؛
- resource/security limits دور زده نشده‌اند؛
- migration یا re-ingestion impact معلوم است؛
- config و مستندات هم‌زمان به‌روز شده‌اند؛
- diff حاوی secret، artifact حجیم یا تغییر نامرتبط نیست.

[بازگشت به فهرست](README.md)
