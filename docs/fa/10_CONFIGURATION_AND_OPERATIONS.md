# تنظیمات، اجرا و عملیات روزمره

راهنمای commandهای نصب و اجرای قدم‌به‌قدم در [SETUP_FA.md](../SETUP_FA.md) است.
این فصل توضیح می‌دهد تنظیمات چگونه مدیریت شوند و هنگام خطا از کجا شروع کنید.

## اصل مهم تنظیمات

`.env.sample` قرارداد قابل انتشار است و `.env` حاوی secret و تنظیم محلی است و
نباید commit شود. منبع نهایی validation و defaultها `src/config/index.py` است.
تغییر embedding/parser/chunking می‌تواند re-ingestion لازم داشته باشد؛ تغییر مدل
chat معمولاً index را عوض نمی‌کند.

## راه‌اندازی پیشنهادی Windows

```powershell
cd "D:\Python\Rag project\six-figure-rag-api"
py -3.12 scripts/bootstrap.py
.\scripts\run.ps1 -Mode check
.\scripts\run.ps1 -Mode api -Reload
```

در terminal جدا worker را اجرا کنید:

```powershell
.\scripts\run.ps1 -Mode worker
```

برای dependencyهای system، مدل‌ها و Paddle CPU از scriptهای پوشهٔ `scripts`
استفاده کنید. راهنمای setup مشخص می‌کند کدام مرحله اختیاری است.

## گروه‌های تنظیمات

| گروه | مثال | اثر |
|---|---|---|
| Database/Queue | Oracle DSN، Redis URL | اتصال و persistence |
| Provider | API key، model، timeout | embedding/chat/enrichment |
| Ingestion | parser strategy، page/resource limits | سرعت و کیفیت ورود |
| Chunking | `CHUNK_*`, `PARENT_*` | اندازه index و retrieval |
| Retrieval | backend، weights، reranker | recall/latency |
| Context | token/image budget | مقدار evidence برای LLM |
| Text-to-SQL | timeout/row/LLM limits | محاسبه و ایمنی |
| Security | CORS، upload/URL limits | سطح حمله |

## health و metrics

- `GET /health`: فقط زنده‌بودن process API، نسخه و uptime؛ این endpoint اتصال
  Oracle، Redis، worker یا provider را تضمین نمی‌کند؛
- `GET /metrics`: metricهای عملیاتی؛
- `.\scripts\run.ps1 -Mode check -StrictCheck`: dependencyها، مدل‌ها و دسترسی
  TCP به Oracle/Redis را جداگانه بررسی می‌کند؛
- status سند: stage فعلی ingestion و failure detail؛
- logها: خطای backend، fallback و timeout را از «نتیجهٔ خالی» جدا می‌کنند.

در production علاوه بر process API باید Oracle، Redis، worker، disk uploads و
provider latency مانیتور شوند.

## ترتیب عیب‌یابی

```mermaid
flowchart TD
    E["خطا"] --> H{"/health سالم؟"}
    H -->|خیر| P["process، port و log شروع API"]
    H -->|بله| S{"سند completed است؟"}
    S -->|خیر| L["setup check + status + ingestion stage + worker log"]
    S -->|بله| R{"retrieval evidence دارد؟"}
    R -->|خیر| I["generation/index/filter/signature"]
    R -->|بله| C["context budget + citation verifier + provider"]
```

## چه زمانی re-ingest لازم است؟

- تغییر embedding model یا dimension؛
- تغییر اساسی parser/OCR و normalization؛
- تغییر chunk size/semantic boundary/parent policy؛
- رفع bugی که محتوای ذخیره‌شده یا metadata را عوض کرده است.

تغییر retrieval weight، reranker یا context budget معمولاً با index موجود قابل
آزمایش است.

## deployment

Docker/Compose مسیر قابل تکرار فراهم می‌کنند، ولی secret واقعی، Oracle آماده،
volume پایدار و healthcheckها باید برای محیط مقصد تنظیم شوند. ابتدا با
`docker compose config` configuration را validate و سپس سرویس‌ها را بالا بیاورید.

## checklist کوتاه عملیات

- `.env` در Git نیست و secret نمونه واقعی ندارد؛
- setup checker بدون error اجرا می‌شود؛
- migration/indexها با embedding فعلی سازگارند؛
- worker و queue دیده می‌شوند؛
- upload و یک chat smoke test موفق است؛
- backup Oracle و uploads تعریف شده است؛
- log/metric حاوی متن حساس کامل نیست.

بعدی: [تست و ارزیابی](11_TESTING_AND_EVALUATION.md)

[بازگشت به فهرست](README.md)
