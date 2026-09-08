# تست نرم‌افزار و ارزیابی کیفیت RAG

## دو نوع «درست بودن»

تست نرم‌افزار می‌پرسد آیا کد طبق قرارداد کار می‌کند؛ evaluation می‌پرسد آیا
سیستم جواب مفید و مستند می‌دهد. پاس‌شدن unit test به‌تنهایی به معنی RAG خوب نیست
و امتیاز retrieval خوب هم race condition یا SQL ناامن را کشف نمی‌کند.

```mermaid
flowchart LR
    U["Unit"] --> C["Contract / Policy"]
    C --> I["Integration"]
    I --> S["Smoke / E2E"]
    S --> E["Offline RAG Evaluation"]
    E --> A["Ablation + latency/cost"]
```

## اجرای تست هدفمند

همهٔ تست‌ها را کورکورانه اجرا نکنید؛ برخی Oracle، OCR، GPU، API بیرونی یا dataset
می‌خواهند. ابتدا بخش تغییرکرده را اجرا کنید:

```powershell
.\.venv\Scripts\python.exe -m pytest -m unit -q
.\.venv\Scripts\python.exe -m pytest -m "contract or policy" -q
.\.venv\Scripts\python.exe -m pytest tests/path/to/test_changed_area.py -q
```

markerهای پروژه شامل `unit`, `contract`, `policy`, `integration`, `e2e`, `smoke`,
`oracle`, `llm`, `ocr`, `embedding`, `slow`, `dataset_specific`, `persian`, `eval`,
`gpu` و `external` هستند. گروه‌های پرهزینه فقط با opt-in و dependency آماده اجرا
می‌شوند.

## هرم تست پیشنهادی

- **Unit:** normalization، chunk boundary، budget، RRF، citation checks و SQL policy.
- **Contract/Policy:** schema API، planهای Text-to-SQL و رفتار fail-closed.
- **Integration:** Oracle vector/Text، Redis/Celery، OCR و provider adapter.
- **Smoke:** upload یک فایل کوچک، رسیدن به completed، query و citation.
- **Simulation:** حالت‌های failure، context محدود و ingestion تکراری بدون سرویس کامل.
- **E2E:** جریان واقعی از API تا پاسخ نهایی در محیط کنترل‌شده.

## Smoke test واقعی Spreadsheet و Text-to-SQL

runner زیر دو workbook عمومی ثابت را از مسیر API ingest می‌کند و برای هر فایل
۱۰ سؤال تحلیلی اجرا می‌کند:

```powershell
.\.venv\Scripts\python.exe scripts/smoke_api_spreadsheet_sql.py `
  --timeout 600 `
  --report tmp\spreadsheet_sql_20q_report.json
```

مقدار مرجع هر سؤال مستقل از RAG محاسبه شده است. هر query از نظر مقدار دقیق،
verifier، provenance، scope سند، فقط‌خواندنی‌بودن SQL و ثبت مسیر planner کنترل
می‌شود. آخرین اجرای تأییدشده `188/188` کنترل موفق داشت: سه سؤال deterministic و
۱۷ سؤال LLM fallback. میانگین زمان این دو گروه به‌ترتیب `0.548s` و `12.582s`
بود. این اختلاف یک مشاهدهٔ عملی است و به‌دلیل یکسان‌نبودن queryهای دو گروه، نباید
به‌عنوان A/B علّی گزارش شود.

آزمون گسترش‌یافته یک failure mode مهم را آشکار کرد: deterministic planner می‌توانست
فیلتر groundنشده را حذف و query ناقص را اجرا کند. پس از اضافه‌شدن fail-closed gate
و اصلاح تمایز scalar `MIN/MAX` از ranking، اجرای واقعی هر ۲۰ سؤال صحیح شد.
جزئیات کامل در
[گزارش Spreadsheet Text-to-SQL](../../evaluation/results/spreadsheet_text_to_sql_real_smoke.md)
است.

## evaluation retrieval

برای هر سؤال، source page یا chunk شاهد باید از قبل gold باشد. معیارهای پایه:

- `Recall@k`: آیا حداقل شاهد لازم در top-k پیدا شده؟
- `MRR`: اولین شاهد درست چه رتبه‌ای دارد؟
- page-level evidence recall: آیا صفحهٔ درست بازیابی شده؟
- precision/duplicate rate و تنوع source؛
- latency و compute هر query.

chunk id به‌تنهایی gold پایدار خوبی نیست، چون با تغییر chunker عوض می‌شود؛ document،
page، region/span یا claim-evidence mapping پایدارتر است.

## evaluation پاسخ و citation

- answer correctness؛
- completeness؛
- claim-level citation precision/recall؛
- citation-supported answer accuracy؛
- unsupported-claim rate؛
- abstention correctness هنگام نبود evidence.

human annotation باید guideline و نمونهٔ مثبت/منفی داشته باشد. اختلاف annotator
ثبت شود و adjudication مستقل از pipeline مورد ارزیابی باشد.

## طراحی آزمایش مقاله ParsIngest

در مقایسهٔ parserها این موارد باید یکسان بمانند: embedding، retrieval strategy،
context budget، generator، prompt و test questions. فقط ingestion policy تغییر کند:

1. fast single-parser؛
2. all-Docling؛
3. OCR-first؛
4. page-level budget-aware routing پیشنهادی.

dataset باید document-disjoint و شامل فارسی، انگلیسی، mixed، scan، table-heavy و
multi-column باشد. معیارهای parsing/structure، evidence recall، citation QA و
زمان/حافظه/تعداد صفحات visual با هم گزارش شوند. ablationهای router، structure-aware
chunking، parent/group expansion و quality gate اثر هر جزء را جدا می‌کنند.

## جلوگیری از data leakage

- test document در آموزش router یا تنظیم threshold نباشد؛
- سؤال test از summary تولیدشده برای همان evaluation ساخته نشود؛
- split بر اساس document/organization باشد، نه صفحهٔ تصادفی؛
- thresholdها روی validation ثابت و یک‌بار انتخاب شوند؛
- نسخهٔ مدل، config، commit و seed ثبت شوند.

## معیار پایان یک تغییر

- تست هدفمند و policy مربوط پاس است؛
- یک regression case برای bug افزوده شده؛
- latency/resource limit بدتر نشده یا مستند است؛
- failure mode و fallback تست شده؛
- اگر ingestion output تغییر کرده، نیاز re-index و نسخهٔ dataset ثبت شده است.

منابع عملی داخل مخزن: [راهنمای evaluation](../../evaluation/README.md) و scriptهای
simulation/evaluation در `scripts` و `evaluation`.

بعدی: [امنیت، محدودیت و استقرار](12_SECURITY_AND_LIMITS.md)

[بازگشت به فهرست](README.md)
