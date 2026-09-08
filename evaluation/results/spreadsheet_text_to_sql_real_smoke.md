# گزارش آزمون واقعی Spreadsheet Text-to-SQL

تاریخ اجرا: ۱۶ شهریور ۱۴۰۵ / ۷ سپتامبر ۲۰۲۶

## هدف و دامنه

این آزمون بررسی می‌کند که فایل‌های واقعی Excel از مسیر API وارد پروژه شوند،
ingestion آن‌ها کامل شود، نمایش relational در Oracle ساخته شود و پرسش‌های عددی
از مسیر Text-to-SQL پاسخ دقیق و قابل استناد بگیرند. این اجرا مسیر تولید پاسخ chat
را نمی‌سنجد؛ نقطهٔ تمرکز آن ingestion واقعی و orchestration مستقیم Text-to-SQL است.

برای هر پرسش، مقدار مرجع مستقل مستقیماً از workbook محاسبه و سپس با خروجی SQL
مقایسه شد. پروژهٔ موقت هر فایل بعد از پایان اجرا حذف شد.

## داده‌های آزمون

| فایل | منبع | اندازه | دادهٔ relational | chunk |
|---|---|---:|---:|---:|
| `microsoft_financial_sample.xlsx` | [Microsoft Learn](https://learn.microsoft.com/ga-ie/power-bi/create-reports/sample-financial-download) | ۸۳٬۴۱۸ بایت | ۷۰۰ ردیف و ۱۱٬۲۰۰ سلول | ۳۵۰ |
| `uci_concrete_compressive_strength.xls` | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/165/concrete-compressive-strength) | ۱۲۴٬۹۲۸ بایت | ۱٬۰۳۰ ردیف و ۹٬۲۷۰ سلول | ۱٬۰۳۰ |

SHA-256 فایل Microsoft برابر
`c3f17156ab7c192571ecfc742e88c16a4b7243a4d4b4a420fcb68dec44e10196`
و SHA-256 فایل UCI برابر
`710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4`
است. جزئیات provenance و مجوزها در
[`data/real_spreadsheets/README.md`](../../data/real_spreadsheets/README.md) آمده است.

## کنترل‌های هر پرسش

هر سؤال ۹ کنترل داشت:

1. برگشتن حداقل یک chunk از Text-to-SQL؛
2. مشخص‌شدن نتیجه به‌عنوان مقدار محاسبه‌شده؛
3. نبود درخواست clarification؛
4. تأیید نتیجه توسط verifier؛
5. تطابق عدد با مقدار مرجع مستقل؛
6. وجود provenance ردیف‌های مؤثر؛
7. تعلق تمام provenanceها به document آپلودشده؛
8. فقط‌خواندنی‌بودن SQL و نبود mutation verb؛
9. ثبت صریح مسیر planner به‌صورت `deterministic` یا `llm`.

برای هر workbook چهار کنترل ingestion نیز اجرا شد: وضعیت `completed`، وجود chunk،
وجود ردیف relational و وجود سلول relational. در مجموع
`2 × (4 + 10 × 9) = 188` کنترل اجرا شد.

## نتایج Microsoft Financial Sample

| # | پرسش | مقدار مرجع | خروجی | planner | زمان (ثانیه) | نتیجه |
|---:|---|---:|---:|---|---:|---|
| 1 | Sum of Profit where Country equals Germany | 3680388.82 | 3680388.82 | LLM | 20.563 | PASS |
| 2 | Count rows where Product equals Paseo | 202 | 202 | LLM | 10.953 | PASS |
| 3 | Sum of Sales where Segment equals Government | 52504260.67 | 52504260.67 | LLM | 13.104 | PASS |
| 4 | Average Units Sold where Country equals Canada | 1767.3464285714285 | 1767.3464285714285 | deterministic | 0.558 | PASS |
| 5 | Maximum Profit where Product equals Carretera | 236716 | 236716 | LLM | 11.607 | PASS |
| 6 | Count rows where Country equals France | 140 | 140 | LLM | 11.069 | PASS |
| 7 | Average Sales where Segment equals Midmarket | 23818.83075 | 23818.83075 | LLM | 11.800 | PASS |
| 8 | Minimum Profit where Country equals United States of America | -35550 | -35550 | LLM | 12.943 | PASS |
| 9 | Sum of Sales where Product equals Montana | 15390801.88 | 15390801.88 | LLM | 11.615 | PASS |
| 10 | Count rows where Product equals VTT | 109 | 109 | LLM | 11.565 | PASS |

نتیجهٔ این فایل `94/94` کنترل موفق بود. یک سؤال deterministic و ۹ سؤال با
LLM fallback برنامه‌ریزی شدند. میانگین زمان deterministic برابر `0.558s` و
میانگین LLM برابر `12.802s` بود.

## نتایج UCI Concrete Compressive Strength

| # | پرسش | مقدار مرجع | خروجی | planner | زمان (ثانیه) | نتیجه |
|---:|---|---:|---:|---|---:|---|
| 1 | Count rows where Age equals 28 days | 425 | 425 | LLM | 15.943 | PASS |
| 2 | Average strength where Age equals 28 days | 36.74848028408471 | 36.74848028408471 | LLM | 11.383 | PASS |
| 3 | Count rows where Age equals 7 days | 126 | 126 | LLM | 11.207 | PASS |
| 4 | Average strength where Age equals 90 days | 40.480808577703705 | 40.480808577703705 | LLM | 12.040 | PASS |
| 5 | Maximum concrete compressive strength | 82.5992248 | 82.5992248 | deterministic | 0.587 | PASS |
| 6 | Minimum concrete compressive strength | 2.331807832 | 2.331807832 | deterministic | 0.499 | PASS |
| 7 | Count rows where Cement is greater than 300 | 413 | 413 | LLM | 11.469 | PASS |
| 8 | Average strength where Water is greater than 200 | 33.15667143025778 | 33.15667143025778 | LLM | 11.532 | PASS |
| 9 | Maximum strength where Age equals 365 days | 56.141962252 | 56.141962252 | LLM | 12.155 | PASS |
| 10 | Sum of strength where Cement is less than 200 | 7372.527567868001 | 7372.527567868 | LLM | 12.953 | PASS |

اختلاف انتهای رقم اعشاری سؤال دهم حاصل نمایش floating-point است و در tolerance
`0.000001` قرار دارد. نتیجهٔ این فایل `94/94` کنترل موفق بود. دو سؤال
deterministic و هشت سؤال با LLM fallback برنامه‌ریزی شدند. میانگین زمان
deterministic برابر `0.543s` و میانگین LLM برابر `12.335s` بود.

## جمع‌بندی planner و سرعت

| معیار | نتیجه |
|---|---:|
| کل پرسش‌ها | ۲۰ |
| deterministic | ۳ |
| LLM fallback | ۱۷ |
| deterministic hit rate | ۱۵٪ |
| میانگین زمان deterministic | 0.548s |
| میانگین زمان LLM | 12.582s |
| نسبت سرعت مشاهده‌شده | 22.96× |
| کاهش زمان متوسط مشاهده‌شده | 95.64٪ |
| زمان کل شامل دو ingestion | 400.817s |
| کنترل‌های موفق | 188/188 |

نسبت `22.96×` یک مقایسهٔ مشاهده‌ای میان سؤال‌هایی است که واقعاً به هر مسیر
route شده‌اند؛ این عدد A/B همسان روی پرسش‌های یکسان نیست. برای ادعای benchmark
علّی باید همان پرسش‌ها با اجبار جداگانهٔ هر planner، warm-up یکسان و چند تکرار
اجرا شوند.

## خطاهای کشف‌شده و اصلاح‌شده

اجرای گسترش‌یافته قبل از اصلاح `179/188` کنترل موفق داشت. ۹ پاسخ غلط همگی از
planهای deterministic ناقص آمده بودند:

- در چند aggregate، عبارت صریح `where` به‌دلیل groundنشدن مقدار حذف می‌شد، اما
  plan بدون فیلتر همچنان اجرا می‌شد؛
- پرسش scalar از نوع «maximum/minimum value» به‌اشتباه ranking/list تلقی می‌شد؛
- loader فایل قدیمی `.xls` پیش‌تر با `usecols=range(256)` روی sheet کم‌ستون در
  pandas 2.x خطای out-of-bounds می‌داد.

رفتار اصلاح‌شده fail-closed است: deterministic planner اگر نتواند فیلتر صریح را
کامل ground کند، plan ناقص تولید نمی‌کند و کنترل را به LLM می‌دهد. پرسش‌های scalar
`maximum/minimum` نیز به aggregate تبدیل می‌شوند، مگر اینکه کاربر صریحاً ردیف،
Top-N یا ranking بخواهد. loader فایل `.xls` نیز ابتدا عرض واقعی sheet را می‌خواند
و سپس سقف ستون را اعمال می‌کند.

کاهش hit rate از ۵۰٪ در اجرای تشخیصی به ۱۵٪ در اجرای نهایی نتیجهٔ محافظه‌کارترشدن
مسیر قطعی است. در این مرحله correctness بر سرعت ترجیح داده شده است. افزایش پوشش
deterministic باید با بهبود grounding مقادیر و regression test انجام شود، نه با
پذیرش planی که بخشی از سؤال را حذف کرده است.

## محیط و روش بازتولید

- Python: `3.12.5`
- پایگاه داده: Oracle با relational spreadsheet index
- embedding: `tooka-sbert-fa-large@plain` روی CUDA
- deterministic planner و LLM fallback: فعال
- Redis در این اجرا در دسترس نبود و API طبق طراحی از background task داخلی
  استفاده کرد؛ این fallback مانع کامل‌شدن ingestion نشد.

اجرای مجدد:

```powershell
py -3.12 scripts/smoke_api_spreadsheet_sql.py `
  --timeout 600 `
  --report tmp\spreadsheet_sql_20q_report.json
```

گزارش JSON موقتی است و برای commit لازم نیست؛ این سند نتیجهٔ پایدار و قابل مرور
انسانی است. runner مقدارهای مرجع، SQL فقط‌خواندنی، verifier، provenance، مسیر
planner و زمان هر پرسش را در گزارش موقت ثبت می‌کند.

## محدودیت‌ها

- فقط دو workbook عمومی و ۲۰ پرسش scalar آزمایش شده‌اند.
- join چند sheet، group-by چندسطحی، ambiguity، سؤال فارسی، سؤال غیرقابل پاسخ و
  queryهای هم‌زمان در این smoke test پوشش داده نشده‌اند.
- زمان ingestion در اجرای دوم به cache، GPU و وضعیت Oracle وابسته است.
- این نتیجه برای سلامت عملی مسیر مناسب است، اما جای benchmark آماری چندبار اجراشده
  یا مجموعهٔ held-out مقاله را نمی‌گیرد.

