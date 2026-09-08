# Spreadsheet و Text-to-SQL امن

## چرا RAG متنی برای عدد کافی نیست؟

سؤال «سیاست مرخصی چیست؟» retrieval متنی می‌خواهد، اما «جمع فروش تهران در سه‌ماههٔ
اول چقدر است؟» به filter، aggregate و محاسبهٔ دقیق نیاز دارد. embedding نباید
ماشین‌حساب یا database engine باشد. بنابراین فایل‌های spreadsheet دو نمایش دارند:

- chunk متنی برای سؤال‌های معنایی؛
- row/cell تایپ‌شده برای محاسبه با SQL.

```mermaid
flowchart TD
    Q["پرسش کاربر"] --> R{"analytical query؟"}
    R -->|خیر| RAG["retrieval معمولی"]
    R -->|بله| CAT["catalog محدود به project/source"]
    CAT --> DP["deterministic planner"]
    DP -->|ناموفق و مجاز| LP["LLM plan fallback"]
    DP --> VAL["Pydantic + policy validation"]
    LP --> VAL
    VAL --> CMP["compile Oracle SQL + binds"]
    CMP --> EXE["read-only bounded execution"]
    EXE --> VER["result/provenance verification"]
    VER --> CTX["relational evidence + citation"]
```

## مراحل امن

1. router تشخیص می‌دهد سؤال واقعاً محاسباتی است یا نه.
2. catalog فقط schema، sourceها و نمونه‌مقادیر در scope همان پروژه را ارائه می‌دهد.
3. planner قطعی اول تلاش می‌کند؛ LLM فقط fallback محدود است.
4. خروجی planner یک `TextToSQLPlan` تایپ‌شده است، نه SQL آزاد.
5. validator operation، column، source scope، filter، having و ordering را می‌سنجد.
6. compiler SQL Oracle و bind variable تولید می‌کند.
7. policy با SQLGlot mutation، comment، چند statement، package خطرناک و lock را
   رد می‌کند.
8. executor در transaction فقط‌خواندنی با timeout و row/character limit اجرا می‌شود.
9. verifier نتیجه و provenance ردیف‌ها را برای citation کنترل می‌کند.

## نمونهٔ مفهومی

```text
پرسش: میانگین مبلغ سفارش‌های تهران در ۱۴۰۴ چیست؟
Plan: source=orders, filter(city=تهران, year=1404), aggregate=AVG(amount)
SQL: SELECT AVG(...) ... WHERE project_id=:project_id AND ...
Citation: فایل orders.xlsx، sheet فروش، ردیف‌های مؤثر
```

مقدار کاربر با string interpolation وارد SQL نمی‌شود؛ bind variable مانع بخش
مهمی از injection و مشکل quote می‌شود.

## ابهام چگونه مدیریت می‌شود؟

اگر دو sheet ستون «مبلغ» داشته باشند یا «سال جاری» معلوم نباشد، سیستم باید سؤال
روشن‌کننده بدهد یا fail closed کند. انتخاب تصادفی ستون و اجرای query ظاهراً موفق
از error صریح خطرناک‌تر است. LLM confidence پایین یا plan نامعتبر اجرا نمی‌شود.

یک قاعدهٔ مهم دیگر این است که deterministic planner حق ندارد بخش صریح سؤال را
حذف کند. اگر کاربر `where` نوشته ولی مقدار یا ستون فیلتر به‌طور قطعی ground نشده
است، planner باید `None` برگرداند تا LLM fallback تلاش کند. اجرای aggregate بدون
فیلتر در چنین حالتی سریع اما از نظر معنایی غلط است. همچنین سؤال «بیشترین مقدار
ستون چیست؟» aggregate از نوع `MAX` است؛ فقط درخواست صریح ردیف، Top-N یا ranking
باید به list مرتب‌شده تبدیل شود.

## آزمون واقعی با دو Excel عمومی

در smoke test مورخ ۷ سپتامبر ۲۰۲۶، دو فایل عمومی Microsoft Financial و UCI
Concrete Strength از API آپلود و به‌ترتیب به ۷۰۰ و ۱٬۰۳۰ ردیف relational تبدیل
شدند. برای هر فایل ۱۰ سؤال `COUNT/SUM/AVG/MIN/MAX` اجرا شد. تمام ۲۰ پاسخ عددی،
SQL فقط‌خواندنی، verifier و provenance موفق بودند؛ نتیجهٔ کل `188/188` کنترل بود.

سه سؤال با deterministic planner و ۱۷ سؤال با LLM fallback اجرا شدند. میانگین
زمان مشاهده‌شده برای deterministic برابر `0.548s` و برای LLM برابر `12.582s`
بود. نسبت سرعت `22.96×` صرفاً مشاهده‌ای است، زیرا دو مسیر پرسش‌های یکسانی دریافت
نکرده‌اند. شرح هر ۲۰ سؤال، مقدار مرجع، خروجی، زمان، خطاهای کشف‌شده و محدودیت‌ها در
[گزارش آزمون واقعی Spreadsheet Text-to-SQL](../../evaluation/results/spreadsheet_text_to_sql_real_smoke.md)
ثبت شده است.

## سقف‌ها و تنظیمات

```dotenv
TEXT_TO_SQL_ENABLED=true
TEXT_TO_SQL_MAX_ROWS=100
TEXT_TO_SQL_TIMEOUT_SECONDS=20
TEXT_TO_SQL_MAX_RESULT_CHARS=24000
TEXT_TO_SQL_DETERMINISTIC_ENABLED=true
TEXT_TO_SQL_LLM_FALLBACK_ENABLED=true
TEXT_TO_SQL_LLM_MIN_CONFIDENCE=0.70
TEXT_TO_SQL_INCLUDE_SQL_METADATA=false
```

نمایش SQL در metadata به‌طور پیش‌فرض خاموش است تا جزئیات داخلی بی‌دلیل به client
نشت نکند. افزایش row limit یا timeout باید همراه load/security test باشد.

## فایل‌های کلیدی

- `src/rag/retrieval/text_to_sql/router.py`
- `src/rag/retrieval/text_to_sql/deterministic_planner.py`
- `src/rag/retrieval/text_to_sql/llm_planner.py`
- `src/rag/retrieval/text_to_sql/models.py`
- `src/rag/retrieval/text_to_sql/compiler.py`
- `src/rag/retrieval/text_to_sql/sql_policy.py`
- `src/rag/retrieval/text_to_sql/executor.py`
- `src/rag/retrieval/text_to_sql/verifier.py`
- ingestion relational در فایل‌های `spreadsheet_*` زیر `src/rag/ingestion/`
- runner واقعی: `scripts/smoke_api_spreadsheet_sql.py`

بعدی: [تنظیمات و عملیات](10_CONFIGURATION_AND_OPERATIONS.md)

[بازگشت به فهرست](README.md)
