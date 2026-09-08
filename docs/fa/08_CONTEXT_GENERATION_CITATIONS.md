# Context، تولید پاسخ و کنترل citation

## تفاوت retrieval و context

retrieval یک لیست candidate می‌دهد. context builder از آن لیست، تحت سقف token،
بسته‌ای منظم از متن، جدول و تصویر می‌سازد که LLM واقعاً می‌بیند. citation metadata
هم‌زمان ولی جدا نگهداری می‌شود تا شمارهٔ منبع از متن مدل حدس زده نشود.

```mermaid
sequenceDiagram
    participant R as Retrieval
    participant B as Budget/Context Builder
    participant L as LLM
    participant V as Citation Verifier
    R->>B: ranked chunks + provenance
    B->>B: reserve framing/image tokens
    B->>L: grounded prompt + bounded evidence
    L-->>V: answer + claim→source→exact quote
    V->>V: exact span + hard signals + multilingual NLI
    alt همهٔ ادعاها پشتیبانی می‌شوند
        V-->>R: verified answer/citations
    else citation ناقص یا ناسازگار است
        V-->>R: reject/fail closed
    end
```

## بودجهٔ context

بودجه فقط جمع طول متن‌ها نیست. header هر منبع، framing prompt، جدول و تصویر نیز
هزینه دارند. چون provider tokenizer دقیق را ارائه نمی‌کند، تخمین script-aware
است: متن لاتین تقریباً چهار نویسه، فارسی/عربی تقریباً دو نویسه و عدد تقریباً سه
نویسه به‌ازای هر token محاسبه می‌شود؛ CJK و emoji محافظه‌کارانه‌ترند. سپس ضریب
اطمینان `CONTEXT_TOKEN_SAFETY_FACTOR` (پیش‌فرض 1.10) اعمال می‌شود. این روش فضای
فارسی را بهتر پر می‌کند، بدون اینکه حاشیهٔ اطمینان حذف شود.

اولویت با rank retrieval و evidence اصلی است؛ expansionها اولویت پایین‌تری دارند.
اگر یک item در فضای باقی‌مانده جا نشود، بدون شکستن قرارداد citation رد می‌شود.

## شکل context

هر source یک شناسهٔ صریح، نام فایل، صفحه/section یا sheet/row و excerpt دارد.
تصاویر به‌صورت سطح جدا و با سقف تعداد/byte به provider می‌روند. جدول relational
هم citation ردیف/سلول دارد. metadata داخلی یا summary مولد نباید به‌جای متن اصلی
به‌عنوان evidence نمایش داده شود.

## grounded prompt

prompt به مدل می‌گوید فقط بر اساس منابع داده‌شده جواب دهد و JSON شامل answer و
`claim_citations` برگرداند. هر claim باید عین یک جملهٔ پاسخ و هر quote باید عین
یک substring از source باشد. برای پاسخ رویه‌ای که به‌شدت ناقص است یک retry محدود
وجود دارد؛ retry مجوز ساخت ادعای خارج از context نیست.

## verifier چه چیزهایی را بررسی می‌کند؟

1. پاسخ به claimهای factual شکسته می‌شود.
2. source id گم‌شده، تکراری، نامعتبر یا خارج از context رد می‌شود.
3. هر claim پاسخ باید mapping مستقل و exact quote داخل همان source داشته باشد.
4. offset شروع/پایان quote ذخیره می‌شود تا citation دقیقاً به span متصل باشد.
5. عدد، واحد و identifier hard gate هستند و حتی NLI اجازهٔ تغییرشان را نمی‌دهد.
6. NLI چندزبانه entailment/contradiction را برای paraphrase، ترجمهٔ فارسی–انگلیسی
   و تناقض‌هایی مانند before/after بررسی می‌کند.
7. اگر حتی یک claim الزاماً مستند پشتیبانی نشود، citationها تأیید نمی‌شوند.

مثال ساده:

```text
Evidence [S2]: «مهلت پرداخت ۳۰ روز است.»
Answer: «مهلت پرداخت ۶۰ روز است [S2].»
Result: رد؛ source وجود دارد اما مقدار عددی claim را پشتیبانی نمی‌کند.
```

## fail closed و محدودیت مهم

verifier برای جلوگیری از citation تزئینی سخت‌گیر است. در نبود quote دقیق یا مدل
NLI الزامی، citation را fail-closed رد می‌کند. NLI احتمال خطا را صفر نمی‌کند؛ برای
ارزیابی باید false accept و false reject جداگانه روی exact/paraphrase، فارسی،
انگلیسی، ترجمه‌ای و contradiction گزارش شوند و thresholdها فقط با validation set
ثابت تنظیم شوند.

## چیزهایی که باید در تست ثابت بمانند

- context token budget و تعداد image؛
- ترتیب candidate و source id؛
- متن اصلی evidence؛
- مدل/temperature تولید؛
- policy verifier.

بدون ثابت‌بودن این موارد نمی‌توان اثر parser یا retrieval را منصفانه مقایسه کرد.

## فایل‌های کلیدی

- `src/rag/retrieval/context_budget.py`
- `src/rag/retrieval/context_builder.py`
- `src/rag/retrieval/grounded_prompt.py`
- `src/rag/retrieval/citation_verifier.py`
- `src/rag/retrieval/citation_nli.py`
- routeهای chat در `src/routes/projectRoutes.py` و `project_stream_routes.py`

بعدی: [Spreadsheet و Text-to-SQL](09_SPREADSHEET_TEXT_TO_SQL.md)

[بازگشت به فهرست](README.md)
