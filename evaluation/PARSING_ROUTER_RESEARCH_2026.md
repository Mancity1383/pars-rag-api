# برنامهٔ پژوهشی ParsIngest-RAG در سال ۲۰۲۶

آخرین بازبینی: **۱۸ شهریور ۱۴۰۵ / ۹ سپتامبر ۲۰۲۶**

## تصمیم نهایی دربارهٔ موضوع مقاله

عنوان پیشنهادی انگلیسی:

> **ParsIngest-RAG: Budget-Aware Page-Level Parser Routing for Structure-Preserving Persian–English Enterprise PDF RAG**

عنوان فارسی:

> **ParsIngest-RAG: مسیریابی بودجه‌آگاه parser در سطح صفحه برای بازیابی ساختارمحور از PDFهای سازمانی فارسی–انگلیسی**

اگر contribution نهایی عمدتاً dataset و evaluation باشد و learned router به
بلوغ کافی نرسد، عنوان محافظه‌کارانه‌تر زیر مناسب‌تر است:

> **ParsIngest-Bench: Evaluating Budget-Aware Page-Level Parsing for Persian–English Enterprise RAG**

موضوع ارزش مقاله دارد، اما ادعای دفاع‌پذیر «ساخت قوی‌ترین parser» نیست. سهم
قابل‌آزمایش پروژه این است که نشان دهد انتخاب parser در سطح صفحه، با سقف
محاسباتی سخت و کنترل ساختار، آیا در انتهای زنجیره به retrieval و citation بهتر
منجر می‌شود یا نه.

## سؤال پژوهشی و فرضیه‌ها

سؤال اصلی:

> **Under fixed ingestion-compute ceilings and identical retrieval and
> generation context budgets, can page-level, cost-aware parser routing with
> structure-preserving chunking improve source-page evidence recall and
> claim-level citation-supported answer accuracy over fast single-parser,
> all-Docling, and OCR-first pipelines on Persian–English enterprise PDFs?**

سه سؤال فرعی:

- **RQ1:** آیا routing صفحه‌ای در بودجهٔ ثابت، کیفیت parsing و حفظ ساختار را
  نسبت به parser ثابت یا routing در سطح سند بهبود می‌دهد؟
- **RQ2:** آیا این بهبود به source-page evidence recall و دقت پاسخ‌های دارای
  citation منتقل می‌شود؟
- **RQ3:** اثر routing برای صفحه‌های فارسی، انگلیسی، mixed، scanned،
  table-heavy، form، figure-heavy و multi-column چگونه تغییر می‌کند؟

فرضیهٔ اصلی `H1` این است که روش پیشنهادی در هزینه و context یکسان، Recall@k
شواهد و citation-supported answer accuracy بیشتری دارد. فرضیهٔ صفر `H0` این
است که اختلاف معناداری وجود ندارد. اگر confidence interval اختلاف صفر را قطع
کند یا آزمون آماری تأیید نکند، مقاله باید همان نتیجهٔ خنثی را گزارش کند.

## contribution دقیق و مرز آن

### contribution پیشنهادی

1. یک cascade ارزان‌اول برای تشخیص نیاز هر صفحه به `native_fast`، `layout` یا
   `fallback`، با escalation تصویری فقط در حالت نامطمئن؛
2. تخصیص سقف سخت هزینه میان صفحه‌ها براساس خطر و gain-per-cost؛
3. verifier پس از parse که نتیجهٔ ضعیف را merge یا rollback می‌کند؛
4. حفظ route، parser، صفحه و ساختار در chunk و citation؛
5. ارزیابی end-to-end فارسی–انگلیسی از parsing تا evidence retrieval و پاسخ
   مستند، تحت بودجه‌های برابر.

### چیزهایی که نباید ادعا شوند

- این پروژه parser یا OCR پایهٔ جدیدی آموزش نداده است.
- routing یا cost awareness به‌تنهایی نوآوری نیست؛ AdaParse انتخاب parser را
  در سطح سند و همراه با منابع محاسباتی بررسی کرده است.
- دادهٔ ۱۳صفحه‌ای فعلی برای ادعای SOTA، generalization یا accuracy جمعیت کافی
  نیست.
- proxy utility داخلی معادل CER، TEDS یا human preference نیست.
- قابلیت موجود در کد، به‌تنهایی شواهد مقاله‌ای محسوب نمی‌شود.

## جایگاه در ادبیات پژوهش

| کار مرتبط | نکتهٔ اصلی | تفاوت لازم برای این مقاله |
|---|---|---|
| [AdaParse، MLSys 2025](https://proceedings.mlsys.org/paper_files/paper/2025/hash/678773d96b5822e93348aeb5c80d4dc5-Abstract-Conference.html) | انتخاب داده‌محور parser در سطح سند و گزارش 17× throughput با کیفیت مشابه روی اسناد علمی | صفحه‌محوربودن، PDF سازمانی فارسی–انگلیسی، حفظ ساختار و اثر downstream باید نشان داده شود. |
| [OmniDocBench، CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Ouyang_OmniDocBench_Benchmarking_Diverse_PDF_Document_Parsing_with_Comprehensive_Annotations_CVPR_2025_paper.html) | ارزیابی چندسطحی parsing با ۱۹ کلاس layout و ۱۵ ویژگی | benchmark عمومی لازم است، اما به‌تنهایی عملکرد فارسی سازمانی را ثابت نمی‌کند. |
| [VDocRAG، CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Tanaka_VDocRAG_Retrieval-Augmented_Generation_over_Visually-Rich_Documents_CVPR_2025_paper.html) | بازیابی مستقیم از نمایش تصویری برای جلوگیری از اتلاف اطلاعات parsing | روی زیرمجموعهٔ بصری باید baseline visual/page-image وجود داشته باشد. |
| [MinerU2.5](https://arxiv.org/abs/2509.22186) و [PaddleOCR-VL](https://arxiv.org/abs/2510.14528) | parsing مدرن با طراحی coarse-to-fine یا dynamic resolution | baseline قوی VLM parser روی سخت‌افزار مجاز لازم است. |
| [ParseFixer](https://arxiv.org/abs/2606.11977) | اصلاح انتخابی همراه با verification/rollback | verifier پروژه باید ablation مستقل داشته باشد. |
| [AgenticOCR](https://arxiv.org/abs/2602.24134) | OCR انتخابی ناحیه‌ها در زمان query | با indexing قابل‌استفادهٔ مجدد پروژه متفاوت است، ولی baseline کارایی مرتبط است. |
| [PersianRAG](https://arxiv.org/abs/2411.02832) | بررسی چالش‌های preprocessing، embedding، retrieval و generation فارسی | نوآوری مقاله نباید «اولین RAG فارسی» معرفی شود. |
| [RAG فارسی و Matina، LREC 2026](https://aclanthology.org/2026.lrec-1.580/) | مدل embedding فارسی و ارزیابی سه حوزه از جمله گزارش سازمانی | baseline embedding فارسی و تنظیم منصفانهٔ retrieval ضروری است. |
| [FaMTEB، Findings 2025](https://aclanthology.org/2025.findings-emnlp.614/) | benchmark بزرگ embedding فارسی در ۷ task | نتیجهٔ embedding باید جدا از parsing و QA گزارش شود. |

نتیجهٔ این مرور این است که novelty باید در **ترکیب صفحه‌محور + بودجهٔ سخت +
ساختار + ارزیابی end-to-end فارسی–انگلیسی** قرار گیرد، نه در هریک از این
کلمات به‌تنهایی.

## معماری پیاده‌سازی‌شده

```text
PDF
  -> GlyphRush + PyMuPDF: متن، هندسه و سیگنال‌های ارزان
  -> تصمیم اولیه
       scan / text layer خراب / rotation     -> fallback
       ساختار پیچیدهٔ مطمئن                   -> layout
       صفحهٔ سادهٔ مطمئن                      -> native_fast
       صفحهٔ نامطمئن                          -> PP-DocLayout-S
  -> تخصیص سقف سخت صفحه‌های expensive
  -> اجرای parser انتخاب‌شده
  -> کنترل کیفیت متن، جدول، شکل، caption و reading order
  -> accept / merge donor / rollback / page-only repair
  -> chunk سلسله‌مراتبی با source-page و parser provenance
  -> hybrid retrieval + reranker
  -> context ثابت + پاسخ + claim/citation verification
```

### مواردی که واقعاً در کد وجود دارند

- cascade پیش‌پردازش و backendهای GlyphRush و PP-DocLayout-S؛
- routeهای `native_fast`، `layout` و `fallback` با failure محافظه‌کارانه؛
- سقف budget در preflight و تخصیص gain-per-cost در ensemble؛
- ثبت parser provenance و مقدار بودجه در metadata صفحه و chunk؛
- verifier/rollback و repair فقط برای صفحهٔ خراب؛
- ۲۸ ویژگی عددی ثابت برای router اختیاری؛
- آموزش آزمایشی ExtraTrees، Histogram Gradient Boosting و MLP با split گروهی
  در سطح document؛
- artifact یادگیری‌محور schema-checked و fallback قطعی در نبود artifact معتبر.

مدل یادگیری‌محور هنوز نتیجهٔ برندهٔ مقاله نیست. script آموزش و runtime آن
موجود است، اما تا زمانی که label مرجع کافی، split سندی و آزمون held-out کامل
نشود، policy اصلی مقاله همان cascade قابل‌توضیح و قابل‌ممیزی است.

## کارهایی که تا امروز انجام شده‌اند

### ۱. corpus و مجموعهٔ ثابت

- seed corpus شامل **۳۲ PDF و ۲٬۱۲۰ صفحه** با metadata منبع، hash و وضعیت
  حقوق بازنشر جمع‌آوری شده است.
- test set کوچک `pars_ingest_test_v1` روی **۴۰ صفحه از ۱۴ PDF** ثابت شده و
  پس از مشاهدهٔ نتیجهٔ parser نباید صفحه‌های آن عوض شوند.
- پوشش شامل فارسی، انگلیسی، mixed، born-digital، scan، فرم، جدول، شکل، صفحهٔ
  چندستونه و landscape است.

### ۲. annotation انسانی ۱۳ صفحه

Annotator A هر ۱۳ صفحه از ۹ PDF را کامل کرده است. gate نهایی موارد زیر را
تأیید کرده است:

| مورد | مقدار |
|---|---:|
| صفحه | ۱۳ |
| سند | ۹ |
| نویسهٔ مرجع | ۳۲٬۷۰۹ |
| block متن | ۱۷۷ |
| جدول | ۶ |
| شکل | ۶ |

این بخش `single_human_annotation_user_accepted` است. Annotator B، adjudication
و برآورد inter-annotator agreement وجود ندارد. بنابراین برای development
gold پذیرفته شده، اما برای ادعای آماری وسیع کافی نیست.

### ۳. annotation هوشمند ۲۷ صفحه

۲۷ صفحه از ۵ PDF با مشاهدهٔ تصویر، مستقل از خروجی predictor پروژه، در سطح
`ai_reviewed_silver` آماده شده‌اند:

| مورد | مقدار |
|---|---:|
| block متن | ۱٬۴۳۷ |
| جدول | ۶ |
| شکل | ۵ |
| route: fallback / layout / native_fast | ۹ / ۱۳ / ۵ |

schema، hash تصویر، reading order، cell/span جدول و ۲۷ overlay کنترل شده‌اند.
بااین‌حال متن ۹ صفحهٔ اسکن از OCR آمده و رونویسی کلمه‌به‌کلمهٔ انسانی نیست؛
پس برای CER/WER نهایی human ground truth محسوب نمی‌شود.

### ۴. پایلوت parser نسخهٔ ۲

گزارش canonical در
[`results/pdf_parser_pilot_v2.md`](results/pdf_parser_pilot_v2.md) است. روی
۱۳ صفحهٔ purposefully hard، proxy داخلی نتایج زیر را ثبت کرده است:

| Parser | Mean proxy utility | Warm median |
|---|---:|---:|
| PyMuPDF native | 0.5278 | 17.9 ms |
| PyMuPDF4LLM-layout | 0.9186 | 669.3 ms |
| Tesseract OCR-first | 0.7829 | 3,128.6 ms |
| Docling | 0.7857 | 11,335.2 ms |
| Adaptive | 0.9549 | 23,164.0 ms |

Adaptive و PyMuPDF4LLM-layout هرکدام در ۱۱ صفحه بهتر و در ۲ صفحه برابر با
native proxy بوده‌اند. این فقط signal امکان trade-off کیفیت/هزینه است؛ نه
دقت مرجع، چون utility از heuristicهای خود مخزن ساخته شده است.

### ۵. benchmark پیش‌بینی route

گزارش canonical در
[`results/pdf_preflight_predictor_benchmark.md`](results/pdf_preflight_predictor_benchmark.md)
است. روند آزمایش دو مرحله داشته است:

- مرحلهٔ اولیه: pdf-inspector در برابر GlyphRush؛ GlyphRush با weighted loss
  برابر ۱۷، بهتر از pdf-inspector با loss برابر ۴۸ انتخاب شد.
- پس از اصلاح ruleهای ارزان: GlyphRush به loss برابر ۹ رسید و cascade
  GlyphRush + PP-DocLayout-S به loss برابر ۲ رسید. cascade روی ۱۱/۱۳ route
  دقیق بود، under-route نداشت و visual model را فقط روی ۷۹/۲٬۱۲۰ صفحه
  (۳٫۷٪) اجرا کرد.

مرحلهٔ اول و دوم مقایسهٔ مستقیم نسخه‌به‌نسخه نیستند، چون policy ارزان میان
آن‌ها تغییر کرده است. evidence فعلی انتخاب production، مرحلهٔ دوم است. همچنین
route accuracy روی ۱۳ صفحهٔ دشوار، parser-output accuracy نیست.

### ۶. benchmark embedding فارسی

ارزیابی کامل FaMTEB روی ۱۶۶٬۸۱۹ سند و ۷۹۹ query بین profile ساده و prefix
اختصاصی Tooka برندهٔ آماری پیدا نکرد:

- plain: `nDCG@10 = 0.4447`
- tooka-v2 prefix: `nDCG@10 = 0.4385`
- اختلاف: `-0.0062`، فاصلهٔ اطمینان ۹۵٪ `[-0.0128, 0.0001]`،
  `p = 0.0648`

این نتیجه در
[`results/embedding_benchmark_tooka_full.md`](results/embedding_benchmark_tooka_full.md)
ثبت شده است و به معنی اثبات بهترین embedding فارسی نیست.

### ۷. مهندسی downstream

ساختارآگاهی chunk، parent/child، hybrid search با BM25s، reranker، برآورد token
برای فارسی، context grouping، citation verifier و smoke test واقعی PDF در
پروژه وجود دارند. این قابلیت‌ها integration را ممکن می‌کنند؛ ولی آزمایش
نهایی که همهٔ ingestion variantها را با index و generator یکسان مقایسه کند
هنوز انجام نشده است.

## کارهای باقی‌مانده برای مقاله

### P0 — الزامی پیش از ادعای اصلی

1. **قفل‌کردن protocol پیش از مشاهدهٔ نتیجه:** نسخهٔ parserها، مدل‌ها،
   normalization، prompt، embedding، top-k، reranker، context token budget و
   سخت‌افزار در یک config نسخه‌دار ثبت شوند.
2. **تکمیل referenceهای قابل سنجش:** متن ۹ صفحهٔ scan حداقل یک بار انسانی
   تصحیح شود. اگر عنوان paper از واژهٔ benchmark یا gold استفاده می‌کند، یک
   subset دو-annotator و adjudicated نیز لازم است.
3. **اجرای همهٔ parserها روی ۴۰ صفحه:** native-only، PyMuPDF4LLM-layout،
   all-Adaptive، all-Docling، OCR-first، document-level route، heuristic
   page-route، cascade پیشنهادی و oracle page-route.
4. **محاسبهٔ metricهای مرجع parsing:** CER یا normalized edit distance،
   block/layout F1، reading-order score، table TEDS/grid F1 و caption-binding
   F1؛ نه proxy utility.
5. **ساخت QA/evidence set ثابت:** برای شروع ۸۰ تا ۱۲۰ سؤال کافی است؛ هر سؤال
   باید document، source page، evidence region/span، answerability و
   claim-to-citation support داشته باشد. تعداد نهایی از variance پایلوت تعیین
   شود، نه صرفاً یک عدد دلخواه.
6. **ساخت index مستقل برای هر ingestion:** retrieval، embedding، BM25s،
   reranker، generator، prompt و سقف context در تمام variantها عیناً یکسان
   بماند. هیچ index مشترک یا cache آلوده بین variantها نباشد.
7. **ارزیابی downstream:** Recall@5/10، MRR یا nDCG، region recall، answer
   correctness، citation precision/recall/F1، unsupported-claim rate و
   abstention accuracy گزارش شوند.
8. **اندازه‌گیری هزینه:** cold start جدا از warm run؛ حداقل ۳ و ترجیحاً ۵
   تکرار، pages/s، p50/p95، CPU/GPU seconds، peak RAM/VRAM و تعداد pageهای
   visual/OCR ثبت شود.
9. **منحنی budget:** فقط یک operating point انتخابی کافی نیست؛ چند سقف
   محاسباتی از fast-only تا all-expensive رسم و budget violation صفر بررسی
   شود.
10. **آزمون آماری سندمحور:** paired bootstrap در سطح document، paired
    permutation/randomization برای metric پیوسته و آزمون paired binary برای
    موفقیت هر سؤال؛ effect size و confidence interval همراه p-value گزارش
    شوند.

### P1 — تقویت جدی مقاله

- افزودن subset عمومی از OmniDocBench یا benchmark سازگار برای مقایسهٔ خارج
  از corpus داخلی؛
- baseline جدید مانند PaddleOCR-VL یا MinerU2.5 روی سخت‌افزار ۸GB در صورت
  امکان و با ثبت دقیق quantization/resolution؛
- baseline visual/page-image RAG روی صفحه‌های chart/table/image-heavy؛
- split سندی خارج از سازمان برای domain shift؛
- آموزش learned router فقط پس از کافی‌شدن labelها و مقایسه با heuristic؛
- تحلیل calibration و routing regret؛
- آزادسازی manifest، script و labelهای مجاز پس از redaction و بررسی license.

## baselineهای نهایی

| شناسه | Pipeline | هدف مقایسه |
|---|---|---|
| B0 | true PyMuPDF native-only | کف سرعت و کیفیت |
| B1 | PyMuPDF4LLM-layout برای همهٔ صفحه‌ها | parser سریع ساختاری |
| B2 | OCR-first ثابت | نشان‌دادن هزینه/خطای OCR غیرضروری |
| B3 | all-Adaptive | سقف محلی کیفیت با هزینهٔ زیاد |
| B4 | all-Docling با engine/model دقیق | baseline parser عمومی قوی |
| B5 | document-level router | مقایسهٔ مستقیم با ایدهٔ AdaParse |
| B6 | page-level heuristic بدون visual | سهم page routing ارزان |
| P | cascade بودجه‌آگاه + verifier + structure chunks | روش پیشنهادی |
| O | oracle per-page parser | upper bound و routing regret |
| V | VLM parser یا visual RAG روی subset مناسب | جلوگیری از ادعای یک‌طرفهٔ text parsing |

## ablationهای ضروری

- page routing در برابر document routing؛
- بدون سقف بودجه و بدون gain-per-cost؛
- بدون ویژگی‌های RTL/فارسی؛
- بدون سیگنال‌های structure؛
- بدون PP-DocLayout-S در مرحلهٔ نامطمئن؛
- بدون verifier/rollback؛
- fixed-size chunks در برابر structure-aware chunks؛
- retrieval بدون reranker؛
- proxy-trained در برابر reference-trained router، اگر learned model وارد
  contribution نهایی شود.

## معیارهای پذیرش نتیجه

روش پیشنهادی فقط زمانی «بهتر» اعلام می‌شود که:

1. ingestion compute ceiling و context budget واقعاً برابر باشند؛
2. hard budget violation صفر باشد؛
3. بهبود metric اصلی همراه با effect size و 95% CI گزارش شود؛
4. source-page evidence recall و citation-supported accuracy هر دو گزارش شوند؛
5. افت زیرگروه مهم، به‌ویژه scan فارسی، پنهان نشود؛
6. دادهٔ silver به‌صراحت از human gold جدا بماند؛
7. test set پس از tuning تغییر نکرده باشد.

عدم عبور از این gate شکست پروژه نیست؛ نتیجهٔ علمی ممکن است نشان دهد cascade
فقط هزینه را کم می‌کند، فقط safety را بالا می‌برد، یا اثر parsing در downstream
کوچک‌تر از انتظار است.

## فرمان‌های بازتولید موجود

از ریشهٔ repository و محیط Python 3.12 اجرا شوند:

```powershell
# اعتبارسنجی مجموعهٔ ثابت
.\.venv\Scripts\python.exe evaluation\scripts\validate_pars_ingest_test_v1.py

# بازسازی ۲۷ صفحهٔ AI-reviewed silver
.\.venv\Scripts\python.exe evaluation\scripts\build_pdf_ai_reviewed_27.py

# خلاصهٔ پایلوت parser نسخهٔ ۲
.\.venv\Scripts\python.exe -m evaluation.scripts.summarize_pdf_parser_pilot `
  --input evaluation/datasets/pdf_parser_pilot_v2.jsonl `
  --output-json evaluation/results/pdf_parser_pilot_v2.json `
  --output-markdown evaluation/results/pdf_parser_pilot_v2.md

# benchmark canonical پیش‌پردازش صفحه‌ای
& '..\.venv-paddleocr\Scripts\python.exe' evaluation\scripts\benchmark_pdf_preflight_predictors.py `
  --backends glyphrush,cascade-pp-doclayout-s `
  --runs 3 `
  --output-json evaluation/results/pdf_preflight_predictor_benchmark.json `
  --output-markdown evaluation/results/pdf_preflight_predictor_benchmark.md

# آموزش آزمایشی router؛ فقط با دادهٔ gold/reference و split سندی
.\.venv\Scripts\python.exe -m evaluation.scripts.train_pdf_page_router `
  --input evaluation/datasets/pdf_router_pages.gold.jsonl `
  --output models/pdf_page_router.joblib `
  --metrics-output evaluation/results/pdf_page_router_cv.json
```

فایل JSON benchmark ممکن است مسیر مطلق ماشین اجراکننده را ثبت کند؛ گزارش
Markdown نهایی باید مسیر repository-relative، نسخهٔ dependency و مشخصات
سخت‌افزار را داشته باشد.

## برنامهٔ اجرایی پیشنهادی

| مرحله | خروجی قابل تحویل | وضعیت |
|---|---|---|
| تعریف موضوع، RQ و novelty | همین سند | انجام‌شده |
| ساخت parser cascade و budget/verifier | کد ingestion | انجام‌شده |
| corpus seed و test set ثابت ۴۰صفحه‌ای | manifest + annotation | انجام‌شده |
| gold انسانی ۱۳صفحه‌ای | validated JSONL | انجام‌شده با محدودیت تک‌annotator |
| silver ساختاری ۲۷صفحه‌ای | JSONL + overlay | انجام‌شده |
| pilot parser و router | گزارش‌های canonical | انجام‌شده و تشخیصی |
| reference انسانی scan و metricهای parsing | جدول نتیجهٔ ۴۰ صفحه | باقی‌مانده |
| QA/evidence set ثابت | ۸۰–۱۲۰ سؤال دارای span/citation | باقی‌مانده |
| matched-budget end-to-end run | retrieval/QA/citation/cost results | باقی‌مانده |
| ablation و آزمون آماری | جدول و نمودار نهایی | باقی‌مانده |
| نگارش، بازبینی و artifact release | متن مقاله و بستهٔ بازتولید | باقی‌مانده |

## ارزیابی آمادگی فعلی

| بخش | برآورد آمادگی | توضیح |
|---|---:|---|
| مهندسی ingestion و RAG | ۸۵٪ | اجزای اصلی موجود و قابل اجرا هستند. |
| داده و annotation پایلوت | ۶۵٪ | ۴۰ صفحه آماده است، اما ۲۷ صفحه silver و ۹ scan نیاز به مرزبندی/تصحیح دارند. |
| آزمایش confirmatory مقاله | ۲۵٪ | matched-budget end-to-end هنوز اجرا نشده است. |
| نگارش مقاله | ۱۵٪ | موضوع، RQ، related work و protocol آماده‌اند؛ results نهایی موجود نیست. |

در نتیجه پروژه برای **شروع آزمایش اصلی** آماده است، اما هنوز برای ارسال مقاله
آماده نیست. قدم بعدی درست، افزودن قابلیت جدید به production نیست؛ ابتدا باید
referenceهای ۴۰ صفحه نهایی و سپس آزمایش parserهای ثابت روی همان set اجرا شود.

## ساختار پیشنهادی مقاله

1. Introduction: مسئلهٔ PDF ناهمگن فارسی–انگلیسی و هزینهٔ parsing؛
2. Related Work: adaptive parsing، document parsing، visual RAG و Persian RAG؛
3. Method: features، cascade، budget allocator، verifier و structure chunks؛
4. Dataset and Annotation: tierهای human-gold و silver، license و quality؛
5. Experimental Setup: baselineها، بودجه‌های برابر، metric و آمار؛
6. Results: parsing، routing، retrieval، QA/citation و efficiency؛
7. Ablations and Error Analysis: زبان/layout/scan و failure caseها؛
8. Limitations and Ethics: اندازهٔ نمونه، تک‌annotator، OCR bias، privacy و بازنشر؛
9. Conclusion.

## مراجع داخلی پروژه

- [مزیت‌های پروژه برای زبان فارسی](../docs/PERSIAN_RAG_ADVANTAGES_FA.md)
- [کارت مجموعهٔ ۴۰صفحه‌ای](datasets/pars_ingest_test_v1.DATASET_CARD.md)
- [راهنمای annotation](ANNOTATION_UI_GUIDE_FA.md)
- [راهنمای evaluation](README.md)
- [گزارش human-gold](annotation/pdf_parser_pilot_v1/gold/readiness_report.md)
- [گزارش ۲۷ صفحهٔ AI-reviewed](annotation/pars_ingest_test_v1/ai_reviewed_27/README_FA.md)
