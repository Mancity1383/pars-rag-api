# مزیت‌های Pars RAG برای اسناد فارسی و فارسی–انگلیسی

## جمع‌بندی کوتاه

مزیت اصلی این پروژه «داشتن یک چت‌بات فارسی دیگر» نیست. Pars RAG یک زنجیرهٔ
یکپارچه برای ورود، جست‌وجو و پاسخ‌گویی از اسناد واقعی سازمانی است؛ اسنادی که
ممکن است PDF متنی یا اسکن‌شده، راست‌به‌چپ، دوزبانه، چندستونه، جدول‌محور یا
دارای OCR خراب باشند.

تمایز فنی مهم پروژه این است که پیش از استخراج، وضعیت هر صفحه را ارزیابی
می‌کند و هزینهٔ parserهای سنگین را فقط برای صفحه‌های لازم می‌پردازد. سپس
ساختار و منشأ شواهد را تا سطح chunk و citation نگه می‌دارد. بنابراین هدف،
بهبود هم‌زمان کیفیت شواهد، قابلیت استناد و هزینهٔ ingestion است؛ نه صرفاً
افزایش امتیاز یک مدل زبانی.

این سند ادعای «بهترین RAG فارسی» ندارد. هر مزیت به قابلیت موجود در مخزن
محدود است و بخش [مرز شواهد](#مرز-شواهد-فعلی) روشن می‌کند چه چیزهایی هنوز به
آزمایش مقاله‌ای نیاز دارند.

## مشکلات ویژه‌ای که پروژه پوشش می‌دهد

| مسئلهٔ رایج | رفتار Pars RAG | ارزش عملی |
|---|---|---|
| حروف عربی/فارسی، نیم‌فاصله، ارقام و نشانه‌ها | normalization مشترک و کنترل‌شده در ingestion و retrieval | یک واژه با شکل‌های `ي/ی` یا `ك/ک` بی‌دلیل به چند کلید جست‌وجو تبدیل نمی‌شود. |
| متن راست‌به‌چپ و PDF دوزبانه | حفظ متن منطقی، ویژگی‌های RTL و مرتب‌سازی هندسی صفحه | احتمال وارونه‌شدن قطعات فارسی یا به‌هم‌ریختن فارسی و انگلیسی کمتر می‌شود. |
| PDF اسکن یا text layer خراب | تشخیص ارزان صفحه و انتقال محافظه‌کارانه به OCR/fallback | صفحهٔ بی‌متن به اشتباه «ساده» فرض نمی‌شود. |
| جدول، فرم، شکل و چند ستون | escalation انتخابی به layout parser و کنترل پس از parse | ترتیب خواندن و رابطهٔ caption/جدول بهتر از استخراج متن تخت حفظ می‌شود. |
| هزینهٔ بالای OCR و layout model | سقف سخت بودجه در سطح صفحه و ثبت parser انتخاب‌شده | مدل سنگین روی تمام PDF اجرا نمی‌شود و هزینه قابل ممیزی است. |
| chunkهای جداشده از ساختار | chunking سلسله‌مراتبی، section-aware و نگهداری source page | retrieval می‌تواند متن را همراه با عنوان، والد و صفحهٔ اصلی برگرداند. |
| ضعف یک نوع جست‌وجو | جست‌وجوی hybrid با BM25s و بردار، سپس reranker اجباری | شناسه‌ها و عبارت‌های دقیق در کنار شباهت معنایی پوشش داده می‌شوند. |
| پاسخ بدون پشتوانه | context budget، citation metadata و verifier در سطح claim | ادعاهای بی‌پشتوانه می‌توانند رد یا به پاسخ محتاطانه تبدیل شوند. |
| فایل‌های Excel سازمانی | ingestion جدولی و Text-to-SQL محدودشده به سند با provenance سطرها | پرسش تحلیلی فقط به تبدیل workbook به متن خام وابسته نیست. |

## مسیر پردازش متمایز پروژه

```mermaid
flowchart LR
    P["صفحهٔ PDF"] --> C["GlyphRush + PyMuPDF\nویژگی‌های ارزان"]
    C -->|"ساده و مطمئن"| N["native_fast"]
    C -->|"جدول/فرم/چندستون"| L["layout"]
    C -->|"اسکن یا متن خراب"| F["OCR / fallback"]
    C -->|"نامطمئن"| V["PP-DocLayout-S"]
    V --> N
    V --> L
    N --> Q["کنترل کیفیت و rollback"]
    L --> Q
    F --> Q
    Q --> H["chunk ساختارآگاه + provenance"]
    H --> R["Hybrid retrieval + reranker"]
    R --> A["پاسخ + citation verifier"]
```

نکتهٔ متمایز این flow، استفاده از یک parser جدید و اختصاصی نیست؛ ارزش پروژه
در تصمیم‌گیری صفحه‌ای، تخصیص بودجه، کنترل خروجی و اتصال این تصمیم به کیفیت
نهایی RAG است.

## مقایسهٔ منصفانه با گزینه‌های شناخته‌شده

علامت «وابسته به پیکربندی» یعنی چارچوب رقیب می‌تواند آن قابلیت را با اتصال
ابزارهای دیگر فراهم کند، اما آن مسیر، رفتار پیش‌فرض و یکپارچهٔ قابل مشاهده در
Pars RAG نیست.

| قابلیت | Pars RAG | PersianRAG / پژوهش Matina | RAGFlow | چارچوب‌های عمومی RAG |
|---|---|---|---|---|
| تمرکز مستقیم بر PDF سازمانی فارسی–انگلیسی | بله | تمرکز اصلی بر RAG و مدل/embedding فارسی | عمومی و چندزبانه | وابسته به پیکربندی |
| انتخاب parser در سطح صفحه با سقف هزینه | در کد موجود است | گزارش نشده | parser و templateهای متعدد دارد، نه همین سیاست پژوهشی | معمولاً باید ساخته شود |
| تشخیص محافظه‌کارانهٔ scan/RTL/layout | یکپارچه | خارج از سهم اصلی مقالات | parsing قوی و عمومی | وابسته به connector/parser |
| verifier و rollback پس از parse | موجود | گزارش نشده | workflow قابل تنظیم | معمولاً سفارشی |
| حفظ source-page تا citation | موجود | ارزیابی RAG فارسی | citation در محصول موجود است | وابسته به پیاده‌سازی |
| BM25s + vector + reranker اجباری | موجود | روش‌های retrieval فارسی ارزیابی شده‌اند | hybrid retrieval/reranking دارد | قابل ساخت |
| Text-to-SQL برای workbook با provenance | موجود | هدف اصلی نیست | قابلیت‌های گسترده‌تر دانشی دارد | معمولاً افزونهٔ جداگانه |
| بلوغ اکوسیستم، connector و UI | محدودتر | نمونهٔ پژوهشی | بسیار قوی‌تر | معمولاً قوی‌تر |
| شواهد مقاله‌ای منتشرشده | هنوز تکمیل نشده | بله | محصول/پروژهٔ متن‌باز بالغ | بسته به پروژه |

### نسبت با پژوهش‌های فارسی

- **PersianRAG** مسائل پیش‌پردازش، embedding، retrieval، prompt، generation و
  ارزیابی فارسی را به‌طور مستقیم مطالعه می‌کند. Pars RAG در وضعیت فعلی از نظر
  انتشار علمی عقب‌تر است، اما سؤال متفاوت و باریک‌تری دارد: کیفیت و هزینهٔ
  parsing صفحه‌ای برای PDFهای ناهمگن سازمانی.
- پژوهش **Matina/MatinaSRoberta در LREC 2026** مدل‌های فارسی و تنظیمات RAG را
  روی سه حوزه، از جمله گزارش‌های سازمانی، ارزیابی کرده است. این نتیجه نشان
  می‌دهد baseline embedding فارسی باید در مقاله جدی گرفته شود؛ contribution
  این پروژه نباید «اولین RAG سازمانی فارسی» معرفی شود.
- **FaMTEB** یک benchmark بزرگ embedding فارسی است. پروژه از دادهٔ retrieval
  فارسی برای benchmark محلی استفاده کرده، اما این جایگزین ارزیابی parsing و
  citation روی PDFهای پروژه نیست.

### نسبت با RAGFlow و چارچوب‌های عمومی

RAGFlow در parsing اسناد، templateهای chunking، citation، connectorها، UI و
عملیات محصول بالغ‌تر و گسترده‌تر است. Pars RAG وقتی انتخاب بهتری است که کنترل
دقیق روی Oracle، مسیر ورود PDF فارسی–انگلیسی، سیاست fail-closed، هزینهٔ
صفحه‌ای و trace پژوهشی لازم باشد. برای تیمی که connectorهای فراوان، UI آماده
و اکوسیستم بزرگ را مهم‌تر از این کنترل‌ها می‌داند، RAGFlow یا چارچوب عمومی
می‌تواند گزینهٔ مناسب‌تری باشد.

## مزیت‌های قابل دفاع امروز

موارد زیر را می‌توان از روی کد و artifactهای مخزن بررسی کرد:

1. سه route روشن `native_fast`، `layout` و `fallback` با escalation تصویری
   انتخابی وجود دارد.
2. سقف بودجهٔ page upgrade، parser provenance و verifier/rollback در ingestion
   پیاده‌سازی شده‌اند.
3. ingestion انتخاب OCR، PDF، تصویر، کد و spreadsheet را پوشش می‌دهد.
4. chunking ساختاری، hybrid retrieval، reranker، context budgeting و citation
   verification در یک pipeline واحد قرار دارند.
5. مجموعهٔ ثابت ۴۰صفحه‌ای و گزارش‌های پایلوت برای تکرار آزمایش‌ها موجودند.

## مرز شواهد فعلی

- نتیجهٔ routing فعلی بر ۱۳ صفحهٔ دشوار با یک annotator انسانی است؛ پس
  population accuracy یا برتری آماری را ثابت نمی‌کند.
- ۲۷ صفحهٔ دیگر `ai_reviewed_silver` هستند، نه human gold. متن ۹ صفحهٔ اسکن
  برای CER/WER مرجع انسانی قطعی نیست.
- امتیاز utility در پایلوت parser یک proxy داخلی است و نباید accuracy نامیده
  شود.
- هنوز آزمایش نهایی matched-budget که ingestionهای مختلف را با retrieval،
  generation context و generator کاملاً یکسان مقایسه کند اجرا نشده است.
- بنابراین عبارت‌های «بهترین»، «state of the art» و «بهبود معنادار» فقط پس از
  اجرای protocol مقاله و گزارش confidence interval مجازند.

## چه زمانی این پروژه انتخاب مناسبی است؟

این پروژه برای سازمانی مناسب‌تر است که PDFهای فارسی یا دوزبانه، Oracle، نیاز
به استناد صفحه‌ای، اسناد اسکن/جدول‌محور و محدودیت هزینهٔ OCR/layout دارد. برای
دموی کوچک متنی، پایگاه دانش فقط انگلیسی، یا تیمی که UI و connector آماده را
بر کنترل ingestion ترجیح می‌دهد، یک چارچوب سبک‌تر یا RAGFlow احتمالاً هزینهٔ
راه‌اندازی کمتری خواهد داشت.

## منابع معتبر برای مقایسه

- [PersianRAG (2024)](https://arxiv.org/abs/2411.02832)
- [Advancing Retrieval-Augmented Generation for Persian، LREC 2026](https://aclanthology.org/2026.lrec-1.580/)
- [FaMTEB، Findings of EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.614/)
- [AdaParse، MLSys 2025](https://proceedings.mlsys.org/paper_files/paper/2025/hash/678773d96b5822e93348aeb5c80d4dc5-Abstract-Conference.html)
- [OmniDocBench، CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Ouyang_OmniDocBench_Benchmarking_Diverse_PDF_Document_Parsing_with_Comprehensive_Annotations_CVPR_2025_paper.html)
- [VDocRAG، CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Tanaka_VDocRAG_Retrieval-Augmented_Generation_over_Visually-Rich_Documents_CVPR_2025_paper.html)
- [مستندات رسمی RAGFlow](https://github.com/infiniflow/ragflow/blob/main/docs/guides/dataset/configure_knowledge_base.md)
- [نمونهٔ متن‌باز Persian RAG System](https://github.com/mehdighelich1379/persian-rag-system)
- [نمونهٔ متن‌باز Persian News RAG](https://github.com/aramiracle/persian-rag)

برای طراحی مقاله، اعداد دقیق و کارهای باقی‌مانده، سند
[پژوهش Parser Router](../evaluation/PARSING_ROUTER_RESEARCH_2026.md) مرجع اصلی
است.
