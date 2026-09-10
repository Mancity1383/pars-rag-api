# بازبینی citation verification — ۲۰۲۶-۰۹-۱۰

دامنه: `citation_verifier.py`، `citation_nli.py`، قرارداد و fallback در
`grounded_prompt.py`، تولید metadata/excerpt در `context_builder.py`،
normalization، identifier extraction، تنظیمات مرتبط در کد و تست‌های grounding.
تغییری در retrieval، داده، وزن مدل، credential، فایل تنظیم محلی یا API عمومی
داده نشده است؛ امضای توابع عمومی ثابت مانده و فقط metadata صفحه به span افزوده شده است.
commit و push انجام نشده‌اند.

## ایرادهای نسخهٔ قبل از اصلاح

شماره‌خط‌های این جدول مربوط به نسخهٔ اولیهٔ بررسی‌شده‌اند؛ محل فعلی تابع ممکن است جابه‌جا شده باشد.

| محل اولیه | ایراد قابل بازتولید | اصلاح و پوشش |
|---|---|---|
| `citation_verifier.py:724–729` | premise از کل excerpt ساخته می‌شد؛ quote نامرتبط کنار جملهٔ پشتیبان تأیید می‌شد. | NLI و قواعد پشتیبانی فقط quoteهای انتخاب‌شده را ارزیابی می‌کنند؛ context فقط برای veto نفیِ بریده‌شده حفظ شده است. تست مستقیم و parser، همراه کنترل ورودی واقعی scorer. |
| `citation_verifier.py:569–573` | locator صریح chunk/page/excerpt/start/end نادیده گرفته می‌شد. | locatorها باید با evidence واقعی سازگار باشند. quote ناموجود، source ساختگی و صفحهٔ اشتباه رد می‌شوند. |
| `citation_verifier.py:273–300` | strip کردن excerpt مبنای offset را تغییر می‌داد؛ dedup صرفاً بر اساس متن، نسخهٔ همسان در chunk دیگری را حذف می‌کرد. | متن اصلی و provenance هر excerpt حفظ می‌شود؛ page به metadata span اضافه شده است. |
| `citation_verifier.py:327–332` | `-12` به `12` و `1.5` به `5` تبدیل می‌شد؛ `Dr. Smith` شکسته می‌شد؛ نقطه‌ویرگول فارسی/انگلیسی claimها را جدا نمی‌کرد. | حذف bullet نیازمند فاصله است؛ عنوان‌های رایج محافظت می‌شوند؛ segmentation نقطه‌ویرگول با قرارداد attribution سازگار شده است. |
| `citation_verifier.py:472–487` | bag-of-words می‌توانست `Alice hired Bob` و `Bob hired Alice`، و نمونهٔ فارسی، را یکسان بپذیرد. | fallback lexical ترتیب و حضور همهٔ واژه‌های محتوایی را بررسی می‌کند. |
| `citation_verifier.py:462–469` | بررسی مدل واقعی نشان داد NLI نیز جابه‌جایی `Alice/Bob` را با entailment حدود ۰٫۸۴ تأیید می‌کند. | برای روابط فعال و صریح شخص/فعل/شخص در الگوهای محدود فارسی و انگلیسی، تضاد نقش مستقل از NLI رد می‌شود؛ تست NLI پراعتماد و حفظ paraphrase مجهول اضافه شد. |
| `citation_verifier.py:644` | NLI اختیاری می‌توانست neutral را به دلیل overlap تأیید کند. | با نمرهٔ معتبر، ادعای غیرعیناً‌یکسان باید entailment لازم را داشته باشد؛ neutral برنده تأیید نمی‌شود. |
| `citation_verifier.py:606–645` | threshold نامعتبر بدون رد ورودی اعمال می‌شد؛ boolean و مجموع احتمال نامعتبر پذیرفته می‌شد. | اعتبارسنجی finite/range/type/sum؛ margin نسبت به بزرگ‌ترین احتمال رقیب؛ تست مرز threshold، neutral، contradiction و NaN/Inf. |
| `citation_verifier.py:388–418` | `Revenue grew by 20 percent` در برابر `Revenue increased by 20 percent` حتی با NLI قوی رد می‌شد. | واژه‌های جهت تغییر، attribute عدد محسوب نمی‌شوند؛ کنترل تضاد جهت و جابه‌جایی مقدار حفظ شده است. |
| `citation_verifier.py:980–995` | تعداد نمرهٔ اشتباه در inference به exception در zip می‌رسید. | خروجی ناقص/اضافی fail-closed است و به fallback معتبر جا زده نمی‌شود. |
| `citation_verifier.py:811–864` و `1019` | مسیر legacy span برنمی‌گرداند؛ ادعاهای تکراری در fallback inference attribution تکراری می‌ساختند. | legacy اکنون quote/offset/page واقعی دارد؛ تکرار جمله offset مستقل و mapping مشترک معتبر دارد. |
| `citation_verifier.py:789–805` | از entailment مجموع شواهد، پشتیبانی همهٔ citationها نتیجه گرفته می‌شد؛ صفحهٔ نامرتبط می‌توانست همراه شاهد معتبر پذیرفته شود. | علاوه بر تأیید مشترک، هر span باید دست‌کم یک جزء claim را پشتیبانی کند. تست رد صفحهٔ اضافی و حفظ هر دو صفحهٔ واقعاً لازم. |
| `citation_nli.py:136–182` | load/inference و انتظار پشت اجرای مدل مهلت نداشتند. | مهلت داخلی ۱۰ ثانیه و حداکثر یک daemon worker فعال برای هر scorer؛ درخواست هم‌زمان هنگام اشغال scorer نتیجهٔ unavailable می‌گیرد. |
| `citation_nli.py:163` | truncation می‌توانست انتهای claim یا شاهد را حذف کند و همچنان نمره بدهد. | طول واقعی pair بررسی می‌شود؛ pair بیش‌ازحد مجاز بدون inference نتیجهٔ unavailable می‌گیرد. |

تغییر نام یک متغیر محلی در `_units` نیز خطای type-check را برطرف کرد؛ رفتار آن تابع تغییر نکرد.

## پوشش و اجرای تست

۴۷ تست اولیهٔ citation پاس شدند. مجموعهٔ اولیهٔ رگرسیون جدید روی نسخهٔ قبل،
۴۹ شکست و ۳۰ موفقیت داشت. اجرای نهایی چهار فایل مرتبط، با رگرسیون مدل واقعی و
کنترل نسبت‌دادن عدد به حداکثر/حداقل، **۲۰۷ تست موفق** داشت:

```text
python -m pytest tests/test_citation_verifier.py tests/test_citation_nli.py tests/test_citation_verification_regressions.py tests/test_table_grounding.py --run-integration -q -p no:cacheprovider --tb=short
```

Ruff و mypy روی دو فایل production و Ruff روی فایل‌های تست تغییریافته پاس شدند؛
`git diff --check` نیز پاس شد. mypy در پوشهٔ موقت workspace اجرا شد و dependency/config
پروژه تغییر نکرد؛ ابزار و cache موقت اختصاصی پس از بررسی پاک شدند.
تنها هشدار اجرای نهایی، DeprecationWarning کتابخانهٔ dateutil بود.
تست کل پروژه اجرا نشد.

سناریوها شامل فارسی، انگلیسی، mixed-language، ترجمه در هر دو جهت، paraphrase شدید،
عدد منفی/اعشاری، درصد، تاریخ جابه‌جاشده، نام اشخاص، نفی، numerical contradiction،
چند claim، چند منبع، unsupported claim، source ساختگی، صفحهٔ اشتباه، locator و offset،
model missing/crash/timeout و ورودی بلند هستند.

تست‌های unit تصمیم‌گیری و integration اتصال parser، verifier و adapter را با scorerهای
کنترل‌شده می‌سنجند. این تست‌ها به‌تنهایی benchmark کیفیت زبانی مدل واقعی نیستند.

## بررسی محدود مدل محلی واقعی

مدل موجود `models/citation-nli/multilingual-MiniLMv2-L6-mnli-xnli` با CPU و
`local_files_only=True`، بدون دانلود یا تغییر مدل، روی هشت pair اجرا شد.
بارگذاری سرد ابتدا از مهلت ۱۰ ثانیه عبور کرد؛ worker در پس‌زمینه بارگذاری را تمام کرد
و فراخوانی بعدی موفق شد. این رفتار timeout/fallback در محیط واقعی نیز مشاهده شد.

| سناریو | entailment | neutral | contradiction | مشاهده |
|---|---:|---:|---:|---|
| paraphrase شدید انگلیسی | 0.9440 | 0.0495 | 0.0065 | تأیید |
| evidence انگلیسی → پاسخ فارسی | 0.9915 | 0.0046 | 0.0039 | تأیید |
| evidence فارسی → پاسخ انگلیسی | 0.9763 | 0.0101 | 0.0135 | تأیید |
| paraphrase فارسی | 0.9882 | 0.0104 | 0.0014 | تأیید |
| mixed-language | 0.9793 | 0.0187 | 0.0019 | تأیید |
| ۱۲ در evidence، ۹۹ در claim | 0.6354 | 0.0341 | 0.3305 | رد توسط verifier |
| جابه‌جایی Alice و Bob | 0.8405 | 0.0336 | 0.1258 | خطای مدل و تأیید اشتباه پیش از veto جدید؛ تست رگرسیون با همین نمره اکنون رد صحیح را تأیید می‌کند |
| claim نامرتبط | 0.0013 | 0.9140 | 0.0847 | رد |

این هشت مثال، نمونهٔ اکتشافی‌اند و برآورد آماری accuracy یا calibration نیستند.

## محدودیت‌ها و معنای نمره‌ها

- `entailment` و `contradiction` خروجی احتمالی مدل‌اند، نه confidence کالیبره‌شدهٔ صحت پاسخ.
  thresholdهای پیش‌فرض تغییر نکرده‌اند؛ کالیبراسیون فارسی/انگلیسی/cross-lingual به مجموعهٔ
  برچسب‌خوردهٔ مستقل نیاز دارد. برای claim چندشاهدی، نمرهٔ ثبت‌شده مربوط به quoteهای مشترک است.
- fallback حالت `semantic_required=True` هنگام نبود مدل، خطا یا timeout فقط با equivalence
  قطعی و عبور از hard constraints تأیید می‌کند؛ نمرهٔ مصنوعی تولید نمی‌شود. حالت اختیاری
  lexical همچنان heuristic است و اثبات عمومی entailment نیست؛ حفظ آن به معنی تضمین همهٔ
  روابط، قیدهای احتمالی، شرط‌ها یا نقل‌قول‌های تو‌در‌تو نیست.
- segmentation یک parser کامل گزاره‌های منطقی نیست. abbreviationهای نامعمول، ضمیرها،
  حذف فعل/فاعل، فهرست‌ها، نفی چندلایه و ساختارهای مرکب پیچیده ممکن است نیازمند تحلیل زبانی
  دقیق‌تر باشند. کنترل سهم هر span ممکن است synthesis معتبر اما غیرقابل‌تفکیک را محافظه‌کارانه رد کند.
  veto نقش اشخاص نیز عمداً محدود به چند ساختار روشن است و NER/coreference/semantic-role-labeling عمومی نیست.
- ترجمهٔ اسامی، هم‌ارزی تقویم‌ها و تاریخ‌های نوشتاری، تبدیل واحد، عددهای نوشته‌شده با حروف
  و اتصال مقدار به attribute در paraphrase یا cross-lingual هنوز تضمین عمومی ندارند.
  به‌خصوص وقتی همهٔ اعداد در هر دو متن حاضرند، درستی نسبت‌دادن آن‌ها در دو زبان به NLI وابسته است.
- اتصال quote به source/chunk/page با metadata ورودی بررسی می‌شود. اگر ingestion/OCR از ابتدا
  متن یا شمارهٔ صفحه را اشتباه تولید کرده باشد، این لایه نمی‌تواند صحت PDF اصلی را اثبات کند.
  یک excerpt چندصفحه‌ای نیز بدون mapping مستقل page-to-offset، صفحهٔ دقیق هر حرف را مشخص نمی‌کند.
- timeout، thread/native inference را به‌زور متوقف نمی‌کند؛ فقط انتظار درخواست را محدود
  و از انباشت worker جلوگیری می‌کند. call متوقف‌شده ممکن است تا اتمام همچنان منابع مصرف کند.
  crash سطح process یا native runtime به process isolation/supervisor نیاز دارد.
- طول بیش‌ازحد مجاز fail-closed است؛ این اصلاح windowing یا مدل long-context اضافه نمی‌کند.
  startup سرد یا بار هم‌زمان ممکن است باعث fallback و کاهش availability شود.

هیچ ادعای تضمین صددرصدی entailment، عدم false reject یا صحت cross-lingual از این تست‌ها نتیجه نمی‌شود.
