# گزارش مقایسه BM25 پروژه با rank-bm25 و bm25s

تاریخ اجرا: 2026-08-23  
Python: 3.12  
کتابخانه‌ها: `bm25s==0.3.10`، `rank-bm25==0.2.2`، `ir-measures==0.4.3`

## نتیجه اجرایی

BM25 پروژه از نظر کیفیت بازیابی با دو پیاده‌سازی مرجع هم‌سطح است. در هیچ‌کدام
از دو مجموعه استاندارد، اختلاف nDCG@10 یا Recall@100 نسبت به `rank-bm25` یا
`bm25s` از نظر آماری معنادار نبود. مزیت اصلی کد پروژه tokenizer فارسی و کانال
شناسه است، نه تفاوت فرمول scoring.

`bm25s` با دریافت دقیقاً همان tokenهای پروژه، query retrieval را بین 7.77 تا
16.11 برابر سریع‌تر انجام داد و اندازه تخمینی index آن حدود 61 تا 62 درصد کمتر
بود. این برتری فقط زمانی در production قابل استفاده است که sparse index به
ازای project/revision ساخته و cache یا persist شود. ساخت دوباره index در هر
request سود query-time را تقریباً از بین می‌برد، زیرا tokenizer فارسی بخش غالب
زمان indexing است.

## پروتکل

- مجموعه‌های استاندارد: BEIR SciFact و BEIR NFCorpus با qrels رسمی test.
- مجموعه اختصاصی: 5000 سند و 600 query کاملاً مصنوعی و بدون داده شرکتی.
- مقایسه کنترل‌شده: هر سه engine دقیقاً از
  `tokenize_preserving_identifiers` پروژه استفاده کردند.
- تنظیمات: `k1=1.5` و `b=0.75`؛ پروژه `k3=8`؛ روش bm25s برابر `lucene`.
- عمق retrieval: 100 سند.
- اجرای هر engine در process مستقل و محدود به یک CPU core.
- 10 query برای warm-up؛ پنج تکرار query در BEIR و سه تکرار در identifier suite.
- metricها با `ir-measures` و backend سازگار با `trec_eval` محاسبه شدند.
- بازه اطمینان: bootstrap روی queryها، 10000 نمونه و CI صدک 95٪.
- آزمون اختلاف: paired randomization دوطرفه با 10000 permutation.

Metricهای اصلی:

- `nDCG@10`: کیفیت و ترتیب نتایج ابتدای ranking.
- `Recall@100`: پوشش اسناد relevant در candidate pool.
- `RR@10`: رتبه اولین سند relevant.
- `AP@100`: دقت تجمعی ranking تا عمق 100.

## نتایج SciFact

5183 سند و 300 query ارزیابی شدند.

| سیستم | nDCG@10 | Recall@100 | RR@10 | AP@100 | QPS | p50 ms | p95 ms | Index MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 پروژه | 0.635214 | 0.860889 | 0.598536 | 0.596453 | 56.62 | 16.234 | 30.124 | 30.94 |
| rank-bm25 | 0.632593 | 0.861889 | 0.597242 | 0.593487 | 55.09 | 16.723 | 32.843 | 23.20 |
| bm25s Lucene | 0.634410 | 0.860889 | 0.599480 | 0.596418 | 912.13 | 0.964 | 1.875 | 11.77 |

- CI 95٪ برای nDCG@10 پروژه: `[0.588493, 0.680002]`.
- اختلاف پروژه منهای rank-bm25 در nDCG@10: `+0.002621`، با `p=0.3112`.
- اختلاف پروژه منهای bm25s در nDCG@10: `+0.000804`، با `p=0.6280`.
- bm25s از نظر QPS برابر `16.11×` سریع‌تر از پروژه بود.

## نتایج NFCorpus

3633 سند و 323 query ارزیابی شدند.

| سیستم | nDCG@10 | Recall@100 | RR@10 | AP@100 | QPS | p50 ms | p95 ms | Index MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 پروژه | 0.283837 | 0.223711 | 0.487073 | 0.120242 | 193.64 | 4.697 | 9.301 | 23.38 |
| rank-bm25 | 0.283920 | 0.223420 | 0.488191 | 0.119860 | 269.29 | 3.116 | 7.564 | 17.62 |
| bm25s Lucene | 0.284239 | 0.221320 | 0.485525 | 0.120632 | 1505.19 | 0.582 | 1.153 | 9.11 |

- CI 95٪ برای nDCG@10 پروژه: `[0.252086, 0.317656]`.
- اختلاف پروژه منهای rank-bm25 در nDCG@10: `-0.000083`، با `p=0.9270`.
- اختلاف پروژه منهای bm25s در nDCG@10: `-0.000402`، با `p=1.0`.
- اختلاف Recall@100 پروژه نسبت به bm25s برابر `+0.002392` بود، اما در سطح
  0.05 معنادار نبود (`p=0.0912`).
- bm25s از نظر QPS برابر `7.77×` سریع‌تر از پروژه بود.

## نتایج edge case شناسه

شش slice با تعداد برابر آزمایش شدند: exact ASCII، رقم فارسی، lowercase، جستجوی
جزئی بدون delimiter، delimiter جایگزین و punctuation انتهایی.

| سیستم | Tokenizer | nDCG@10 | Recall@100 | QPS | p95 ms |
|---|---|---:|---:|---:|---:|
| BM25 پروژه | tokenizer پروژه | 1.000000 | 1.000000 | 74.53 | 20.702 |
| rank-bm25 | tokenizer پروژه | 1.000000 | 1.000000 | 183.48 | 7.672 |
| bm25s Lucene | tokenizer پروژه | 1.000000 | 1.000000 | 1104.85 | 1.692 |
| rank-bm25 | whitespace معمول | 0.333835 | 0.348333 | 344.95 | 4.860 |
| bm25s | tokenizer پیش‌فرض | 0.835000 | 0.838333 | 2882.71 | 0.546 |

BM25 پروژه در هر شش slice به nDCG@10، Recall@100، RR@10 و AP@100 برابر
`1.0` رسید. قبل از اصلاح نهایی، punctuation انتهایی مانند
`CTR-1400-00000.` به‌اشتباه بخشی از identifier محسوب می‌شد. benchmark این bug
را آشکار کرد و regression test آن اضافه شد.

وقتی tokenizer پروژه به rank-bm25 و bm25s داده شد، آن‌ها نیز کیفیت کامل گرفتند.
این ablation نشان می‌دهد کانال dual-granularity پروژه مفید است:

- exact token کامل یک بار وارد index می‌شود؛
- اجزای lexical برای partial matching باقی می‌مانند؛
- aliasهای canonical تکراری term frequency را افزایش نمی‌دهند؛
- رقم فارسی/لاتین و punctuation انتهایی canonical می‌شوند.

## زمان indexing و حافظه

در SciFact، زمان کل indexing پروژه، rank-bm25 و bm25s به‌ترتیب 42.885، 41.786
و 40.515 ثانیه بود. خود ساخت engine برای rank-bm25 و bm25s فقط 0.901 و 1.228
ثانیه طول کشید؛ حدود 39 تا 41 ثانیه صرف tokenizer پروژه شد.

در NFCorpus نیز زمان کل 32.653، 31.581 و 33.544 ثانیه بود و ساخت engineهای
rank-bm25 و bm25s به‌ترتیب فقط 0.649 و 1.149 ثانیه زمان برد.

`estimated_index_mb` اندازه عمیق ساختارهای index است. RSS مطلق process به دلیل
dependencyهای سنگین پروژه نزدیک یک گیگابایت بود و معیار مناسبی برای خود BM25
نیست. RSS delta نیز token list موقت را در حافظه نگه می‌دارد؛ بنابراین برای
مقایسه ساختار پایدار index، ستون Index MB قابل اتکاتر است.

## تصمیم پیشنهادی

بهترین معماری این است:

1. tokenizer و identifier channel فعلی پروژه بدون تغییر حفظ شود؛
2. scorer داخلی با backend اختیاری bm25s Lucene جایگزین شود؛
3. sparse index به‌ازای `project_id + index_revision` cache/persist شود؛
4. ingestion، ویرایش chunk، حذف فایل و تغییر searchable flag باعث invalidation شود؛
5. fallback فعلی BM25 پایتونی برای نبود index یا خرابی load باقی بماند؛
6. قبل از rollout، benchmark روی داده واقعی evaluation پروژه اجرا شود.

جایگزینی مستقیم `BM25Okapi` با bm25s داخل تابعی که در هر request index را از نو
می‌سازد توصیه نمی‌شود. سود bm25s مربوط به eager sparse scoring در query-time است
و نیازمند reuse کردن index است.

## محدودیت‌ها

- این اجرا شامل دو dataset کوچک/متوسط BEIR بود و میانگین کل BEIR محسوب نمی‌شود.
- identifier suite مصنوعی است و مکمل benchmark استاندارد است، نه جایگزین آن.
- MIRACL-fa بیش از دو میلیون passage دارد؛ اجرای رسمی آن برای rank-bm25 به زمان
  و حافظه بسیار بیشتری نیاز دارد و در این دور اجرا نشد.
- زمان indexing یک مشاهده مستقل برای هر process است؛ latency بر اساس چند تکرار
  و صدها query محاسبه شده است.

## منابع روش‌شناسی

- [BM25S technical report](https://arxiv.org/abs/2407.03618)
- [BM25S official repository and benchmark methodology](https://github.com/xhluca/bm25s)
- [BEIR benchmark paper](https://arxiv.org/abs/2104.08663)
- [BEIR official metrics](https://github.com/beir-cellar/beir/wiki/Metrics-available)
- [MIRACL paper](https://arxiv.org/abs/2210.09984)
- [MIRACL official repository](https://github.com/project-miracl/miracl)
- [ir-measures paper](https://arxiv.org/abs/2111.13466)
- [NIST trec_eval](https://github.com/usnistgov/trec_eval)
- [rank-bm25 official repository](https://github.com/dorianbrown/rank_bm25)

