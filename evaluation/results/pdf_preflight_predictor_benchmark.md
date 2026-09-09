# گزارش canonical ارزیابی PDF preflight predictor

این فایل تنها گزارش نگهداری‌شده برای اجرای فعلی predictor صفحه‌ای است. تاریخچهٔ
مرحلهٔ pdf-inspector و GlyphRush قدیمی در
[`../PARSING_ROUTER_RESEARCH_2026.md`](../PARSING_ROUTER_RESEARCH_2026.md)
ثبت شده است.

## نتیجهٔ فعلی

برندهٔ production pilot: **GlyphRush + PP-DocLayout-S cascade**، به‌دلیل
کمترین cost-sensitive routing loss و حذف under-route روی gold موجود.

دادهٔ ارزیابی route:
`evaluation/annotation/pdf_parser_pilot_v1/gold/annotator_a.gold.jsonl`

## نتیجهٔ اجرای فعلی

این اجرا یک pass اندازه‌گیری‌شده روی ۳۲ PDF و ۲٬۱۲۰ صفحه داشته است.

| Backend | Exact روی ۱۳ Gold | Under | Over | Weighted loss | Vision pages | Median ms/page | P95 ms/page |
|---|---:|---:|---:|---:|---:|---:|---:|
| GlyphRush اصلاح‌شده | 53.8% | 1 | 5 | 9 | 0 | 6.629 | 28.653 |
| GlyphRush + PP-DocLayout-S | 84.6% | 0 | 2 | 2 | 79 (3.7%) | 50.180 | 126.754 |

cascade روی ۱۱ صفحه از ۱۳ صفحه route دقیق داد و under-route نداشت. دو خطای
باقی‌مانده تصمیم محافظه‌کارانهٔ `layout -> fallback` برای فرم‌های تصویری
بودند. visual model فقط روی ۷۹ صفحه از ۲٬۱۲۰ صفحه اجرا شد.

## قانون انتخاب

- هر یک سطح under-route، چهار واحد جریمه دارد.
- هر یک سطح over-route، یک واحد جریمه دارد.
- کمترین weighted loss برنده است.
- اگر اختلاف loss حداکثر یک واحد باشد، median latency کمتر tie-break است.

این قانون عمداً خطای ناامن را پرهزینه‌تر از استفادهٔ محافظه‌کارانه از parser
سنگین می‌داند.

## محدودیت علمی

- route requirement فقط از ۱۳ صفحهٔ purposefully hard با یک annotation انسانی
  پذیرفته‌شده آمده است.
- هیچ نمونهٔ `native_fast` در همین human-gold وجود ندارد؛ بنابراین accuracy
  گزارش‌شده برآورد جمعیت corpus نیست.
- route accuracy دقت متن، جدول یا پاسخ RAG نیست.
- مرحلهٔ دوم فقط یک pass دارد و latency باید با ۳ تا ۵ اجرای warm و گزارش
  سخت‌افزار تکرار شود.
- برای مقاله باید ۴۰ صفحهٔ ثابت، metricهای reference-based و downstream QA
  استفاده شوند.

## بازتولید

```powershell
& '..\.venv-paddleocr\Scripts\python.exe' evaluation\scripts\benchmark_pdf_preflight_predictors.py `
  --backends glyphrush,cascade-pp-doclayout-s `
  --runs 3 `
  --output-json evaluation/results/pdf_preflight_predictor_benchmark.json `
  --output-markdown evaluation/results/pdf_preflight_predictor_benchmark.md
```

اجرای تازه، فایل Markdown را بازتولید می‌کند؛ پیش از commit باید نسخهٔ مدل،
device، dependencyها و مشخصات سخت‌افزار به metadata گزارش افزوده شوند.
