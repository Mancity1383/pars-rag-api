# فایل‌های عمومی آزمون Spreadsheet

این پوشه شامل دو workbook عمومی کوچک برای smoke test واقعی ingestion و
Text-to-SQL است. این فایل‌ها دادهٔ مشتری یا دادهٔ خصوصی نیستند.

## Microsoft Financial Sample

- فایل: `microsoft_financial_sample.xlsx`
- منبع: [Microsoft Learn](https://learn.microsoft.com/ga-ie/power-bi/create-reports/sample-financial-download)
- اندازه: ۸۳٬۴۱۸ بایت
- ساختار: یک sheet، ۷۰۰ ردیف داده و ۱۶ ستون
- SHA-256:
  `c3f17156ab7c192571ecfc742e88c16a4b7243a4d4b4a420fcb68dec44e10196`

صفحهٔ منبع این workbook را به‌عنوان نمونهٔ مالی شامل فروش و سود به تفکیک segment
و country معرفی می‌کند. هنگام انتشار مجدد، شرایط استفادهٔ Microsoft و صفحهٔ منبع
را بررسی کنید.

## UCI Concrete Compressive Strength

- فایل: `uci_concrete_compressive_strength.xls`
- منبع: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/165/concrete-compressive-strength)
- DOI: [10.24432/C5PK67](https://doi.org/10.24432/C5PK67)
- مجوز اعلام‌شده در UCI: CC BY 4.0
- اندازه: ۱۲۴٬۹۲۸ بایت
- ساختار: یک sheet، ۱٬۰۳۰ ردیف داده و ۹ ستون عددی
- SHA-256:
  `710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4`

## استفاده در آزمون

```powershell
py -3.12 scripts/smoke_api_spreadsheet_sql.py `
  --timeout 600 `
  --report tmp\spreadsheet_sql_20q_report.json
```

runner برای هر فایل project موقت می‌سازد، فایل را از API آپلود می‌کند، منتظر
ingestion می‌ماند، ۱۰ سؤال را اجرا می‌کند و در پایان project را حذف می‌کند.
نتیجهٔ ثبت‌شدهٔ آخرین اجرای تأییدشده در
[`evaluation/results/spreadsheet_text_to_sql_real_smoke.md`](../../evaluation/results/spreadsheet_text_to_sql_real_smoke.md)
قرار دارد.

