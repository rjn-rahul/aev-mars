# How to label the audit sheet

This check tests whether our automatic "supported by the evidence" judge agrees with people. It takes about 2 hours.

## Steps

1. Make your own copy of `audit_sheet.csv`, for example `audit_sheet_YOURNAME.csv`, and open it in Excel or Google Sheets.
2. **Don't open `audit_key_DO_NOT_OPEN.csv`.** It shows what the system decided, and seeing it would bias your labels.
3. For each row, read `sentence_to_check`, then read the `evidence`.
4. In the `label` column, write one letter:
   - **S** (supported): the evidence states this, or it clearly follows from what the evidence says.
   - **N** (not supported): the evidence doesn't say it, says something different, or the sentence adds facts, numbers or causes the evidence doesn't give.
   - **U** (unsure): only if you truly can't decide. Try to keep these under 10.
5. Use `note` for anything odd, such as a sentence that is partly supported.

## Rules

- Judge only against the evidence shown, not your own knowledge. A true fact the evidence doesn't contain is **N**.
- Ignore the claim's verdict. You're only checking this one sentence against the evidence.
- If a sentence is mostly supported but adds one unsupported detail, mark it **N**.
- Label alone. If two people label, don't discuss rows until both are finished.

When you're done, save the file as CSV in this folder and tell Claude.
