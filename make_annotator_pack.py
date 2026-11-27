"""Builds the second-round human check for two independent annotators (not authors). Review points C and B.
Part 1: the same 150 blind sentences Annotator 1 (an author) labelled (AEV_MARS_human_audit/audit_sheet.csv), so agreement among three people
        can be measured on identical items.
Part 2: 40 pruned explanations from the unseen PubHealth claims (10 per method, seed 46), each shown before and after pruning,
        rated for whether the shortened text still explains the verdict. Method and gate scores are kept in a separate key.
Usage: python make_annotator_pack.py        Writes AEV_MARS_human_audit_round2/."""
import csv, json, os, random, re
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

OUT = "AEV_MARS_human_audit_round2"
os.makedirs(OUT, exist_ok=True)
src = open("AEV_MARS_robustness_check.py", encoding="utf-8").read()
helpers = {"re": re}
exec(src[src.index("_META_START ="):src.index("def evidence_windows")], helpers)
reasoning_sentences = helpers["reasoning_sentences"]


def original_wording(text):
    """The same sentences reasoning_sentences checks, but as the model wrote them (attribution openings such as
    'The evidence shows that' are kept), so readers judge real text, not the gate's trimmed version."""
    out = []
    for line in re.sub(r"\s*\[\d+\]", "", text).splitlines():
        line = re.sub(r"[*#`]", "", line).strip()
        line = re.sub(r"^\W*(step\s*)?\d*\W*(reasoning\s*:)?\s*", "", line, flags=re.I)
        if not line or re.match(r"^(verdict|confidence)\b", line, re.I):
            continue
        for sent in re.split(r"(?<=[.!?])\s+", line):
            sent = sent.strip()
            if helpers["_META_START"].match(sent) or helpers["_META_ANY"].search(sent):
                continue
            if len(helpers["_ATTRIBUTION"].sub("", sent).strip().split()) >= 5:
                out.append(sent)
    trimmed = [helpers["_ATTRIBUTION"].sub("", s).strip() for s in out]
    assert trimmed == reasoning_sentences(text), "original_wording must select exactly the gate's sentences"
    return out

# ---- Part 1: the original blind sheet ----
part1 = list(csv.DictReader(open("AEV_MARS_human_audit/audit_sheet.csv", encoding="utf-8-sig")))
assert len(part1) == 150

# ---- Part 2: pruned explanations (some sentences removed, at least one kept) ----
final = json.load(open("AEV_MARS_Results_confirm/pubhealth_final.json", encoding="utf-8"))
rows = json.load(open("robust.json", encoding="utf-8"))["confirm"]["rows"]
rng = random.Random(46)
part2, key2 = [], []
for m in ["rag_bm25", "rag_dense", "self_consistency", "aev_mars"]:
    pool = []
    for f, r in zip(final[m], rows[m]):
        g = r["g"]
        if g and any(v >= 0.5 for v in g) and not all(v >= 0.5 for v in g):
            ss = original_wording(str(f["pred"].get("reasoning") or ""))[:8]
            assert len(ss) == len(g)
            pool.append((f, r, ss))
    for f, r, ss in rng.sample(pool, 10):
        part2.append({"claim": f["claim"], "verdict": r["verdict"], "evidence": "\n\n".join(f"[{i + 1}] {t}" for i, t in enumerate(f["pred"].get("evidence") or [])),
                      "full": " ".join(ss), "pruned": " ".join(s for s, v in zip(ss, r["g"]) if v >= 0.5)})
        key2.append({"method": m, "true": r["true"], "sentences": len(ss), "kept": sum(v >= 0.5 for v in r["g"])})
order = list(range(len(part2)))
rng.shuffle(order)
part2 = [part2[i] for i in order]
key2 = [dict(key2[i], id=n + 1) for n, i in enumerate(order)]
with open(f"{OUT}/explanation_key_DO_NOT_OPEN.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["id", "method", "true", "sentences", "kept"])
    w.writeheader()
    w.writerows(key2)

INSTRUCTIONS = [
    ("Human check for a fact-checking study", True),
    ("Thank you for helping. This takes about 2.5 to 3 hours. Work alone, by hand, and do not use ChatGPT or any other AI tool: "
     "the point is to see what a person thinks. Do not discuss rows with the other labeller until you have both finished.", False),
    ("", False),
    ("PART 1: 150 sentences (about 2 hours)", True),
    ("Each row has a sentence and the evidence it should come from. In the 'label' column choose:", False),
    ("  S = supported: the evidence states this, or it clearly follows from what the evidence says.", False),
    ("  N = not supported: the evidence does not say it, says something different, or the sentence adds facts, numbers or causes that the evidence does not give.", False),
    ("  U = unsure: only if you truly cannot decide (try to keep these under 10).", False),
    ("Rules: judge only against the evidence shown, not your own knowledge (a true fact the evidence does not contain is N). "
     "Ignore the claim's verdict. If a sentence is mostly supported but adds one unsupported detail, mark it N. Use 'note' for anything odd.", False),
    ("", False),
    ("PART 2: 40 short explanations (about 40 minutes)", True),
    ("A system gave a verdict (SUPPORT or REFUTE) on a health claim and wrote an explanation. Some sentences were then removed automatically. "
     "Each row shows the explanation before and after removal. Answer two questions about the AFTER text:", False),
    ("  Q1 'still_explains': does the shortened explanation still give a reason for the verdict?  Yes / Partly / No", False),
    ("  Q2 'lost_key_reason': did the removal take out a sentence that was needed to understand the reasoning?  Yes / No", False),
    ("Judge the explanation as a reader would. Do not judge whether the verdict is right.", False),
    ("", False),
    ("When you finish, save the file and send it back. Please do not change the order of rows or the text columns.", False),
]


def sheet(ws, header, data, widths, choice_cols):
    ws.append(header)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="DDEBF7")
    for row in data:
        ws.append(row)
    for i, w in enumerate(widths):
        ws.column_dimensions[chr(65 + i)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    for col, options in choice_cols.items():
        dv = DataValidation(type="list", formula1=f'"{options}"', allow_blank=True, showErrorMessage=True,
                            errorTitle="Choose from the list", error=f"Please choose one of: {options}")
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{len(data) + 1}")


for who in ["A", "B"]:
    wb = Workbook()
    ws = wb.active
    ws.title = "Instructions"
    ws.column_dimensions["A"].width = 140
    for line, bold in INSTRUCTIONS:
        ws.append([line])
        ws.cell(ws.max_row, 1).alignment = Alignment(wrap_text=True)
        if bold:
            ws.cell(ws.max_row, 1).font = Font(bold=True, size=12)
    lab = next(k for k in part1[0] if k.lower().startswith("label"))
    sheet(wb.create_sheet("Part 1 sentences"), ["id", "claim", "sentence_to_check", "evidence", "label (S/N/U)", "note"],
          [[int(r["id"]), r["claim"], r["sentence_to_check"], r["evidence"], "", ""] for r in part1],
          [5, 35, 50, 90, 12, 25], {"E": "S,N,U"})
    sheet(wb.create_sheet("Part 2 explanations"), ["id", "claim", "verdict", "evidence", "BEFORE (full explanation)", "AFTER (shortened)",
                                                  "still_explains (Yes/Partly/No)", "lost_key_reason (Yes/No)", "note"],
          [[n + 1, x["claim"], x["verdict"], x["evidence"], x["full"], x["pruned"], "", "", ""] for n, x in enumerate(part2)],
          [5, 30, 10, 70, 50, 45, 14, 14, 20], {"G": "Yes,Partly,No", "H": "Yes,No"})
    wb.save(f"{OUT}/human_check_labeller_{who}.xlsx")
print(f"wrote {OUT}/human_check_labeller_A.xlsx, _B.xlsx and explanation_key_DO_NOT_OPEN.csv "
      f"(part 2: {len(part2)} items, {sum(k['kept'] for k in key2)}/{sum(k['sentences'] for k in key2)} sentences kept)")
