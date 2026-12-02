"""Make a Kaggle-ready CSV (ID,Predicted): empty masks -> full image (every test image is edited)."""
import csv, sys
csv.field_size_limit(1 << 30)
sizes = {r["ID"]: (int(r["height"]), int(r["width"]))
         for r in csv.DictReader(open(sys.argv[3], encoding="utf-8"))}
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
assert len(rows) == 500 and set(r["ID"] for r in rows) == set(sizes)
with open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["ID", "Predicted"])
    for r in rows:
        a = r.get("Predicted", r.get("annotation", ""))
        if not a:
            h, wd = sizes[r["ID"]]; a = f"1 {h * wd}"; print("filled", r["ID"])
        w.writerow([r["ID"], a])
print("wrote", sys.argv[2])
