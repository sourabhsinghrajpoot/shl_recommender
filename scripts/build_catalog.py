"""
Cleans the raw scraped SHL catalog (data/catalog_raw.csv) into a normalized
JSON file (data/catalog.json) that the FastAPI service loads at startup.

Raw columns (from scripts/scrape_catalog.py output):
    data-entity-id, Assessment Name, Relative URL, Remote Testing,
    Adaptive/IRT, Test Type, Assessment Length

Test Type is SHL's category name; we map it to the single-letter code SHL
itself uses in the catalog legend (A/B/C/D/E/K/P/S), since the take-home spec
example ("test_type": "K") expects the letter code.
"""
import csv
import json
import re
from pathlib import Path

RAW_PATH = Path(__file__).resolve().parent.parent / "data" / "catalog_raw.csv"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "catalog.json"

TYPE_NAME_TO_CODE = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgement": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}

DURATION_RE = re.compile(r"(\d+)")


def parse_duration(raw: str):
    if not raw or not isinstance(raw, str):
        return None
    m = DURATION_RE.search(raw)
    return int(m.group(1)) if m else None


def to_bool(raw: str):
    return str(raw).strip().lower() == "yes"


def slugify_keywords(name: str) -> str:
    """Cheap extra keywords so short/abbreviated names still retrieve well."""
    extra = []
    low = name.lower()
    if "(new)" in low:
        extra.append(low.replace("(new)", "").strip())
    return " ".join(extra)


def main():
    records = []
    skipped_solutions = []
    with open(RAW_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row["Assessment Name"].strip()
            url = row["Relative URL"].strip()

            # The take-home spec scopes this to "Individual Test Solutions"
            # only, explicitly excluding pre-packaged "Job Solutions" (SHL's
            # multi-test bundles, e.g. "Entry Level Sales Solution"). Those
            # slipped into the raw scrape (they carry no Test Type letter,
            # unlike every real individual test), so filter on the naming
            # convention: SHL always suffixes bundle products with "Solution".
            if re.search(r"\bsolution\b", name, re.IGNORECASE):
                skipped_solutions.append(name)
                continue
            type_name = (row.get("Test Type") or "").strip()
            code = TYPE_NAME_TO_CODE.get(type_name, "U")  # U = unclassified
            duration = parse_duration(row.get("Assessment Length", ""))
            record = {
                "id": row["data-entity-id"].strip(),
                "name": name,
                "url": url,
                "remote_testing": to_bool(row["Remote Testing"]),
                "adaptive_irt": to_bool(row["Adaptive/IRT"]),
                "test_type": code,
                "test_type_name": type_name or "Unclassified",
                "duration_minutes": duration,
                "search_text": f"{name} {slugify_keywords(name)} {type_name}".strip(),
            }
            records.append(record)

    OUT_PATH.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Wrote {len(records)} assessments to {OUT_PATH}")
    if skipped_solutions:
        print(f"Skipped {len(skipped_solutions)} pre-packaged Job Solution bundles (out of scope):")
        for s in skipped_solutions:
            print(f"  - {s}")


if __name__ == "__main__":
    main()
