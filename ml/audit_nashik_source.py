"""Audit the separately acquired Nashik soil workbook without altering it.

Run from the repository root: python ml/audit_nashik_source.py
The workbook is a dataset candidate, never an input to the deployed model.
"""

from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/nashik_field_soil_samples.zip"
REPORT = ROOT / "reports/nashik_dataset_audit.json"
EXPECTED_SHA256 = "f8a4dd6f3f85edaf9a1038bf0ff75617e5917a2c8630a478290c8142d1258d37"
NS = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
EXPECTED_COLUMNS = {"A": "ph", "B": "EC", "C": "CaCO3", "D": "OC", "E": "N", "F": "P", "G": "K", "H": "label"}
MODEL_CROPS = {
    "apple", "banana", "blackgram", "chickpea", "coconut", "coffee", "cotton",
    "grapes", "jute", "kidneybeans", "lentil", "maize", "mango", "mothbeans",
    "mungbean", "muskmelon", "orange", "papaya", "pigeonpeas", "pomegranate",
    "rice", "watermelon",
}


def read_rows():
    with ZipFile(SOURCE) as bundle:
        files = bundle.namelist()
        if files != ["Crop_Predication_dataset.xlsx"]:
            raise ValueError("Unexpected Nashik bundle contents")
        with ZipFile(BytesIO(bundle.read(files[0]))) as workbook:
            shared = ElementTree.fromstring(workbook.read("xl/sharedStrings.xml"))
            strings = [
                "".join(node.text or "" for node in entry.findall(".//x:t", NS))
                for entry in shared.findall("x:si", NS)
            ]
            sheet = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
            rows = []
            for row in sheet.findall(".//x:sheetData/x:row", NS):
                values = {}
                for cell in row.findall("x:c", NS):
                    element = cell.find("x:v", NS)
                    if element is None:
                        continue
                    column = "".join(char for char in cell.attrib["r"] if char.isalpha())
                    values[column] = (
                        strings[int(element.text)] if cell.attrib.get("t") == "s"
                        else element.text
                    )
                rows.append(values)
            return rows


def main():
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError("Nashik archive checksum changed; inspect before auditing")
    rows = read_rows()
    if not rows or rows[0] != EXPECTED_COLUMNS:
        raise ValueError("Unexpected Nashik workbook schema")
    samples = rows[1:]
    labels = Counter(row.get("H", "") for row in samples)
    ph_invalid = [
        index for index, row in enumerate(samples, start=2)
        if "A" not in row or not 0 <= float(row["A"]) <= 14
    ]
    report = {
        "title": "Nashik measured-soil candidate audit",
        "source": "https://www.kaggle.com/datasets/daminijadhav2003/crop-predication-dataset-based-on-nashik-region",
        "license": "CC0: Public Domain",
        "source_sha256": digest,
        "rows": len(samples),
        "columns": list(EXPECTED_COLUMNS.values()),
        "labels": dict(sorted(labels.items())),
        "label_count": len(labels),
        "labels_shared_with_primary_model": sorted(set(labels) & MODEL_CROPS),
        "ph_outside_0_14_count": len(ph_invalid),
        "ph_outside_0_14_first_excel_rows": ph_invalid[:10],
        "missing_required_climate_columns": ["temperature", "humidity", "rainfall"],
        "deployment_decision": "Do not combine with the seven-input model: N/P/K units and measurement protocol are not aligned, required climate features are absent, and crop labels are not verified harvest outcomes.",
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
