import os
import re
import xml.etree.ElementTree as ET
from config import *

os.makedirs(CLEAN_DIR, exist_ok=True)

def extract_body_text(xml_text):
    """Extract <body> section text from NXML and clean it."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return ""  # skip bad files

    body = root.find(".//body")
    if body is None:
        return ""

    # Get all text inside <body>
    text = ET.tostring(body, encoding="unicode", method="text")

    # Clean it up
    text = re.sub(r"\s+", " ", text)       # collapse spaces/newlines
    text = re.sub(r"\n\s*\n", "\n\n", text) # keep paragraph spacing
    return text.strip()

def clean_all_files():
    for fname in os.listdir(TEXT_DIR):
        if fname.endswith(".txt"):
            input_path = os.path.join(TEXT_DIR, fname)
            output_path = os.path.join(CLEAN_DIR, fname)

            with open(input_path, "r", encoding="utf-8") as f:
                raw_xml = f.read()

            clean_text = extract_body_text(raw_xml)

            with open(output_path, "w", encoding="utf-8") as f:
                f.write(clean_text)

            print(f"Extracted body from {fname} → {output_path}")

if __name__ == "__main__":
    clean_all_files()
