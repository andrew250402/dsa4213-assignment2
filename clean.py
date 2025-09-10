import os
import re
import xml.etree.ElementTree as ET

INPUT_DIR = "pmc_txt2"    # folder with raw .nxml-as-txt files
OUTPUT_DIR = "pmc_clean"  # folder for cleaned plain text

os.makedirs(OUTPUT_DIR, exist_ok=True)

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
    for fname in os.listdir(INPUT_DIR):
        if fname.endswith(".txt"):
            input_path = os.path.join(INPUT_DIR, fname)
            output_path = os.path.join(OUTPUT_DIR, fname)

            with open(input_path, "r", encoding="utf-8") as f:
                raw_xml = f.read()

            clean_text = extract_body_text(raw_xml)

            with open(output_path, "w", encoding="utf-8") as f:
                f.write(clean_text)

            print(f"Extracted body from {fname} → {output_path}")

if __name__ == "__main__":
    clean_all_files()
