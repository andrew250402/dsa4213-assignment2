import os
import requests
import xml.etree.ElementTree as ET
import tarfile

# === CONFIGURATION ===
SEARCH_TERM = "cancer"       # 🔑 change topic here
MAX_RESULTS = 25              # how many articles to fetch
OUTPUT_DIR = "pmc_txt2"       # folder to save raw .txt
FORMAT = "tgz"               # can be "tgz" or "pdf"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# === STEP 1: Search PMC by keyword ===
def search_pmc(term, retmax=10):
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    params = {"db": "pmc", "term": term, "retmax": retmax}
    r = requests.get(url, params=params)
    r.raise_for_status()
    root = ET.fromstring(r.text)
    pmcids = [id_elem.text for id_elem in root.findall(".//Id")]
    return pmcids

# === STEP 2: Get OA download links for each PMCID ===
def get_oa_links(pmcid):
    url = "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi"
    params = {"id": pmcid}
    r = requests.get(url, params=params)
    r.raise_for_status()
    root = ET.fromstring(r.text)
    links = []
    for record in root.findall(".//record"):
        for link in record.findall("link"):
            fmt = link.attrib.get("format")
            href = link.attrib.get("href")
            # fix ftp:// → https://
            if href.startswith("ftp://"):
                href = href.replace("ftp://", "https://")
            links.append((fmt, href))
    return links

# === STEP 3: Download and extract ===
def download_and_extract(pmcid, fmt, url):
    if fmt == "tgz":
        tgz_path = os.path.join(OUTPUT_DIR, f"{pmcid}.tar.gz")
        print(f"Downloading {pmcid} from {url} ...")
        r = requests.get(url, stream=True)
        r.raise_for_status()
        with open(tgz_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)

        # Extract .nxml → save as .txt
        with tarfile.open(tgz_path, "r:gz") as tar:
            for member in tar.getmembers():
                if member.name.endswith(".nxml"):
                    file = tar.extractfile(member)
                    if file:
                        txt = file.read().decode("utf-8", errors="ignore")
                        txt_path = os.path.join(OUTPUT_DIR, f"{pmcid}.txt")
                        with open(txt_path, "w", encoding="utf-8") as out:
                            out.write(txt)
                        print(f"Extracted {pmcid}.txt")
        os.remove(tgz_path)

    elif fmt == "pdf":
        pdf_path = os.path.join(OUTPUT_DIR, f"{pmcid}.pdf")
        print(f"Downloading PDF {pmcid} from {url} ...")
        r = requests.get(url, stream=True)
        r.raise_for_status()
        with open(pdf_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)

# === MAIN PIPELINE ===
if __name__ == "__main__":
    pmcids = search_pmc(SEARCH_TERM, MAX_RESULTS)
    print("Found PMCIDs:", pmcids)

    for pmcid in pmcids:
        links = get_oa_links(pmcid)
        if not links:
            print(f"No OA links for {pmcid}")
            continue

        # Try to get preferred format
        selected = next(((fmt, href) for fmt, href in links if fmt == FORMAT), None)
        if not selected:
            selected = links[0]  # fallback to first available

        fmt, url = selected
        download_and_extract(pmcid, fmt, url)
