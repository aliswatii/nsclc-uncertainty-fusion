"""
Download the molecular + clinical tables that go with the imaging.

    python download_omics.py --out /path/to/raw/omics

What it fetches (all public, no login):
  GEO GSE103584  NSCLC-Radiogenomics RNA-seq (130 patients, R01-xxx ids)
  GEO GSE28827   NSCLC-Radiogenomics microarray (26 AMC-xxx patients)
  GEO GSE58661   Lung3 microarray (89 patients)
  GDC API        TCGA-LUAD / TCGA-LUSC clinical + STAR-counts for patients that have TCIA imaging

Clinical CSVs hosted on the TCIA collection pages must be saved by hand (TCIA puts them
behind a download button; the file names change between versions):
  NSCLC-Radiogenomics : https://www.cancerimagingarchive.net/collection/nsclc-radiogenomics/
                        -> "Clinical data (CSV)"   save as clinical_nsclc_radiogenomics.csv
  NSCLC-Radiomics     : https://www.cancerimagingarchive.net/collection/nsclc-radiomics/
                        -> "Lung1 clinical (CSV)"   save as clinical_lung1.csv
  NSCLC-Radiomics-Gen.: https://www.cancerimagingarchive.net/collection/nsclc-radiomics-genomics/
                        -> "Lung3 clinical"         save as clinical_lung3.xls
  CPTAC LUAD/LSCC     : https://pdc.cancer.gov  and  https://proteomic.datacommons.cancer.gov
"""
import argparse
import sys
import json
import os
import urllib.parse
import urllib.request

try:  # use the OS certificate store (needed behind antivirus / proxy TLS inspection)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

GEO = {
    "GSE103584": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE103nnn/GSE103584/suppl/",
    "GSE28827": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE28nnn/GSE28827/matrix/",
    "GSE58661": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE58nnn/GSE58661/matrix/",
}
GDC = "https://api.gdc.cancer.gov"


def fetch(url, dest):
    if os.path.exists(dest):
        print("[have]", dest)
        return
    print("[get ]", url, flush=True)
    tmp = dest + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dest)


def list_ftp_dir(url):
    import re
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ug-mrf downloader)"})
    html = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")
    return sorted(set(re.findall(r'href="([^"?/][^"]*\.(?:gz|txt|tsv|csv))"', html)))


def geo(out):
    import traceback
    for acc, url in GEO.items():
        d = os.path.join(out, acc)
        os.makedirs(d, exist_ok=True)
        try:
            files = list_ftp_dir(url)
            print(f"[geo ] {acc}: {len(files)} files {files}")
            for f in files:
                fetch(url + f, os.path.join(d, f))
        except Exception as e:  # report and continue with the next accession
            print(f"[FAIL] {acc} {url}: {type(e).__name__}: {e}")
            traceback.print_exc(file=sys.stdout)


def gdc_post(endpoint, payload):
    req = urllib.request.Request(f"{GDC}/{endpoint}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req).read())


def tcga(out, projects=("TCGA-LUAD", "TCGA-LUSC"), imaging_ids=None):
    """Clinical table for all cases; expression only for cases with imaging (if given)."""
    import pandas as pd
    for proj in projects:
        d = os.path.join(out, proj)
        os.makedirs(d, exist_ok=True)
        filt = {"op": "in", "content": {"field": "project.project_id", "value": [proj]}}
        fields = ["submitter_id", "demographic.vital_status", "demographic.days_to_death",
                  "demographic.gender", "diagnoses.days_to_last_follow_up",
                  "diagnoses.ajcc_pathologic_stage", "diagnoses.age_at_diagnosis",
                  "exposures.pack_years_smoked"]
        q =urllib.parse.urlencode({"filters": json.dumps(filt), "fields": ",".join(fields),
                                    "format": "TSV", "size": "2000"})
        fetch(f"{GDC}/cases?{q}", os.path.join(d, "clinical.tsv"))

        efilt = {"op": "and", "content": [
            filt,
            {"op": "=", "content": {"field": "data_type", "value": "Gene Expression Quantification"}},
            {"op": "=", "content": {"field": "analysis.workflow_type", "value": "STAR - Counts"}},
        ]}
        if imaging_ids:
            efilt["content"].append({"op": "in", "content": {
                "field": "cases.submitter_id", "value": list(imaging_ids)}})
        files = gdc_post("files", {"filters": efilt, "size": 2000,
                                   "fields": "file_id,file_name,cases.submitter_id"})
        hits = files["data"]["hits"]
        rows = [(h["file_id"], h["file_name"], h["cases"][0]["submitter_id"]) for h in hits]
        pd.DataFrame(rows, columns=["file_id", "file_name", "case"]).to_csv(
            os.path.join(d, "expression_manifest.csv"), index=False)
        ed = os.path.join(d, "star_counts")
        os.makedirs(ed, exist_ok=True)
        for fid, fname, case in rows:
            fetch(f"{GDC}/data/{fid}", os.path.join(ed, f"{case}__{fname}"))


def imaging_case_ids(raw_dir, cid):
    p = os.path.join(raw_dir, cid)
    return sorted(os.listdir(p)) if os.path.isdir(p) else None


if __name__ == "__main__":
    ap =argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--imaging-root", default=None,
                    help="root used by download_imaging.py; limits TCGA expression to imaged cases")
    ap.add_argument("--skip-tcga", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    geo(a.out)
    if not a.skip_tcga:
        ids = None
        if a.imaging_root:
            ids = (imaging_case_ids(a.imaging_root, "tcga_luad") or []) + \
                  (imaging_case_ids(a.imaging_root, "tcga_lusc") or [])
        tcga(a.out, imaging_ids=ids or None)
