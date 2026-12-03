"""
Download the clinical tables of NSCLC-Radiogenomics (and Lung3) from NCI Imaging Data Commons
via idc-index (same servers as the imaging; no TCIA website needed).

    python download_clinical.py --out "D:\\Lung Cancer\\data\\raw\\omics"
"""
import argparse
import os
import sys

COLLECTIONS = ["nsclc_radiogenomics", "nsclc_radiomics_genomics", "nsclc_radiomics"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from idc_index import IDCClient
    c = IDCClient()
    try:
        c.fetch_index("clinical_index")
    except Exception as e:
        sys.exit(f"clinical_index not available in this idc-index ({e}); run: pip install -U idc-index")
    ci = c.clinical_index
    print("clinical_index columns:", list(ci.columns))
    tcol = "short_table_name" if "short_table_name" in ci.columns else "table_name"
    for coll in COLLECTIONS:
        tables = sorted(ci.loc[ci["collection_id"] == coll, tcol].dropna().unique())
        print(f"\n{coll}: {len(tables)} table(s) {tables}")
        for t in tables:
            df = None
            for key in (t, t.split(".")[-1]):
                try:
                    df = c.get_clinical_table(key)
                except Exception:
                    df = None
                if df is not None:
                    break
            if df is None:
                print(f"  could not read {t} - skipped")
                continue
            name = f"clinical_{coll}__{t.split('.')[-1]}.csv"
            df.to_csv(os.path.join(a.out, name), index=False)
            print(f"  saved {name}: {df.shape[0]} rows x {df.shape[1]} cols")
            print("   columns:", ", ".join(map(str, df.columns[:40])))


if __name__ == "__main__":
    main()
