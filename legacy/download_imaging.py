"""
Download lung cancer imaging collections from NCI Imaging Data Commons (IDC).

IDC mirrors the TCIA collections in public cloud buckets, so no NBIA Data Retriever
or login is needed. Run this on your own machine or HPC (it needs internet access).

    pip install idc-index
    python download_imaging.py --out /path/to/raw --collections core
    python download_imaging.py --out /path/to/raw --collections all --dry-run   # sizes only

Collections (IDC collection_id -> role in the study):
  nsclc_radiogenomics        D1  CT + PET/CT + RNA-seq + EGFR/KRAS/ALK + survival (development)
  nsclc_radiomics            D2  Lung1, 422 CT + GTV + overall survival (external prognosis)
  nsclc_radiomics_genomics   D3  Lung3, 89 CT + microarray GSE58661 (external radiogenomics)
  rider_lung_ct              U1  32 same-day test-retest CT (feature repeatability / aleatoric unc.)
  nsclc_radiomics_interobserver1  U2  multi-reader GTVs (segmentation uncertainty)
  tcga_luad, tcga_lusc       E1  CT/PET linked to TCGA genomics (external radiogenomics)
  cptac_luad, cptac_lscc     E2  CT linked to CPTAC proteogenomics (external radiogenomics)
"""
import argparse
import sys

GROUPS = {
    "core": ["nsclc_radiogenomics", "nsclc_radiomics", "nsclc_radiomics_genomics"],
    "uncertainty": ["rider_lung_ct", "nsclc_radiomics_interobserver1"],  # RIDER GTVs are inside rider_lung_ct in IDC
    "external": ["tcga_luad", "tcga_lusc", "cptac_luad", "cptac_lscc"],
}
GROUPS["all"] = GROUPS["core"] + GROUPS["uncertainty"] + GROUPS["external"]

# For CPTAC/TCGA we only need chest CT/PET + any SEG, not every series.
MODALITIES = ("CT", "PT", "SEG", "RTSTRUCT")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--collections", default="core",
                    help="core | uncertainty | external | all | comma-separated IDC ids")
    ap.add_argument("--dry-run", action="store_true", help="print sizes, download nothing")
    args = ap.parse_args()

    try:
        from idc_index import IDCClient
    except ImportError:
        sys.exit("pip install idc-index   (Python >= 3.10)")

    client = IDCClient()
    wanted = []
    for tok in args.collections.split(","):  # group names and/or IDC ids
        wanted += GROUPS.get(tok.strip(), [tok.strip()])
    available = set(client.get_collections())

    total = 0.0
    for cid in wanted:
        if cid not in available:
            # IDC renames occasionally; show close matches instead of failing.
            close = [c for c in available if cid.split("_")[0] in c]
            print(f"[skip] {cid} not in this IDC release. Close matches: {close[:8]}")
            continue
        mods = ",".join(f"'{m}'" for m in MODALITIES)
        q = f"""
            SELECT SeriesInstanceUID, Modality, series_size_MB
            FROM index
            WHERE collection_id = '{cid}' AND Modality IN ({mods})
        """
        df = client.sql_query(q)
        size_gb = df["series_size_MB"].sum() / 1024
        total += size_gb
        print(f"{cid:35s} series={len(df):6d}  {size_gb:7.1f} GB  "
              f"{df['Modality'].value_counts().to_dict()}")
        if not args.dry_run and len(df):
            client.download_from_selection(
                seriesInstanceUID=list(df["SeriesInstanceUID"]),
                downloadDir=f"{args.out}/{cid}",
                dirTemplate="%PatientID/%StudyInstanceUID/%Modality_%SeriesInstanceUID",
            )
    print(f"TOTAL ~{total:.1f} GB")


if __name__ == "__main__":
    main()
