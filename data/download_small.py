"""
SMALL download: only the series the UG-MRF method actually uses.

Per patient in NSCLC-Radiogenomics:
  - the tumour segmentation (DICOM SEG) made by the dataset authors (AI organ masks skipped)
  - the ONE CT series that segmentation was drawn on
  - ONE attenuation-corrected PET series (if the patient has PET)
Patients without a tumour segmentation are skipped (144 of 211 have one).

Optional extras (--extras): NSCLC-Radiomics-Interobserver1 (multi-reader outlines, ~3 GB)
and Lung3 (one CT per patient, ~7 GB, external radiogenomics; no tumour masks).

    python download_small.py --out "D:\\Lung Cancer\\data\\raw_small"              # sizes only
    python download_small.py --out "D:\\Lung Cancer\\data\\raw_small" --download   # download
"""
import argparse
import sys

NAC_RE = r"no[_\s-]?ac|nac|uncorr|non[_\s-]?ac|mip"
AUTO_WORDS = ("totalsegmentator", "nnu", "ai ", "automatic", "bpr", "body part", "organ")


def pick_series(client, collection):
    idx = client.index
    df = idx[idx["collection_id"] == collection]
    keep, notes = [], []

    seg = df[df["Modality"] == "SEG"]
    # Which CT each SEG was drawn on: seg_index has the referenced series.
    ref_col = None
    try:
        client.fetch_index("seg_index")
        si = client.seg_index
        ref_col = next(c for c in si.columns if "segmented" in c.lower() and "series" in c.lower())
        seg = seg.merge(si[["SeriesInstanceUID", ref_col] +
                           [c for c in ("AlgorithmType", "AlgorithmName") if c in si.columns]],
                        on="SeriesInstanceUID", how="left")
    except Exception as e:  # older idc-index: fall back to study matching
        notes.append(f"seg_index unavailable ({e}); matching CT by study")

    def is_auto(r):
        txt = " ".join(str(r.get(c, "")) for c in ("SeriesDescription", "AlgorithmName")).lower()
        return str(r.get("AlgorithmType", "")).upper() == "AUTOMATIC" or any(w in txt for w in AUTO_WORDS)

    seg = seg[~seg.apply(is_auto, axis=1)]
    mod_of = dict(zip(df["SeriesInstanceUID"], df["Modality"]))
    n_pat, n_pet_seg = 0, 0

    def best_pet(pid, prefer=None):
        if prefer:
            return prefer
        pet = df[(df["PatientID"] == pid) & (df["Modality"] == "PT")]
        if pet.empty:
            return None
        desc = pet["SeriesDescription"].fillna("").str.lower()
        ac = pet[~desc.str.contains(NAC_RE)]
        pick = ac if len(ac) else pet
        ctac = pick[pick["SeriesDescription"].fillna("").str.lower().str.contains("ctac|_ac|ac_|attn")]
        pick = ctac if len(ctac) else pick
        return pick.sort_values("instanceCount", ascending=False).iloc[0]["SeriesInstanceUID"]

    def biggest_ct(pid, study=None):
        ct = df[(df["PatientID"] == pid) & (df["Modality"] == "CT")]
        if study is not None and (ct["StudyInstanceUID"] == study).any():
            ct = ct[ct["StudyInstanceUID"] == study]
        return None if ct.empty else ct.sort_values("instanceCount", ascending=False).iloc[0]["SeriesInstanceUID"]

    for pid, g in seg.groupby("PatientID"):
        g = g.copy()
        g["ref_mod"] = g[ref_col].map(mod_of) if ref_col else None
        on_ct = g[g["ref_mod"] == "CT"] if ref_col else g.iloc[0:0]
        if len(on_ct):                      # outline drawn on CT (preferred); original before AI
            is_ai = on_ct["SeriesDescription"].fillna("").str.lower().str.contains("aimi| ai ")
            s = on_ct.loc[is_ai.sort_values(kind="stable").index[0]]
            ct_uid, pet_uid = s[ref_col], best_pet(pid)
        elif ref_col and (g["ref_mod"] == "PT").any():   # only a PET outline
            s = g[g["ref_mod"] == "PT"].iloc[0]
            pet_uid, ct_uid = s[ref_col], biggest_ct(pid)
            n_pet_seg += 1
        else:                               # no seg_index: match CT by study
            s = g.iloc[0]
            ct_uid, pet_uid = biggest_ct(pid, s["StudyInstanceUID"]), best_pet(pid)
        if ct_uid is None:
            continue
        # CT acquired with the PET (same PET/CT session) -> needed to register PET to the diagnostic CT
        petct_uid = None
        if pet_uid:
            pet_study = df.loc[df["SeriesInstanceUID"] == pet_uid, "StudyInstanceUID"].iloc[0]
            diag_study = df.loc[df["SeriesInstanceUID"] == ct_uid, "StudyInstanceUID"].iloc[0]
            if pet_study != diag_study:
                # smallest CT of the PET/CT session that still covers the chest (>= 50 slices);
                # registration runs on a 3 mm grid, so thin-slice series are not needed
                c = df[(df["StudyInstanceUID"] == pet_study) & (df["Modality"] == "CT")
                       & (df["SeriesInstanceUID"] != ct_uid)]
                c = c[c["instanceCount"] >= 50] if (c["instanceCount"] >= 50).any() else c
                petct_uid = None if c.empty else c.sort_values("series_size_MB").iloc[0]["SeriesInstanceUID"]
        n_pat += 1
        # every outline drawn on the chosen CT (original + AI versions) -> converter picks the best
        other_ct_segs = list(g.loc[g[ref_col] == ct_uid, "SeriesInstanceUID"]) if ref_col else []
        keep += [u for u in (s["SeriesInstanceUID"], ct_uid, pet_uid, petct_uid) if u] + other_ct_segs
    notes.append(f"{n_pat - n_pet_seg} patients with CT outline, {n_pet_seg} with PET-only outline")

    # PET tumour outlines drawn on PET (e.g. AIMI expert-corrected FDG tumour SEGs): PET is then
    # analysed in its own space with its own outline, so no PET->CT registration is needed.
    n_petseg = 0
    if ref_col:
        allseg = idx[(idx["collection_id"] == collection) & (idx["Modality"] == "SEG")].merge(
            si[["SeriesInstanceUID", ref_col]], on="SeriesInstanceUID", how="left")
        allseg = allseg[allseg[ref_col].map(mod_of) == "PT"]
        for pid, g in allseg.groupby("PatientID"):
            desc = g["SeriesDescription"].fillna("").str.lower()
            score = desc.str.contains("radiologist").astype(int) * 2 + desc.str.contains("corrected").astype(int)
            best = g.loc[score.sort_values(ascending=False).index[0]]
            keep += [best["SeriesInstanceUID"], best[ref_col]]
            n_petseg += 1
    notes.append(f"{n_petseg} patients with a tumour outline drawn on PET")
    keep = list(dict.fromkeys(keep))
    return keep, n_pat, notes


def one_ct_per_patient(client, collection):
    df = client.index
    ct = df[(df["collection_id"] == collection) & (df["Modality"] == "CT")]
    ct = ct.sort_values("instanceCount", ascending=False).groupby("PatientID").head(1)
    return list(ct["SeriesInstanceUID"]), ct["PatientID"].nunique()


def all_series(client, collection):
    df = client.index
    s = df[df["collection_id"] == collection]
    return list(s["SeriesInstanceUID"]), s["PatientID"].nunique()


def size_gb(client, uids):
    df = client.index
    return df[df["SeriesInstanceUID"].isin(uids)]["series_size_MB"].sum() / 1024


HOSTS = {"aws": "s3.amazonaws.com", "gcs": "storage.googleapis.com"}


def reachable(host, port=443, timeout=8):
    import socket
    try:
        socket.getaddrinfo(host, port)
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except OSError as e:
        print(f"  {host}: not reachable ({e})")
        return False


def choose_source(pref):
    if pref != "auto":
        return pref
    print("Checking which IDC storage server this computer can reach...")
    for src in ("aws", "gcs"):
        if reachable(HOSTS[src]):
            print(f"  using {src} ({HOSTS[src]})")
            return src
    sys.exit("Neither s3.amazonaws.com nor storage.googleapis.com is reachable from this network.\n"
             "Fixes: (1) set Windows DNS to 1.1.1.1 / 8.8.8.8 and retry, (2) use a VPN or another network,\n"
             "(3) tell Claude to switch to TCIA's own download servers (NBIA Data Retriever).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--extras", action="store_true", help="add Interobserver1 + Lung3")
    ap.add_argument("--source", choices=["auto", "aws", "gcs"], default="auto")
    ap.add_argument("--lung1", action="store_true", help="only NSCLC-Radiomics (Lung1): CT + tumour outlines")
    a = ap.parse_args()
    try:
        from idc_index import IDCClient
    except ImportError:
        sys.exit("pip install idc-index")
    client = IDCClient()

    plan = []
    if a.lung1:
        uids, n, notes = pick_series(client, "nsclc_radiomics")
        for x in notes:
            print("note:", x)
        plan.append(("nsclc_radiomics", uids, n, "Lung1: CT + expert tumour outline"))
        a.extras = False
    else:
        uids, n, notes = pick_series(client, "nsclc_radiogenomics")
        for x in notes:
            print("note:", x)
        plan.append(("nsclc_radiogenomics", uids, n, "segmented CT + tumour SEG + 1 PET"))
    if a.extras:
        u, n = all_series(client, "nsclc_radiomics_interobserver1")
        plan.append(("nsclc_radiomics_interobserver1", u, n, "multi-reader outlines"))
        u, n = one_ct_per_patient(client, "nsclc_radiomics_genomics")
        plan.append(("nsclc_radiomics_genomics", u, n, "1 CT per patient"))

    total = 0
    for cid, u, n, what in plan:
        g = size_gb(client, u)
        total += g
        print(f"{cid:32s} patients={n:4d} series={len(u):5d} {g:6.1f} GB   ({what})")
    print(f"TOTAL ~{total:.1f} GB")

    if a.download:
        src = choose_source(a.source)
        for cid, u, n, what in plan:
            if not u:
                continue
            # idc-index only logs s5cmd errors, so always do 3 passes; with sync, later
            # passes fetch only what an earlier pass missed and finish quickly otherwise
            for attempt in range(1, 4):
                print(f"--- {cid}: pass {attempt}/3", flush=True)
                try:
                    client.download_from_selection(
                    seriesInstanceUID=u, downloadDir=f"{a.out}/{cid}",
                        dirTemplate="%PatientID/%StudyInstanceUID/%Modality_%SeriesInstanceUID",
                        source_bucket_location=src,
                        use_s5cmd_sync=True)  # skip files already on disk
                except Exception as e:
                    print(f"    attempt {attempt} failed: {type(e).__name__}: {e}", flush=True)
        print("DONE")


if __name__ == "__main__":
    main()
