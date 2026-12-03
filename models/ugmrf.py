"""
UG-MRF: Uncertainty-Guided Multimodal Radiomic Fusion network.

Modalities (any may be missing per patient):
    ct_rad   CT radiomics       mu + sigma from perturbation   (features/radiomics_uncertainty.py)
    pet_rad  PET radiomics      mu + sigma
    ct_deep  optional 3D CNN embedding of the CT tumour crop
    gene     RNA-seq / microarray (log-expression of top-variance genes or pathway scores)
    clin     clinical (age, sex, stage, histology, smoking)

Three levels of uncertainty guidance:
  1. feature level  - each radiomic feature is gated by its own perturbation std
                      (unstable features are down-weighted per patient), and during
                      training features are sampled from N(mu, sigma^2).
  2. modality level - every modality has an evidential survival head; heads are fused
                      with Dempster's rule so confident modalities dominate and missing
                      ones drop out exactly.
  3. decision level - patient-level uncertainty u drives selective prediction and
                      gates which radiogenomic associations are reported.

Radiogenomic characterisation:
  - image-only evidential heads for EGFR / KRAS status (genes never enter these heads,
    so the prediction is a non-invasive one);
  - an alignment loss pulls the image embedding toward the gene embedding when RNA-seq
    exists, weighted by the gene branch's confidence (imaging learns transcriptomic
    structure; at test time RNA-seq is not required).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .evidential import (EvidentialBinaryHead, EvidentialSurvHead, discount, from_opinion, fuse,
                         to_opinion)


def mlp(i, h, o, p=0.3):
    return nn.Sequential(nn.Linear(i, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(p),
                         nn.Linear(h, o), nn.LayerNorm(o), nn.GELU())


class UncertainRadiomicsEncoder(nn.Module):
    """Input mu, log_sigma (B,F). Feature-wise reliability gate from log_sigma."""
    def __init__(self, n_feat, d, p=0.3):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(n_feat, n_feat), nn.Sigmoid())
        self.enc = mlp(2 * n_feat, 2 * d, d, p)

    def forward(self, mu, log_sigma, sample=False):
        if sample:
            mu = mu + torch.randn_like(mu) * log_sigma.exp()
        g = self.gate(-log_sigma)  # large sigma -> small gate
        return self.enc(torch.cat([mu * g, log_sigma], 1)), g


class SmallCNN3D(nn.Module):
    """Light 3D CNN for 64^3 CT (or CT+PET 2-channel) tumour crops."""
    def __init__(self, in_ch, d):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.InstanceNorm3d(o),
                                 nn.GELU(), nn.MaxPool3d(2))
        self.net = nn.Sequential(blk(in_ch, 16), blk(16, 32), blk(32, 64), blk(64, 96),
                                 nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(96, d))

    def forward(self, x):
        return self.net(x)


class UGMRF(nn.Module):
    def __init__(self, dims, n_bins, d=64, n_mut=2, p=0.3, use_deep=False, trust=True, clin_linear=True):
        """dims: dict with n_ct, n_pet, n_gene, n_clin (0 disables a branch)."""
        super().__init__()
        self.mods = []
        self.enc = nn.ModuleDict()
        if dims.get("n_ct"):
            self.enc["ct_rad"] = UncertainRadiomicsEncoder(dims["n_ct"], d, p); self.mods.append("ct_rad")
        if dims.get("n_pet"):
            self.enc["pet_rad"] = UncertainRadiomicsEncoder(dims["n_pet"], d, p); self.mods.append("pet_rad")
        if use_deep:
            self.enc["ct_deep"] = SmallCNN3D(dims.get("deep_ch", 1), d); self.mods.append("ct_deep")
        if dims.get("n_gene"):
            self.enc["gene"] = mlp(dims["n_gene"], 4 * d, d, 0.5); self.mods.append("gene")
        if dims.get("n_clin"):
            # few clinical variables: a linear map is enough and overfits less than an MLP
            self.enc["clin"] = (nn.Sequential(nn.Linear(dims["n_clin"], d), nn.LayerNorm(d)) if clin_linear
                                else mlp(dims["n_clin"], d, d, p)); self.mods.append("clin")
        self.surv = nn.ModuleDict({m: EvidentialSurvHead(d, n_bins) for m in self.mods})
        self.img_mods = [m for m in self.mods if m in ("ct_rad", "pet_rad", "ct_deep")]
        self.mut = nn.ModuleDict({m: EvidentialBinaryHead(d, n_mut) for m in self.img_mods})
        self.proj_img = nn.Linear(d, d)
        # learned trust per modality (discounting before Dempster fusion); init r = sigmoid(2) ~ 0.88
        self.use_trust = trust
        self.trust_logit = nn.Parameter(torch.full((len(self.mods),), 2.0))
        self.proj_gene = nn.Linear(d, d) if "gene" in self.mods else None

    def encode(self, batch, sample=False):
        z, gates = {}, {}
        for m in self.mods:
            if m in ("ct_rad", "pet_rad"):
                z[m], gates[m] = self.enc[m](batch[m + "_mu"], batch[m + "_logsig"], sample)
            else:
                z[m] = self.enc[m](batch[m])
        return z, gates

    def forward(self, batch, sample=False):
        present = batch["present"]  # (B, len(self.mods)) bool, same order as self.mods
        z, gates = self.encode(batch, sample)
        per_mod = {m: self.surv[m](z[m]) for m in self.mods}
        ops = [to_opinion(*per_mod[m]) for m in self.mods]
        if self.use_trust:
            r = torch.sigmoid(self.trust_logit)
            ops = [discount(op, r[i]) for i, op in enumerate(ops)]
        b, d_, u = fuse(ops, present)
        fused = from_opinion(b, d_, u)

        # radiogenomic: fuse image-only mutation opinions
        img_idx = [self.mods.index(m) for m in self.img_mods]
        mut_ops = [to_opinion(*self.mut[m](z[m])) for m in self.img_mods]
        mb, md, mu_ = fuse(mut_ops, present[:, img_idx])
        mut = from_opinion(mb, md, mu_)

        # image embedding for alignment: present-masked mean of image branches
        pm = present[:, img_idx].float().unsqueeze(-1)
        zi = (torch.stack([z[m] for m in self.img_mods], 1) * pm).sum(1) / pm.sum(1).clamp_min(1)
        out = {"per_mod": per_mod, "fused": fused, "u": u, "mut": mut, "mut_u": mu_,
               "trust": torch.sigmoid(self.trust_logit).detach(),
               "gates": gates, "z_img": self.proj_img(zi)}
        if self.proj_gene is not None:
            out["z_gene"] = self.proj_gene(z["gene"])
        return out


def alignment_loss(z_img, z_gene, has_gene, gene_conf):
    """Cosine alignment image->gene, only where RNA-seq exists, weighted by gene confidence."""
    if has_gene.sum() == 0:
        return z_img.new_zeros(())
    zi = F.normalize(z_img[has_gene], dim=1)
    zg = F.normalize(z_gene[has_gene].detach(), dim=1)  # gene branch is the teacher
    w = gene_conf[has_gene]
    return ((1 - (zi * zg).sum(1)) * w).sum() / w.sum().clamp_min(1e-6)
