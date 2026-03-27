"""
Simulate realistic GWAS summary statistics and plot a Manhattan plot.

Simulates:
- ~3M SNPs across chromosomes 1-22
- Background p-values from exponential distribution (realistic null)
- 17 genomic loci with true associations of varying effect sizes
- LD structure: SNPs colored by r² with nearest sentinel (LocusZoom-style)
  so the gradual decay of association signal around each peak is visible
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

RNG = np.random.default_rng(42)

# ---------------------------------------------------------------------------
# 1. Chromosome lengths (GRCh38, Mb)
# ---------------------------------------------------------------------------
CHR_LENGTHS_MB = {
    1: 249, 2: 242, 3: 198, 4: 190, 5: 182, 6: 171, 7: 159, 8: 145,
    9: 138, 10: 133, 11: 135, 12: 133, 13: 114, 14: 107, 15: 102,
    16: 90,  17: 83,  18: 80,  19: 59,  20: 64,  21: 47,  22: 51,
}

SNP_DENSITY = 1_100  # SNPs per Mb

# ---------------------------------------------------------------------------
# 2. True association loci
#    (chrom, center_Mb, sentinel_-log10p, ld_decay_kb)
# ---------------------------------------------------------------------------
TRUE_LOCI = [
    (1,   50,  25, 250),
    (2,  120,  12, 180),
    (3,   80,   9, 130),
    (4,  100,   8, 140),
    (5,   60,  14, 200),
    (6,   30,  10, 160),
    (7,  110,   7.5, 100),
    (8,   70,  11, 190),
    (9,   40,   8, 110),
    (10,  90,  13, 210),
    (11,  55,   9, 140),
    (12, 100,   7.8, 105),
    (14,  60,   8.5, 120),
    (16,  50,  10.5, 170),
    (18,  30,   7.2, 90),
    (20,  40,  16, 220),
    (22,  25,   9.5, 130),
]

GENOME_WIDE_THRESHOLD = 7.301   # -log10(5e-8)
SUGGESTIVE_THRESHOLD  = 5.0     # -log10(1e-5)

# LocusZoom-style r² color bins
LD_BINS   = [0.8, 0.6, 0.4, 0.2, 0.0]
LD_COLORS = ["#E31A1C", "#FF7F00", "#33A02C", "#1F78B4", "#A6CEE3"]
LD_LABELS = ["r² ≥ 0.8", "0.6 ≤ r² < 0.8", "0.4 ≤ r² < 0.6",
             "0.2 ≤ r² < 0.4", "r² < 0.2 (locus)"]


# ---------------------------------------------------------------------------
# 3. Simulate GWAS
# ---------------------------------------------------------------------------
def simulate_gwas():
    records = []
    for chrom, length_mb in CHR_LENGTHS_MB.items():
        n_snps = int(length_mb * SNP_DENSITY)
        positions = np.sort(RNG.uniform(0, length_mb * 1e6, n_snps).astype(int))

        # Null: -log10(U[0,1]) ~ Exponential(1/ln10) ≈ Exp(0.4343)
        log10p = RNG.exponential(scale=0.4343, size=n_snps)
        # r² with nearest sentinel (0 = null SNP)
        r2 = np.zeros(n_snps, dtype=np.float32)

        for (lc, center_mb, sentinel_lp, ld_kb) in TRUE_LOCI:
            if lc != chrom:
                continue
            center_bp = center_mb * 1e6
            ld_bp     = ld_kb * 1e3

            dists  = np.abs(positions - center_bp)
            # Include SNPs within 4× the LD decay distance
            window = dists < ld_bp * 4
            if not window.any():
                continue

            # r² modelled as squared exponential decay + small block noise
            raw_r2 = np.exp(-2.0 * dists[window] / ld_bp)
            # Add LD block jitter: real LD is not perfectly monotone
            jitter = RNG.uniform(0.0, 0.15, size=raw_r2.shape)
            snp_r2 = np.clip(raw_r2 + jitter * (1 - raw_r2), 0, 1)

            # Sentinel gets r²=1
            local_sentinel = np.argmin(dists[window])
            snp_r2[local_sentinel] = 1.0

            # Association signal: deterministic component from r²
            # + small scatter so it looks like real imputed/LD-tagged data
            noise = RNG.uniform(0.85, 1.0, size=snp_r2.shape)
            assoc_lp = sentinel_lp * snp_r2 * noise

            # Only overwrite if stronger than existing signal
            idx = np.where(window)[0]
            stronger = assoc_lp > log10p[idx]
            log10p[idx[stronger]] = assoc_lp[stronger]

            # Keep the highest r² assignment per SNP across loci
            r2[idx] = np.maximum(r2[idx], snp_r2)

        records.append(pd.DataFrame({
            "CHR":    chrom,
            "BP":     positions,
            "LOG10P": log10p,
            "R2":     r2,
        }))

    return pd.concat(records, ignore_index=True)


# ---------------------------------------------------------------------------
# 4. Cumulative plot positions
# ---------------------------------------------------------------------------
def add_plot_positions(df):
    df = df.sort_values(["CHR", "BP"]).reset_index(drop=True)
    gap = 5_000_000

    cumpos = 0
    chr_centers = {}
    plot_pos = np.empty(len(df), dtype=np.int64)

    for chrom in range(1, 23):
        mask = df["CHR"] == chrom
        if not mask.any():
            continue
        bp  = df.loc[mask, "BP"].values
        pos = bp + cumpos
        plot_pos[mask]    = pos
        chr_centers[chrom] = pos.mean()
        cumpos = pos.max() + gap

    df["PLOT_POS"] = plot_pos
    return df, chr_centers


# ---------------------------------------------------------------------------
# 5. Plot
# ---------------------------------------------------------------------------
def plot_manhattan(df, chr_centers, out_path="manhattan_plot.png"):
    fig, ax = plt.subplots(figsize=(18, 6))

    # --- background (null) SNPs: alternating grey palette ---
    palette  = ["#AAAAAA", "#CCCCCC"]
    null_snps = df[df["R2"] == 0]
    for i, chrom in enumerate(range(1, 23)):
        sub = null_snps[null_snps["CHR"] == chrom]
        ax.scatter(sub["PLOT_POS"], sub["LOG10P"],
                   c=palette[i % 2], s=1.2, alpha=0.5,
                   linewidths=0, rasterized=True, zorder=1)

    # --- locus SNPs: colored by r², drawn low-r² first so red sits on top ---
    locus_snps = df[df["R2"] > 0].copy()
    for lo, hi, color, label in zip(
            LD_BINS[1:] + [0.0],
            LD_BINS,
            LD_COLORS[::-1],
            LD_LABELS[::-1]):
        sub = locus_snps[(locus_snps["R2"] >= lo) & (locus_snps["R2"] < hi)]
        if sub.empty:
            continue
        ax.scatter(sub["PLOT_POS"], sub["LOG10P"],
                   c=color, s=6, alpha=0.85,
                   linewidths=0, rasterized=True, zorder=2)

    # Re-draw high-r² on top with larger dots
    for lo, hi, color in zip(LD_BINS[1:], LD_BINS, LD_COLORS):
        sub = locus_snps[(locus_snps["R2"] >= lo) & (locus_snps["R2"] < hi)]
        if sub.empty:
            continue
        size = {0.8: 14, 0.6: 10, 0.4: 8, 0.2: 6}.get(lo, 6)
        ax.scatter(sub["PLOT_POS"], sub["LOG10P"],
                   c=color, s=size, alpha=0.9,
                   linewidths=0, rasterized=True, zorder=3)

    # --- threshold lines ---
    ax.axhline(GENOME_WIDE_THRESHOLD, color="darkred", linestyle="--",
               linewidth=0.9, zorder=4)
    ax.axhline(SUGGESTIVE_THRESHOLD,  color="steelblue", linestyle=":",
               linewidth=0.8, zorder=4)

    # --- axes ---
    ax.set_xticks(list(chr_centers.values()))
    ax.set_xticklabels(list(chr_centers.keys()), fontsize=8)
    ax.set_xlim(df["PLOT_POS"].min() - 1e7, df["PLOT_POS"].max() + 1e7)
    ax.set_ylim(0, df["LOG10P"].max() * 1.08)
    ax.set_ylabel(r"$-\log_{10}(p)$", fontsize=13)
    ax.set_xlabel("Chromosome", fontsize=13)
    ax.set_title("GWAS Manhattan Plot (simulated)", fontsize=15, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- legend ---
    ld_handles = [
        mpatches.Patch(color=c, label=l)
        for c, l in zip(LD_COLORS, LD_LABELS)
    ]
    threshold_handles = [
        mpatches.Patch(color="darkred",   label="Genome-wide (p=5×10⁻⁸)", linestyle="--"),
        mpatches.Patch(color="steelblue", label="Suggestive (p=1×10⁻⁵)",  linestyle=":"),
    ]
    ax.legend(handles=ld_handles + threshold_handles,
              fontsize=8, loc="upper right", framealpha=0.85,
              title="LD with sentinel", title_fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    svg_path = out_path.replace(".png", ".svg")
    fig.savefig(svg_path, bbox_inches="tight", format="svg")
    print(f"Saved: {out_path}")
    print(f"Saved: {svg_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Simulating GWAS summary statistics …")
    df = simulate_gwas()
    print(f"  {len(df):,} SNPs across chromosomes 1–22")

    df, chr_centers = add_plot_positions(df)

    n_sig = (df["LOG10P"] >= GENOME_WIDE_THRESHOLD).sum()
    print(f"  {n_sig:,} genome-wide significant SNPs (p < 5×10⁻⁸)")

    print("Plotting …")
    plot_manhattan(df, chr_centers)
