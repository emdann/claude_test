"""
Simulate realistic GWAS summary statistics and plot a Manhattan plot.

Simulates:
- ~2.5M SNPs across chromosomes 1-22
- Background p-values from a chi-squared distribution (lambda_gc ~1.05)
- Several genomic loci with true associations (varying effect sizes)
- LD structure: sentinel SNP + correlated nearby variants forming peaks
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Reproducibility
RNG = np.random.default_rng(42)

# ---------------------------------------------------------------------------
# 1. Human chromosome lengths (GRCh38, approximate, in Mb)
# ---------------------------------------------------------------------------
CHR_LENGTHS_MB = {
    1: 249, 2: 242, 3: 198, 4: 190, 5: 182, 6: 171, 7: 159, 8: 145,
    9: 138, 10: 133, 11: 135, 12: 133, 13: 114, 14: 107, 15: 102,
    16: 90,  17: 83,  18: 80,  19: 59,  20: 64,  21: 47,  22: 51,
}

# Approximate SNP density (SNPs per Mb) — varies by chromosome
SNP_DENSITY = 1_100  # ~1100 SNPs/Mb → ~2.5M total


# ---------------------------------------------------------------------------
# 2. Define true association loci  (chr, pos_Mb, -log10(p) of sentinel)
# ---------------------------------------------------------------------------
TRUE_LOCI = [
    # (chrom, center_Mb, sentinel_log10p, n_correlated_snps, ld_decay_kb)
    (1,   50,  25, 30, 200),   # very strong hit
    (2,  120,  12, 20, 150),
    (3,   80,   9, 15, 100),
    (4,  100,   8, 12, 120),
    (5,   60,  14, 25, 180),
    (6,   30,  10, 18, 130),
    (7,  110,   7.5, 10, 80),
    (8,   70,  11, 20, 160),
    (9,   40,   8,  8, 90),
    (10,  90,  13, 22, 170),
    (11,  55,   9,  14, 110),
    (12, 100,   7.8, 9, 85),
    (14,  60,   8.5, 11, 95),
    (16,  50,  10.5, 16, 140),
    (18,  30,   7.2,  7, 75),
    (20,  40,  16, 28, 190),
    (22,  25,   9.5, 13, 105),
]

GENOME_WIDE_THRESHOLD = 7.301   # -log10(5e-8)
SUGGESTIVE_THRESHOLD  = 5.0     # -log10(1e-5)


# ---------------------------------------------------------------------------
# 3. Simulate GWAS summary statistics
# ---------------------------------------------------------------------------
def simulate_gwas():
    records = []
    for chrom, length_mb in CHR_LENGTHS_MB.items():
        n_snps = int(length_mb * SNP_DENSITY)
        positions = np.sort(RNG.uniform(0, length_mb * 1e6, n_snps).astype(int))

        # Null p-values: inflate slightly (genomic inflation λ ≈ 1.05)
        chi2 = RNG.chisquare(df=1, size=n_snps) * 1.05
        log10p = -np.log10(np.clip(
            1 - (1 / (1 + np.exp(-0.5 * (chi2 - 1)))),   # approx chi2 CDF
            1e-300, 1.0
        ))
        # Simpler: sample from exponential to mimic -log10(U(0,1))
        log10p = RNG.exponential(scale=0.4343, size=n_snps)   # median ~0.3

        # Inject true association peaks
        for (lc, center_mb, sentinel_lp, n_corr, ld_kb) in TRUE_LOCI:
            if lc != chrom:
                continue
            center_bp = center_mb * 1e6
            ld_bp = ld_kb * 1e3
            dists = np.abs(positions - center_bp)
            within = dists < ld_bp * 3

            if within.sum() == 0:
                continue

            # Sentinel: pick closest SNP
            sentinel_idx = np.argmin(dists)
            log10p[sentinel_idx] = sentinel_lp

            # Correlated neighbours: exponential decay of association
            neighbour_idx = np.where(within)[0]
            corr = np.exp(-dists[neighbour_idx] / ld_bp)
            assoc_lp = sentinel_lp * corr * RNG.uniform(0.5, 0.95,
                                                         size=len(neighbour_idx))
            log10p[neighbour_idx] = np.maximum(log10p[neighbour_idx], assoc_lp)

        records.append(pd.DataFrame({
            "CHR": chrom,
            "BP": positions,
            "LOG10P": log10p,
        }))

    df = pd.concat(records, ignore_index=True)
    return df


# ---------------------------------------------------------------------------
# 4. Compute cumulative x-axis positions
# ---------------------------------------------------------------------------
def add_plot_positions(df):
    df = df.sort_values(["CHR", "BP"]).reset_index(drop=True)
    gap = 5_000_000  # 5 Mb gap between chromosomes

    cumpos = 0
    chr_centers = {}
    plot_pos = np.empty(len(df), dtype=np.int64)

    for chrom in range(1, 23):
        mask = df["CHR"] == chrom
        if not mask.any():
            continue
        bp = df.loc[mask, "BP"].values
        pos = bp + cumpos
        plot_pos[mask] = pos
        chr_centers[chrom] = pos.mean()
        cumpos = pos.max() + gap

    df["PLOT_POS"] = plot_pos
    return df, chr_centers


# ---------------------------------------------------------------------------
# 5. Plot
# ---------------------------------------------------------------------------
def plot_manhattan(df, chr_centers, out_path="manhattan_plot.png"):
    fig, ax = plt.subplots(figsize=(18, 6))

    palette = ["#2166AC", "#4DAC26"]  # alternating blue / green
    colors = [palette[i % 2] for i in range(1, 23)]
    color_map = {chrom: colors[chrom - 1] for chrom in range(1, 23)}

    # Plot chromosome by chromosome for coloring
    for chrom in range(1, 23):
        sub = df[df["CHR"] == chrom]
        ax.scatter(
            sub["PLOT_POS"], sub["LOG10P"],
            c=color_map[chrom], s=2, alpha=0.6, linewidths=0, rasterized=True
        )

    # Highlight genome-wide significant SNPs
    sig = df[df["LOG10P"] >= GENOME_WIDE_THRESHOLD]
    ax.scatter(
        sig["PLOT_POS"], sig["LOG10P"],
        c="#D6604D", s=10, alpha=0.9, linewidths=0, zorder=3, rasterized=True
    )

    # Threshold lines
    ax.axhline(GENOME_WIDE_THRESHOLD, color="#D6604D", linestyle="--",
               linewidth=0.9, label=f"Genome-wide significance (p=5×10⁻⁸)")
    ax.axhline(SUGGESTIVE_THRESHOLD, color="#F4A582", linestyle=":",
               linewidth=0.8, label=f"Suggestive threshold (p=1×10⁻⁵)")

    # X-axis: chromosome labels
    ax.set_xticks(list(chr_centers.values()))
    ax.set_xticklabels(list(chr_centers.keys()), fontsize=8)
    ax.set_xlim(df["PLOT_POS"].min() - 1e7, df["PLOT_POS"].max() + 1e7)

    # Y-axis
    y_max = df["LOG10P"].max() * 1.08
    ax.set_ylim(0, y_max)
    ax.set_ylabel(r"$-\log_{10}(p)$", fontsize=13)
    ax.set_xlabel("Chromosome", fontsize=13)
    ax.set_title("GWAS Manhattan Plot (simulated)", fontsize=15, fontweight="bold")

    # Legend
    sig_patch = mpatches.Patch(color="#D6604D", label=f"{len(sig):,} genome-wide significant SNPs")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + [sig_patch], fontsize=9, loc="upper right",
              framealpha=0.8)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")
    return out_path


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
