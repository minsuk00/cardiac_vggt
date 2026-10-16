"""Table PNG: latent fusion (seq 224) N sweep on af60 test (n = 20 subjects) + inference time (scratchpad/time_nsweep.py)."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = [("1", "25.00", "8.6", "9.5", "0.22"),
        ("8", "26.28", "7.4", "7.8", "1.16"),
        ("60", "29.07", "2.8", "5.8", "8.83")]
cols = ["Frames / slice (N)", "Heart PSNR (dB) ↑", "EF MAE (pp) ↓", "VTC NMAE (%) ↓", "Inference (s) ↓"]
fig, ax = plt.subplots(figsize=(8.4, 1.9))
ax.axis("off")
t = ax.table(cellText=[list(r) for r in rows], colLabels=cols, loc="center", cellLoc="center",
             colWidths=[0.22, 0.21, 0.18, 0.20, 0.19])
t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.6)
for (r, c), cell in t.get_celld().items():
    if r == 0:
        cell.set_text_props(weight="bold"); cell.set_facecolor("#e8e8e8")
ax.set_title("Latent fusion, one model, af60 test (n = 20 subjects)", fontsize=10)
fig.text(0.5, 0.04, "Inference: seconds per volume (one target phase), one subject with D = 15 slices, idle L40S, bf16 "
         "(job 64068024)", ha="center", fontsize=7.5, color="#555")
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(sys.argv[1], dpi=150)
print("saved", sys.argv[1])
