import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import csv

matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.size'] = 9

OUT = "/private/tmp/leapvo-repo/report_images/"

def read_csv(path):
    steps, vals = [], {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            steps.append(int(row['step']))
            for k in row:
                if k == 'step':
                    continue
                mapped = k.replace('val_', '')
                vals.setdefault(mapped, []).append(float(row[mapped] if mapped in row else row[k]))
    return np.array(steps), {k: np.array(v) for k, v in vals.items()}

def smooth(y, window=100):
    if len(y) < window:
        window = max(1, len(y) // 3)
    kernel = np.ones(window) / window
    return np.convolve(y, kernel, mode='valid')

def smooth_steps(steps, window=100):
    if len(steps) < window:
        window = max(1, len(steps) // 3)
    return steps[window-1:]

# Read training CSVs
bce_s, bce_t = read_csv("/private/tmp/leapvo-repo/bce_losses.csv")
gce_s, gce_t = read_csv("/private/tmp/leapvo-repo/gce_losses.csv")
tgce_s, tgce_t = read_csv("/private/tmp/leapvo-repo/trunc_gce_losses.csv")
v3_s, v3_t = read_csv("/Users/PradeepReddy/Downloads/cotracker v3_BCE losses.csv")

# Read validation CSVs
bce_vs, bce_v = read_csv("/private/tmp/leapvo-repo/val_results/val_losses_bce.csv")
gce_vs, gce_v = read_csv("/private/tmp/leapvo-repo/val_results/val_losses_gce.csv")
tgce_vs, tgce_v = read_csv("/private/tmp/leapvo-repo/val_results/val_losses_trunc_gce.csv")

# v3 val CSV has different column names
v3_val_steps, v3_val_data = [], {}
with open("/Users/PradeepReddy/Downloads/cotracker v3_BCE val_losses.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        v3_val_steps.append(int(row['step']))
        for k in ['val_loss_total', 'val_loss_main', 'val_loss_vis', 'val_loss_dyn']:
            short = k.replace('val_', '')
            v3_val_data.setdefault(short, []).append(float(row[k]))
v3_vs = np.array(v3_val_steps)
v3_v = {k: np.array(v) for k, v in v3_val_data.items()}

# Colors
colors = {
    'v1+BCE': '#1f77b4',
    'v1+GCE': '#ff7f0e',
    'v1+TrGCE': '#2ca02c',
    'v3+BCE': '#d62728',
}

# Best checkpoint markers
checkpoints = {
    'v1+BCE': 36200,
    'v1+GCE': 36000,
    'v1+TrGCE': 32200,
    'v3+BCE': 36200,
}

TRIM = 500  # trim first 500 steps
WINDOW = 80

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.5), sharey=False)

# === LEFT: Training Loss (loss_total) ===
for name, steps, data, col in [
    ('v1+BCE', bce_s, bce_t, colors['v1+BCE']),
    ('v1+GCE', gce_s, gce_t, colors['v1+GCE']),
    ('v1+TrGCE', tgce_s, tgce_t, colors['v1+TrGCE']),
    ('v3+BCE', v3_s, v3_t, colors['v3+BCE']),
]:
    mask = steps >= TRIM
    s = steps[mask]
    y = data['loss_total'][mask]
    s_sm = smooth_steps(s, WINDOW)
    y_sm = smooth(y, WINDOW)
    ax1.plot(s, y, color=col, alpha=0.12, linewidth=0.5)
    ax1.plot(s_sm, y_sm, color=col, linewidth=1.5, label=name)

for name, step in checkpoints.items():
    ax1.axvline(x=step, color=colors[name], linestyle='--', alpha=0.5, linewidth=0.8)

ax1.set_xlabel('Training Step')
ax1.set_ylabel('Training Loss (total)')
ax1.set_title('Training Loss', fontsize=10)
ax1.set_xlim(TRIM, 55000)

# === RIGHT: Validation Loss (loss_total) ===
for name, steps, data, col in [
    ('v1+BCE', bce_vs, bce_v, colors['v1+BCE']),
    ('v1+GCE', gce_vs, gce_v, colors['v1+GCE']),
    ('v1+TrGCE', tgce_vs, tgce_v, colors['v1+TrGCE']),
    ('v3+BCE', v3_vs, v3_v, colors['v3+BCE']),
]:
    mask = steps >= TRIM
    s = steps[mask]
    y = data['loss_total'][mask]
    ax2.plot(s, y, color=col, linewidth=1.5, marker='o', markersize=2, label=name)

for name, step in checkpoints.items():
    ax2.axvline(x=step, color=colors[name], linestyle='--', alpha=0.5, linewidth=0.8)

ax2.set_xlabel('Training Step')
ax2.set_ylabel('Validation Loss (total)')
ax2.set_title('Validation Loss', fontsize=10)
ax2.set_xlim(TRIM, 55000)

# Shared legend
handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=4, fontsize=8,
           bbox_to_anchor=(0.5, 1.02), frameon=False)

plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.savefig(OUT + "paper_training_val.pdf", bbox_inches='tight', dpi=300)
plt.savefig(OUT + "paper_training_val.png", bbox_inches='tight', dpi=300)
print("Saved paper_training_val.pdf and .png")
