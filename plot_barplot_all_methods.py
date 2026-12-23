import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.size'] = 9

OUT = "/private/tmp/leapvo-repo/report_images/"

datasets = ['Sintel', 'Shibuya', 'Replica']

methods = ['Baseline', 'v1+BCE', 'v3+BCE', 'v1+GCE', 'v1+TrGCE']

ate_mean = {
    'Baseline':  [0.035103, 0.029794, 0.165317],
    'v1+BCE':    [0.137446, 1.062290, 1.037468],
    'v3+BCE':    [0.336590, 2.140483, 1.319884],
    'v1+GCE':    [0.150755, 1.337210, 0.965582],
    'v1+TrGCE':  [0.229164, 1.319301, 0.918124],
}

ate_std = {
    'Baseline':  [0.075, 0.020, 0.193],
    'v1+BCE':    [0.203164, 0.304233, 0.207071],
    'v3+BCE':    [0.473538, 0.887256, 0.209601],
    'v1+GCE':    [0.172420, 0.745024, 0.285530],
    'v1+TrGCE':  [0.362604, 0.516812, 0.272727],
}

success_rate = {
    'Baseline':  [67/70, 35/35, 35/40],
    'v1+BCE':    [59/70, 11/35, 16/40],
    'v3+BCE':    [57/70, 21/35, 28/40],
    'v1+GCE':    [70/70, 35/35, 40/40],
    'v1+TrGCE':  [70/70, 35/35, 40/40],
}

colors = {
    'Baseline': '#7f7f7f',
    'v1+BCE': '#1f77b4',
    'v3+BCE': '#d62728',
    'v1+GCE': '#ff7f0e',
    'v1+TrGCE': '#2ca02c',
}

x = np.arange(len(datasets))
width = 0.17
offsets = np.arange(len(methods)) - (len(methods) - 1) / 2

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), gridspec_kw={'height_ratios': [3, 1.2]})

for i, method in enumerate(methods):
    pos = x + offsets[i] * width
    bars = ax1.bar(pos, ate_mean[method], width * 0.9,
                   yerr=ate_std[method], capsize=2,
                   label=method, color=colors[method], alpha=0.85,
                   edgecolor='black', linewidth=0.3,
                   error_kw={'linewidth': 0.8})
    for bar, val, std in zip(bars, ate_mean[method], ate_std[method]):
        y_top = val + std + 0.04
        ax1.text(bar.get_x() + bar.get_width() / 2, y_top,
                 f'{val:.2f}', ha='center', va='bottom',
                 fontsize=6.5, fontweight='bold')

ax1.set_ylabel('ATE RMSE (m) ↓')
ax1.set_title('Absolute Trajectory Error — All Methods', fontsize=11)
ax1.set_xticks(x)
ax1.set_xticklabels(datasets)
ax1.legend(loc='upper left', fontsize=8, ncol=2)
ax1.set_ylim(0, 3.5)
ax1.grid(axis='y', alpha=0.3, linewidth=0.5)
ax1.axhline(y=0, color='black', linewidth=0.5)

for i, method in enumerate(methods):
    pos = x + offsets[i] * width
    rates = [r * 100 for r in success_rate[method]]
    bars2 = ax2.bar(pos, rates, width * 0.9,
                    color=colors[method], alpha=0.85,
                    edgecolor='black', linewidth=0.3)
    for bar, val in zip(bars2, rates):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.5,
                 f'{val:.0f}%', ha='center', va='bottom',
                 fontsize=6.5, fontweight='bold')

ax2.set_ylabel('Success Rate (%)')
ax2.set_title('Trajectory Alignment Success Rate', fontsize=10)
ax2.set_xticks(x)
ax2.set_xticklabels(datasets)
ax2.set_ylim(0, 120)
ax2.axhline(y=100, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
ax2.grid(axis='y', alpha=0.3, linewidth=0.5)

plt.tight_layout()
plt.savefig(OUT + "barplot_all_methods.pdf", bbox_inches='tight', dpi=300)
plt.savefig(OUT + "barplot_all_methods.png", bbox_inches='tight', dpi=300)
print("Saved barplot_all_methods.pdf and .png")
