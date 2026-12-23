import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

bce = pd.read_csv("/private/tmp/leapvo-repo/bce_losses.csv")
gce = pd.read_csv("/private/tmp/leapvo-repo/gce_losses.csv")
trunc = pd.read_csv("/private/tmp/leapvo-repo/trunc_gce_losses.csv")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("LEAP-VO Training: Loss vs Steps (All Variants, Corrected Loss)", fontsize=16, fontweight='bold')

metrics = [
    ('loss_total', 'Total Loss'),
    ('loss_main', 'Main Loss (Cauchy NLL)'),
    ('loss_vis', 'Visibility Loss'),
    ('loss_dyn', 'Dynamics Loss'),
]

colors = {'BCE': '#2196F3', 'GCE': '#FF9800', 'Trunc GCE': '#4CAF50'}

for ax, (col, title) in zip(axes.flat, metrics):
    ax.plot(bce['step'], bce[col], color=colors['BCE'], label=f'BCE (step {bce["step"].iloc[-1]:,})', alpha=0.8, linewidth=1.2)
    ax.plot(gce['step'], gce[col], color=colors['GCE'], label=f'GCE (step {gce["step"].iloc[-1]:,})', alpha=0.8, linewidth=1.2)
    ax.plot(trunc['step'], trunc[col], color=colors['Trunc GCE'], label=f'Trunc GCE (step {trunc["step"].iloc[-1]:,})', alpha=0.8, linewidth=1.2)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('Step')
    ax.set_ylabel(col)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.95])
out = "/private/tmp/leapvo-repo/training/corrected_loss/plots/training_losses_all.png"
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"Saved: {out}")

fig2, axes2 = plt.subplots(1, 2, figsize=(16, 6))
fig2.suptitle("LEAP-VO Training: Gradient Norm & Learning Rate", fontsize=16, fontweight='bold')

ax = axes2[0]
ax.plot(bce['step'], bce['grad_norm'], color=colors['BCE'], label='BCE', alpha=0.7, linewidth=1)
ax.plot(gce['step'], gce['grad_norm'], color=colors['GCE'], label='GCE', alpha=0.7, linewidth=1)
ax.plot(trunc['step'], trunc['grad_norm'], color=colors['Trunc GCE'], label='Trunc GCE', alpha=0.7, linewidth=1)
ax.set_title('Gradient Norm (gnorm)', fontsize=13, fontweight='bold')
ax.set_xlabel('Step')
ax.set_ylabel('grad_norm')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

ax = axes2[1]
ax.plot(bce['step'], bce['lr'], color=colors['BCE'], label='BCE', alpha=0.8, linewidth=1.2)
ax.plot(gce['step'], gce['lr'], color=colors['GCE'], label='GCE', alpha=0.8, linewidth=1.2)
ax.plot(trunc['step'], trunc['lr'], color=colors['Trunc GCE'], label='Trunc GCE', alpha=0.8, linewidth=1.2)
ax.set_title('Learning Rate', fontsize=13, fontweight='bold')
ax.set_xlabel('Step')
ax.set_ylabel('lr')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.93])
out2 = "/private/tmp/leapvo-repo/training/corrected_loss/plots/training_gnorm_lr.png"
plt.savefig(out2, dpi=150, bbox_inches='tight')
print(f"Saved: {out2}")
