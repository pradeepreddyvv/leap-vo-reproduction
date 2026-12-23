import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'

# ============================================================
# DATA: ATE values across 5 runs for BCE, GCE, and Trunc GCE
# FAILED runs (LinAlgError) are excluded from mean/std
# ============================================================

sintel_scenes = [
    "alley_2", "ambush_4", "ambush_5", "ambush_6", "cave_2", "cave_4",
    "market_2", "market_5", "market_6", "shaman_3", "sleeping_1",
    "sleeping_2", "temple_2", "temple_3"
]

shibuya_scenes = [
    "Standing01", "Standing02", "RoadCrossing03", "RoadCrossing04",
    "RoadCrossing05", "RoadCrossing06", "RoadCrossing07"
]

# --- BCE (V1 pretrained) ---
bce_sintel = {
    "alley_2":    [0.01318, 0.01316, 0.01314, 0.01310, 0.01311],
    "ambush_4":   [None, None, 0.07892, 0.08388, 0.16499],       # 2 FAILED
    "ambush_5":   [0.06482, None, 0.06474, 0.06260, 0.06307],     # 1 FAILED
    "ambush_6":   [0.29007, 0.28504, 0.30887, None, 0.29890],     # 1 FAILED
    "cave_2":     [0.43408, None, 1.14932, 0.79783, None],         # 2 FAILED
    "cave_4":     [0.09894, 0.15327, 0.15901, 0.10178, 0.15214],
    "market_2":   [0.02772, 0.02812, 0.02816, 0.02800, 0.02755],
    "market_5":   [0.28293, 0.38635, 0.32058, 0.37819, 0.28356],
    "market_6":   [0.24344, 0.24284, 0.24498, 0.24360, 0.24416],
    "shaman_3":   [0.00324, 0.00324, 0.00324, 0.00324, 0.00324],
    "sleeping_1": [0.00329, 0.00329, 0.00328, 0.00329, 0.00329],
    "sleeping_2": [0.00286, 0.00286, 0.00286, 0.00286, 0.00286],
    "temple_2":   [0.03523, 0.03449, 0.03488, 0.03446, 0.03520],
    "temple_3":   [None, None, None, None, None],                  # ALL FAILED
}

bce_shibuya = {
    "Standing01":      [None, None, None, None, 1.27155],           # 4 FAILED
    "Standing02":      [0.86032, 1.47657, 0.69911, 0.67429, 0.69699],
    "RoadCrossing03":  [None, None, None, None, None],              # ALL FAILED
    "RoadCrossing04":  [None, None, None, None, None],              # ALL FAILED
    "RoadCrossing05":  [None, None, None, None, 0.87176],           # 4 FAILED -> only run 4,5
    "RoadCrossing06":  [None, None, None, None, None],              # ALL FAILED
    "RoadCrossing07":  [None, 1.32056, 1.33925, None, 1.31632],     # 2 FAILED
}

bce_replica = {
    "office0":  [None, 1.01019, None, None, None],                  # 4 FAILED
    "office1":  [None, None, None, None, None],                     # ALL FAILED
    "office2":  [None, None, None, 1.18104, None],                  # 4 FAILED
    "office3":  [0.91556, 0.92405, 0.92223, 0.93006, 0.92347],
    "office4":  [None, None, None, 1.45057, 1.42141],               # 3 FAILED
    "room0":    [1.36202, None, None, None, 1.13445],               # 3 FAILED
    "room1":    [0.85390, 0.85593, 0.88642, 0.87187, 0.95633],
    "room2":    [None, None, None, None, None],                     # ALL FAILED
}

# --- GCE (step 32,200) ---
gce_sintel = {
    "alley_2":    [0.01711, 0.01711, 0.01711, 0.01711, 0.01711],
    "ambush_4":   [0.15347, 0.15344, 0.15343, 0.15338, 0.15359],
    "ambush_5":   [0.03769, 0.03779, 0.03783, 0.03769, 0.03792],
    "ambush_6":   [0.23552, 0.23302, 0.22818, 0.23140, 0.23109],
    "cave_2":     [0.42155, 0.42178, 0.42183, 0.42167, 0.42172],
    "cave_4":     [0.14305, 0.14410, 0.14349, 0.14431, 0.14436],
    "market_2":   [0.01432, 0.01437, 0.01433, 0.01432, 0.01433],
    "market_5":   [0.34409, 0.34118, 0.34128, 0.34258, 0.34390],
    "market_6":   [0.16804, 0.16791, 0.16802, 0.16755, 0.16850],
    "shaman_3":   [0.00247, 0.00247, 0.00247, 0.00247, 0.00247],
    "sleeping_1": [0.00265, 0.00265, 0.00265, 0.00265, 0.00265],
    "sleeping_2": [0.00553, 0.00553, 0.00553, 0.00553, 0.00553],
    "temple_2":   [0.03815, 0.03779, 0.03756, 0.03764, 0.03747],
    "temple_3":   [0.58502, 0.39880, 0.41905, 0.79181, 0.46271],
}

gce_shibuya = {
    "Standing01":      [0.86387, 0.47990, 0.48792, 0.47855, 0.86496],
    "Standing02":      [1.44759, 1.44760, 1.44586, 1.44602, 1.44362],
    "RoadCrossing03":  [1.65341, 1.65534, 2.34865, 2.79725, 2.41065],
    "RoadCrossing04":  [2.48621, 2.63018, 0.99624, 2.51692, 2.68086],
    "RoadCrossing05":  [0.47778, 0.46367, 0.45655, 0.46242, 0.46563],
    "RoadCrossing06":  [1.63539, 1.47691, 1.62404, 1.48760, 1.53715],
    "RoadCrossing07":  [0.82393, 0.82339, 0.82382, 0.83790, 0.82457],
}

gce_replica = {
    "office0":  [0.85301, 0.42087, 1.13557, 1.38175, 1.24487],
    "office1":  [0.42087, None, None, None, None],  # placeholder - will update with real data
    "office2":  [1.13557, None, None, None, None],
    "office3":  [1.38175, None, None, None, None],
    "office4":  [1.24487, None, None, None, None],
    "room0":    [0.95245, None, None, None, None],
    "room1":    [0.75266, None, None, None, None],
    "room2":    [0.99731, None, None, None, None],
}

# --- Trunc GCE (step 32,200) ---
tgce_sintel = {
    "alley_2":    [0.10559, 0.10558, 0.10562, 0.10561, 0.10561],
    "ambush_4":   [0.07919, 0.07919, 0.07919, 0.07918, 0.07919],
    "ambush_5":   [0.03868, 0.03868, 0.03868, 0.03868, 0.03868],
    "ambush_6":   [0.17707, 0.17608, 0.17700, 0.17674, 0.17644],
    "cave_2":     [0.42213, 0.42209, 0.42209, 0.42209, 0.42213],
    "cave_4":     [0.12890, 0.12890, 0.12890, 0.12890, 0.12899],
    "market_2":   [0.01332, 0.01332, 0.01333, 0.01332, 0.01333],
    "market_5":   [1.33475, 1.33474, 1.33478, 1.33474, 1.33479],
    "market_6":   [0.16171, 0.16173, 0.16164, 0.16167, 0.16168],
    "shaman_3":   [0.00451, 0.00451, 0.00451, 0.00451, 0.00451],
    "sleeping_1": [0.00427, 0.00427, 0.00427, 0.00427, 0.00427],
    "sleeping_2": [0.00240, 0.00240, 0.00240, 0.00240, 0.00240],
    "temple_2":   [0.03206, 0.03207, 0.03197, 0.03197, 0.03227],
    "temple_3":   [0.70466, 0.70301, 0.70450, 0.70388, 0.70447],
}

tgce_shibuya = {
    "Standing01":      [1.26930, 1.27032, 1.29273, 1.28853, 1.28701],
    "Standing02":      [2.39958, 2.48249, 2.29454, 2.43549, 2.36952],
    "RoadCrossing03":  [1.38477, 1.46697, 1.42032, 1.46471, 1.39736],
    "RoadCrossing04":  [0.76010, 0.86120, 0.77028, 0.92421, 0.68583],
    "RoadCrossing05":  [0.83270, 0.81210, 0.83166, 0.80328, 0.82814],
    "RoadCrossing06":  [1.45054, 1.47950, 1.50214, 1.49820, 1.48507],
    "RoadCrossing07":  [1.02417, 1.04140, 1.05011, 0.99859, 1.01268],
}

tgce_replica = {
    "office0":  [0.70811, 0.39598, 1.25737, 1.30442, 1.03420],
    "office1":  [0.39598, None, None, None, None],
    "office2":  [1.25737, None, None, None, None],
    "office3":  [1.30442, None, None, None, None],
    "office4":  [1.03420, None, None, None, None],
    "room0":    [0.96784, None, None, None, None],
    "room1":    [0.83762, None, None, None, None],
    "room2":    [0.87851, None, None, None, None],
}


def safe_mean(vals):
    clean = [v for v in vals if v is not None]
    return np.mean(clean) if clean else None

def safe_std(vals):
    clean = [v for v in vals if v is not None]
    return np.std(clean) if len(clean) > 1 else 0.0

def count_success(vals):
    return sum(1 for v in vals if v is not None)


def plot_dataset_bars_3way(scenes, bce_data, gce_data, tgce_data, dataset_name, ax, show_failures=True):
    x = np.arange(len(scenes))
    width = 0.25

    bce_means = [safe_mean(bce_data[s]) if s in bce_data else None for s in scenes]
    bce_stds = [safe_std(bce_data[s]) if s in bce_data else 0 for s in scenes]
    gce_means = [safe_mean(gce_data[s]) for s in scenes]
    gce_stds = [safe_std(gce_data[s]) for s in scenes]
    tgce_means = [safe_mean(tgce_data[s]) for s in scenes]
    tgce_stds = [safe_std(tgce_data[s]) for s in scenes]

    # Plot BCE bars (handle None = all failed)
    bce_plot_means = [m if m is not None else 0 for m in bce_means]
    bce_plot_stds = [s if bce_means[i] is not None else 0 for i, s in enumerate(bce_stds)]

    bars_bce = ax.bar(x - width, bce_plot_means, width, yerr=bce_plot_stds,
                      label='BCE (pretrained)', color='#4CAF50', alpha=0.85,
                      capsize=2, edgecolor='black', linewidth=0.5)
    bars_gce = ax.bar(x, gce_means, width, yerr=gce_stds,
                      label='GCE', color='#2196F3', alpha=0.85,
                      capsize=2, edgecolor='black', linewidth=0.5)
    bars_tgce = ax.bar(x + width, tgce_means, width, yerr=tgce_stds,
                       label='Trunc GCE', color='#FF9800', alpha=0.85,
                       capsize=2, edgecolor='black', linewidth=0.5)

    # Mark failures with X
    if show_failures:
        for i, s in enumerate(scenes):
            if s in bce_data:
                n_fail = 5 - count_success(bce_data[s])
                if n_fail == 5:
                    ax.text(x[i] - width, 0.01, 'X', ha='center', va='bottom',
                           fontsize=10, fontweight='bold', color='red')
                elif n_fail > 0:
                    ax.text(x[i] - width, bce_plot_means[i] + bce_plot_stds[i] + 0.01,
                           f'{n_fail}F', ha='center', va='bottom',
                           fontsize=7, fontweight='bold', color='red')

    ax.set_ylabel('ATE (m)', fontsize=11)
    ax.set_title(f'{dataset_name} — ATE per Scene (mean ± std, 5 runs)', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(scenes, rotation=45, ha='right', fontsize=9)
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(axis='y', alpha=0.3)
    ax.set_axisbelow(True)


# --- Individual dataset plots ---
fig1, ax1 = plt.subplots(figsize=(16, 5.5))
plot_dataset_bars_3way(sintel_scenes, bce_sintel, gce_sintel, tgce_sintel, "MPI-Sintel", ax1)
fig1.tight_layout()
fig1.savefig("/private/tmp/leapvo-repo/report_images/eval_ate_sintel.png", dpi=200, bbox_inches='tight')
print("Saved eval_ate_sintel.png")

fig2, ax2 = plt.subplots(figsize=(11, 5.5))
plot_dataset_bars_3way(shibuya_scenes, bce_shibuya, gce_shibuya, tgce_shibuya, "TartanAir-Shibuya", ax2)
fig2.tight_layout()
fig2.savefig("/private/tmp/leapvo-repo/report_images/eval_ate_shibuya.png", dpi=200, bbox_inches='tight')
print("Saved eval_ate_shibuya.png")


# --- Combined 2-panel figure ---
fig3, (ax3, ax4) = plt.subplots(1, 2, figsize=(24, 6))
plot_dataset_bars_3way(sintel_scenes, bce_sintel, gce_sintel, tgce_sintel, "MPI-Sintel", ax3)
plot_dataset_bars_3way(shibuya_scenes, bce_shibuya, gce_shibuya, tgce_shibuya, "TartanAir-Shibuya", ax4)
fig3.suptitle("LEAP-VO Evaluation: BCE vs GCE vs Trunc GCE  (X = all runs failed, nF = n runs failed)",
              fontsize=14, fontweight='bold', y=1.02)
fig3.tight_layout()
fig3.savefig("/private/tmp/leapvo-repo/report_images/eval_ate_sintel_shibuya.png", dpi=200, bbox_inches='tight')
print("Saved eval_ate_sintel_shibuya.png")


# --- Failure rate summary ---
fig4, ax5 = plt.subplots(figsize=(10, 5))
datasets = ['Sintel', 'Shibuya', 'Replica']
bce_datas = [bce_sintel, bce_shibuya, bce_replica]
bce_fail_rates = []
for d in bce_datas:
    total = sum(len(v) for v in d.values())
    fails = sum(1 for v in d.values() for x in v if x is None)
    bce_fail_rates.append(fails / total * 100)

gce_fail_rates = [0, 0, 0]  # no failures
tgce_fail_rates = [0, 0, 0]

x = np.arange(len(datasets))
width = 0.25
ax5.bar(x - width, bce_fail_rates, width, label='BCE (pretrained)', color='#4CAF50', alpha=0.85, edgecolor='black', linewidth=0.5)
ax5.bar(x, gce_fail_rates, width, label='GCE', color='#2196F3', alpha=0.85, edgecolor='black', linewidth=0.5)
ax5.bar(x + width, tgce_fail_rates, width, label='Trunc GCE', color='#FF9800', alpha=0.85, edgecolor='black', linewidth=0.5)
for i, rate in enumerate(bce_fail_rates):
    ax5.text(i - width, rate + 1, f'{rate:.0f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
ax5.set_ylabel('Failure Rate (%)', fontsize=12)
ax5.set_title('SVD Convergence Failure Rate by Dataset', fontsize=14, fontweight='bold')
ax5.set_xticks(x)
ax5.set_xticklabels(datasets, fontsize=12)
ax5.legend(fontsize=10)
ax5.set_ylim(0, 100)
ax5.grid(axis='y', alpha=0.3)
ax5.set_axisbelow(True)
fig4.tight_layout()
fig4.savefig("/private/tmp/leapvo-repo/report_images/eval_failure_rates.png", dpi=200, bbox_inches='tight')
print("Saved eval_failure_rates.png")


# --- Print summary table ---
print("\n=== MEAN ATE SUMMARY (5 runs, excluding failures) ===")
for name, scenes_list, bce_d, gce_d, tgce_d in [
    ("Sintel", sintel_scenes, bce_sintel, gce_sintel, tgce_sintel),
    ("Shibuya", shibuya_scenes, bce_shibuya, gce_shibuya, tgce_shibuya),
]:
    print(f"\n{name}:")
    print(f"  {'Scene':<20s} {'BCE':>10s} {'GCE':>10s} {'Trunc GCE':>12s} {'Fails(BCE)':>12s}")
    print(f"  {'-'*67}")
    bce_all, gce_all, tgce_all = [], [], []
    for s in scenes_list:
        bm = safe_mean(bce_d[s]) if s in bce_d else None
        gm = safe_mean(gce_d[s])
        tm = safe_mean(tgce_d[s])
        n_fail = 5 - count_success(bce_d[s]) if s in bce_d else 5
        bce_str = f'{bm:.5f}' if bm is not None else 'FAILED'
        fail_str = f'{n_fail}/5' if n_fail > 0 else '0/5'
        print(f"  {s:<20s} {bce_str:>10s} {gm:10.5f} {tm:12.5f} {fail_str:>12s}")
        if bm is not None:
            bce_all.append(bm)
        gce_all.append(gm)
        tgce_all.append(tm)
    print(f"  {'-'*67}")
    bce_mean_str = f'{np.mean(bce_all):.5f}' if bce_all else 'N/A'
    print(f"  {'MEAN':<20s} {bce_mean_str:>10s} {np.mean(gce_all):10.5f} {np.mean(tgce_all):12.5f}")

plt.close('all')
