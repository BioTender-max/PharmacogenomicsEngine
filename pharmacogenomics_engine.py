import numpy as np; np.random.seed(42)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

# ── Simulate 1000 patients ───────────────────────────────────────────────────
N_PATIENTS = 1000
POPULATIONS = ['EUR', 'AFR', 'EAS', 'SAS']
N_POPS = len(POPULATIONS)

# Population assignment
pop_probs = [0.35, 0.25, 0.25, 0.15]
patient_pop = np.random.choice(POPULATIONS, N_PATIENTS, p=pop_probs)

# CYP450 genes and star alleles
cyp_genes = ['CYP2D6', 'CYP2C19', 'CYP3A4', 'CYP2C9']
N_CYPS = len(cyp_genes)

# Star allele definitions and population frequencies
star_alleles = {
    'CYP2D6': {
        '*1': {'EUR': 0.35, 'AFR': 0.30, 'EAS': 0.40, 'SAS': 0.38},  # Normal
        '*2': {'EUR': 0.25, 'AFR': 0.20, 'EAS': 0.15, 'SAS': 0.22},  # Normal
        '*3': {'EUR': 0.02, 'AFR': 0.01, 'EAS': 0.01, 'SAS': 0.01},  # PM
        '*4': {'EUR': 0.20, 'AFR': 0.07, 'EAS': 0.01, 'SAS': 0.06},  # PM
        '*10': {'EUR': 0.05, 'AFR': 0.06, 'EAS': 0.35, 'SAS': 0.20}, # IM
        '*17': {'EUR': 0.01, 'AFR': 0.20, 'EAS': 0.01, 'SAS': 0.05}, # IM
        '*xN': {'EUR': 0.12, 'AFR': 0.16, 'EAS': 0.07, 'SAS': 0.08}, # UM
    },
    'CYP2C19': {
        '*1': {'EUR': 0.55, 'AFR': 0.60, 'EAS': 0.35, 'SAS': 0.50},
        '*2': {'EUR': 0.15, 'AFR': 0.15, 'EAS': 0.30, 'SAS': 0.25},
        '*3': {'EUR': 0.01, 'AFR': 0.01, 'EAS': 0.08, 'SAS': 0.05},
        '*17': {'EUR': 0.29, 'AFR': 0.24, 'EAS': 0.27, 'SAS': 0.20},
    },
    'CYP3A4': {
        '*1': {'EUR': 0.85, 'AFR': 0.70, 'EAS': 0.90, 'SAS': 0.82},
        '*22': {'EUR': 0.07, 'AFR': 0.02, 'EAS': 0.01, 'SAS': 0.03},
        '*1B': {'EUR': 0.05, 'AFR': 0.25, 'EAS': 0.08, 'SAS': 0.12},
        '*3': {'EUR': 0.03, 'AFR': 0.03, 'EAS': 0.01, 'SAS': 0.03},
    },
    'CYP2C9': {
        '*1': {'EUR': 0.65, 'AFR': 0.80, 'EAS': 0.92, 'SAS': 0.75},
        '*2': {'EUR': 0.12, 'AFR': 0.03, 'EAS': 0.01, 'SAS': 0.05},
        '*3': {'EUR': 0.07, 'AFR': 0.02, 'EAS': 0.04, 'SAS': 0.08},
        '*5': {'EUR': 0.01, 'AFR': 0.07, 'EAS': 0.01, 'SAS': 0.03},
        '*6': {'EUR': 0.01, 'AFR': 0.04, 'EAS': 0.01, 'SAS': 0.02},
        '*8': {'EUR': 0.01, 'AFR': 0.04, 'EAS': 0.01, 'SAS': 0.02},
        '*11': {'EUR': 0.01, 'AFR': 0.00, 'EAS': 0.00, 'SAS': 0.01},
        '*12': {'EUR': 0.01, 'AFR': 0.00, 'EAS': 0.00, 'SAS': 0.02},
        '*13': {'EUR': 0.01, 'AFR': 0.00, 'EAS': 0.00, 'SAS': 0.01},
        '*14': {'EUR': 0.01, 'AFR': 0.00, 'EAS': 0.00, 'SAS': 0.01},
    },
}

# Assign star alleles to patients
patient_alleles = {}
for gene in cyp_genes:
    alleles = list(star_alleles[gene].keys())
    patient_alleles[gene] = []
    for i in range(N_PATIENTS):
        pop = patient_pop[i]
        freqs = np.array([star_alleles[gene][a].get(pop, 0.01) for a in alleles])
        freqs = freqs / freqs.sum()
        # Diploid: assign 2 alleles
        a1 = np.random.choice(alleles, p=freqs)
        a2 = np.random.choice(alleles, p=freqs)
        patient_alleles[gene].append((a1, a2))

# Metabolizer phenotype classification
def classify_cyp2d6(a1, a2):
    pm_alleles = {'*3', '*4'}
    im_alleles = {'*10', '*17'}
    um_alleles = {'*xN'}
    if a1 in pm_alleles and a2 in pm_alleles:
        return 'PM'
    elif a1 in um_alleles or a2 in um_alleles:
        return 'UM'
    elif a1 in im_alleles or a2 in im_alleles:
        return 'IM'
    else:
        return 'NM'

def classify_cyp2c19(a1, a2):
    pm_alleles = {'*2', '*3'}
    um_alleles = {'*17'}
    if a1 in pm_alleles and a2 in pm_alleles:
        return 'PM'
    elif a1 in um_alleles and a2 in um_alleles:
        return 'UM'
    elif a1 in pm_alleles or a2 in pm_alleles:
        return 'IM'
    else:
        return 'NM'

def classify_generic(a1, a2, pm_alleles, im_alleles):
    if a1 in pm_alleles and a2 in pm_alleles:
        return 'PM'
    elif a1 in pm_alleles or a2 in pm_alleles:
        return 'IM'
    else:
        return 'NM'

phenotypes = {}
phenotypes['CYP2D6'] = [classify_cyp2d6(*patient_alleles['CYP2D6'][i]) for i in range(N_PATIENTS)]
phenotypes['CYP2C19'] = [classify_cyp2c19(*patient_alleles['CYP2C19'][i]) for i in range(N_PATIENTS)]
phenotypes['CYP3A4'] = [classify_generic(*patient_alleles['CYP3A4'][i], {'*22', '*3'}, {'*1B'}) for i in range(N_PATIENTS)]
phenotypes['CYP2C9'] = [classify_generic(*patient_alleles['CYP2C9'][i], {'*2', '*3', '*5', '*6'}, {'*8', '*11'}) for i in range(N_PATIENTS)]

phenotype_arr = {gene: np.array(phenotypes[gene]) for gene in cyp_genes}

# ADR prediction (logistic model)
# Features: PM/IM status, age, weight
age = np.random.normal(55, 15, N_PATIENTS).clip(18, 90)
weight = np.random.normal(75, 15, N_PATIENTS).clip(40, 150)

# ADR risk score
adr_score = np.zeros(N_PATIENTS)
for gene in cyp_genes:
    pm_mask = phenotype_arr[gene] == 'PM'
    im_mask = phenotype_arr[gene] == 'IM'
    adr_score += pm_mask * 2.0 + im_mask * 0.8
adr_score += (age - 55) / 30 + (weight - 75) / 50
adr_score += np.random.normal(0, 0.5, N_PATIENTS)

# Convert to probability
adr_prob = 1 / (1 + np.exp(-adr_score + 1))
adr_observed = np.random.binomial(1, adr_prob)

# ROC curve
thresholds = np.linspace(0, 1, 100)
tpr_list = []
fpr_list = []
for thresh in thresholds:
    pred = adr_prob >= thresh
    tp = (pred & adr_observed.astype(bool)).sum()
    fp = (pred & ~adr_observed.astype(bool)).sum()
    fn = (~pred & adr_observed.astype(bool)).sum()
    tn = (~pred & ~adr_observed.astype(bool)).sum()
    tpr_list.append(tp / (tp + fn + 1e-10))
    fpr_list.append(fp / (fp + tn + 1e-10))
auc = np.trapz(tpr_list[::-1], fpr_list[::-1])

# Drug-gene interaction scoring
drugs_pgx = ['Warfarin', 'Clopidogrel', 'Codeine', 'Tamoxifen', 'Omeprazole',
             'Simvastatin', 'Metoprolol', 'Fluoxetine']
N_DRUGS_PGX = len(drugs_pgx)
dgi_matrix = np.random.uniform(0, 1, (N_CYPS, N_DRUGS_PGX))
# Known interactions
dgi_matrix[0, 2] = 0.95  # CYP2D6-Codeine
dgi_matrix[0, 3] = 0.90  # CYP2D6-Tamoxifen
dgi_matrix[0, 6] = 0.85  # CYP2D6-Metoprolol
dgi_matrix[0, 7] = 0.88  # CYP2D6-Fluoxetine
dgi_matrix[1, 1] = 0.92  # CYP2C19-Clopidogrel
dgi_matrix[1, 4] = 0.89  # CYP2C19-Omeprazole
dgi_matrix[3, 0] = 0.95  # CYP2C9-Warfarin
dgi_matrix[2, 5] = 0.80  # CYP3A4-Simvastatin

# Population-specific allele frequencies for CYP2D6*4
cyp2d6_4_freq = {'EUR': 0.20, 'AFR': 0.07, 'EAS': 0.01, 'SAS': 0.06}
cyp2c19_2_freq = {'EUR': 0.15, 'AFR': 0.15, 'EAS': 0.30, 'SAS': 0.25}

# Phenotype-outcome correlation
# PM patients have higher ADR rates
pm_adr_rates = {}
for gene in cyp_genes:
    pm_adr_rates[gene] = {}
    for ph in ['PM', 'IM', 'NM', 'UM']:
        mask = phenotype_arr[gene] == ph
        if mask.sum() > 0:
            pm_adr_rates[gene][ph] = adr_observed[mask].mean() * 100
        else:
            pm_adr_rates[gene][ph] = 0

# Dosing recommendations
dosing_recs = {
    'PM': 'Reduce dose 50%',
    'IM': 'Reduce dose 25%',
    'NM': 'Standard dose',
    'UM': 'Increase dose / alt drug',
}

# ── Dashboard ────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 3, figsize=(20, 15))
fig.patch.set_facecolor('#0d1117')
fig.suptitle('Pharmacogenomics Analysis Dashboard', fontsize=18,
             color='white', fontweight='bold', y=0.98)

DARK = '#161b22'
TEXT = 'white'
ACCENT = '#58a6ff'
ACCENT2 = '#f78166'
ACCENT3 = '#3fb950'

def style_ax(ax, title):
    ax.set_facecolor(DARK)
    ax.set_title(title, color=TEXT, fontsize=11, fontweight='bold', pad=8)
    ax.tick_params(colors=TEXT, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')

# 1. CYP allele frequency by population
ax = axes[0, 0]
style_ax(ax, '1. CYP2D6 & CYP2C19 Allele Frequencies by Population')
x = np.arange(N_POPS)
width = 0.2
bars1 = ax.bar(x - width*1.5, [cyp2d6_4_freq[p]*100 for p in POPULATIONS], width,
               label='CYP2D6*4 (PM)', color=ACCENT2, alpha=0.85)
bars2 = ax.bar(x - width*0.5, [cyp2c19_2_freq[p]*100 for p in POPULATIONS], width,
               label='CYP2C19*2 (PM)', color=ACCENT, alpha=0.85)
# CYP2D6*10 (IM)
cyp2d6_10_freq = {'EUR': 0.05, 'AFR': 0.06, 'EAS': 0.35, 'SAS': 0.20}
bars3 = ax.bar(x + width*0.5, [cyp2d6_10_freq[p]*100 for p in POPULATIONS], width,
               label='CYP2D6*10 (IM)', color=ACCENT3, alpha=0.85)
# CYP2C19*17 (UM)
cyp2c19_17_freq = {'EUR': 0.29, 'AFR': 0.24, 'EAS': 0.27, 'SAS': 0.20}
bars4 = ax.bar(x + width*1.5, [cyp2c19_17_freq[p]*100 for p in POPULATIONS], width,
               label='CYP2C19*17 (UM)', color='#d2a8ff', alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(POPULATIONS, color=TEXT, fontsize=9)
ax.set_ylabel('Allele Frequency (%)', color=TEXT, fontsize=9)
ax.legend(fontsize=7, facecolor='#21262d', labelcolor=TEXT)

# 2. Metabolizer phenotype distribution
ax = axes[0, 1]
style_ax(ax, '2. Metabolizer Phenotype Distribution')
phenotype_order = ['PM', 'IM', 'NM', 'UM']
colors_ph = [ACCENT2, 'yellow', ACCENT3, '#d2a8ff']
x = np.arange(len(phenotype_order))
width = 0.2
for g_idx, gene in enumerate(cyp_genes):
    counts = [np.sum(phenotype_arr[gene] == ph) for ph in phenotype_order]
    ax.bar(x + (g_idx - 1.5) * width, counts, width, label=gene,
           color=['#58a6ff', '#f78166', '#3fb950', '#d2a8ff'][g_idx], alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(phenotype_order, color=TEXT, fontsize=9)
ax.set_ylabel('Number of Patients', color=TEXT, fontsize=9)
ax.legend(fontsize=8, facecolor='#21262d', labelcolor=TEXT)

# 3. ADR prediction ROC curve
ax = axes[0, 2]
style_ax(ax, f'3. ADR Prediction ROC Curve (AUC={auc:.3f})')
ax.plot(fpr_list, tpr_list, color=ACCENT2, lw=2.5, label=f'PGx Model (AUC={auc:.3f})')
ax.plot([0, 1], [0, 1], color='#8b949e', lw=1.5, ls='--', label='Random (AUC=0.5)')
ax.fill_between(fpr_list, tpr_list, alpha=0.15, color=ACCENT2)
ax.set_xlabel('False Positive Rate', color=TEXT, fontsize=9)
ax.set_ylabel('True Positive Rate', color=TEXT, fontsize=9)
ax.legend(fontsize=9, facecolor='#21262d', labelcolor=TEXT)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.05)

# 4. Drug-gene interaction heatmap
ax = axes[1, 0]
style_ax(ax, '4. Drug-Gene Interaction Heatmap')
im = ax.imshow(dgi_matrix, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
ax.set_xticks(range(N_DRUGS_PGX))
ax.set_xticklabels(drugs_pgx, color=TEXT, fontsize=7, rotation=45)
ax.set_yticks(range(N_CYPS))
ax.set_yticklabels(cyp_genes, color=TEXT, fontsize=9)
for i in range(N_CYPS):
    for j in range(N_DRUGS_PGX):
        ax.text(j, i, f'{dgi_matrix[i,j]:.2f}', ha='center', va='center',
                color='black' if dgi_matrix[i,j] > 0.6 else 'white', fontsize=6)
cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.ax.tick_params(colors=TEXT, labelsize=7)
cbar.set_label('Interaction Score', color=TEXT, fontsize=8)

# 5. Population stratification (PCA-style scatter)
ax = axes[1, 1]
style_ax(ax, '5. Population Stratification')
pop_colors = {'EUR': ACCENT, 'AFR': ACCENT2, 'EAS': ACCENT3, 'SAS': '#d2a8ff'}
# Simulate PC1/PC2 based on population
pc1_means = {'EUR': -1.5, 'AFR': 1.8, 'EAS': 0.5, 'SAS': -0.3}
pc2_means = {'EUR': 0.5, 'AFR': -0.8, 'EAS': 1.5, 'SAS': -1.2}
for pop in POPULATIONS:
    mask = patient_pop == pop
    n_pop = mask.sum()
    pc1 = np.random.normal(pc1_means[pop], 0.5, n_pop)
    pc2 = np.random.normal(pc2_means[pop], 0.5, n_pop)
    ax.scatter(pc1, pc2, c=pop_colors[pop], alpha=0.4, s=10, label=f'{pop} (n={n_pop})')
ax.set_xlabel('PC1 (Ancestry)', color=TEXT, fontsize=9)
ax.set_ylabel('PC2 (Ancestry)', color=TEXT, fontsize=9)
ax.legend(fontsize=8, facecolor='#21262d', labelcolor=TEXT)

# 6. Phenotype-outcome correlation
ax = axes[1, 2]
style_ax(ax, '6. Phenotype-ADR Outcome Correlation')
x = np.arange(len(phenotype_order))
width = 0.2
for g_idx, gene in enumerate(cyp_genes):
    rates = [pm_adr_rates[gene].get(ph, 0) for ph in phenotype_order]
    ax.bar(x + (g_idx - 1.5) * width, rates, width, label=gene,
           color=['#58a6ff', '#f78166', '#3fb950', '#d2a8ff'][g_idx], alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(phenotype_order, color=TEXT, fontsize=9)
ax.set_ylabel('ADR Rate (%)', color=TEXT, fontsize=9)
ax.legend(fontsize=8, facecolor='#21262d', labelcolor=TEXT)

# 7. Star allele network (CYP2D6)
ax = axes[2, 0]
style_ax(ax, '7. CYP2D6 Star Allele Network')
cyp2d6_alleles = list(star_alleles['CYP2D6'].keys())
n_alleles = len(cyp2d6_alleles)
angles = np.linspace(0, 2 * np.pi, n_alleles, endpoint=False)
x_pos = np.cos(angles)
y_pos = np.sin(angles)
phenotype_colors_allele = {
    '*1': ACCENT3, '*2': ACCENT3, '*3': ACCENT2, '*4': ACCENT2,
    '*10': 'yellow', '*17': 'yellow', '*xN': '#d2a8ff'
}
phenotype_labels_allele = {
    '*1': 'NM', '*2': 'NM', '*3': 'PM', '*4': 'PM',
    '*10': 'IM', '*17': 'IM', '*xN': 'UM'
}
# Draw connections between alleles with similar phenotypes
for i in range(n_alleles):
    for j in range(i+1, n_alleles):
        a1, a2 = cyp2d6_alleles[i], cyp2d6_alleles[j]
        if phenotype_labels_allele.get(a1) == phenotype_labels_allele.get(a2):
            ax.plot([x_pos[i], x_pos[j]], [y_pos[i], y_pos[j]],
                    color='#30363d', alpha=0.5, lw=1)
node_colors = [phenotype_colors_allele.get(a, ACCENT) for a in cyp2d6_alleles]
ax.scatter(x_pos, y_pos, s=300, c=node_colors, zorder=5, edgecolors='white', lw=1.5)
for i, (x, y) in enumerate(zip(x_pos, y_pos)):
    ax.text(x * 1.35, y * 1.35, cyp2d6_alleles[i], ha='center', va='center',
            color=TEXT, fontsize=8, fontweight='bold')
ax.set_xlim(-1.8, 1.8)
ax.set_ylim(-1.8, 1.8)
ax.axis('off')
ax.set_facecolor(DARK)
# Legend
legend_patches = [mpatches.Patch(color=ACCENT3, label='NM'),
                  mpatches.Patch(color='yellow', label='IM'),
                  mpatches.Patch(color=ACCENT2, label='PM'),
                  mpatches.Patch(color='#d2a8ff', label='UM')]
ax.legend(handles=legend_patches, fontsize=8, facecolor='#21262d', labelcolor=TEXT, loc='lower right')

# 8. Dosing recommendation distribution
ax = axes[2, 1]
style_ax(ax, '8. Dosing Recommendations (CYP2D6)')
cyp2d6_phenotypes = phenotype_arr['CYP2D6']
ph_counts = {ph: (cyp2d6_phenotypes == ph).sum() for ph in phenotype_order}
rec_labels = [f'{ph}\n({dosing_recs[ph]})' for ph in phenotype_order]
colors_rec = [ACCENT2, 'yellow', ACCENT3, '#d2a8ff']
bars = ax.bar(range(len(phenotype_order)), [ph_counts.get(ph, 0) for ph in phenotype_order],
              color=colors_rec, edgecolor='#0d1117', alpha=0.85)
ax.set_xticks(range(len(phenotype_order)))
ax.set_xticklabels(rec_labels, color=TEXT, fontsize=7)
ax.set_ylabel('Number of Patients', color=TEXT, fontsize=9)
for bar, ph in zip(bars, phenotype_order):
    count = ph_counts.get(ph, 0)
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
            f'{count}\n({count/N_PATIENTS*100:.1f}%)', ha='center', va='bottom',
            color=TEXT, fontsize=7)

# 9. Summary
ax = axes[2, 2]
style_ax(ax, '9. Analysis Summary')
ax.axis('off')
pm_total = sum((phenotype_arr[gene] == 'PM').sum() for gene in cyp_genes)
um_total = sum((phenotype_arr[gene] == 'UM').sum() for gene in cyp_genes)
summary_lines = [
    ('Patients Analyzed', f'{N_PATIENTS}'),
    ('Populations', f'{N_POPS} (EUR/AFR/EAS/SAS)'),
    ('CYP Genes', f'{N_CYPS}'),
    ('Drugs Analyzed', f'{N_DRUGS_PGX}'),
    ('ADR Prediction AUC', f'{auc:.3f}'),
    ('Overall ADR Rate', f'{adr_observed.mean()*100:.1f}%'),
    ('PM Patients (any CYP)', f'{pm_total}'),
    ('UM Patients (any CYP)', f'{um_total}'),
    ('CYP2D6 PM Rate', f'{(phenotype_arr["CYP2D6"]=="PM").mean()*100:.1f}%'),
    ('CYP2C19 PM Rate', f'{(phenotype_arr["CYP2C19"]=="PM").mean()*100:.1f}%'),
]
y_pos = 0.95
for label, value in summary_lines:
    ax.text(0.05, y_pos, label + ':', color='#8b949e', fontsize=9, transform=ax.transAxes)
    ax.text(0.65, y_pos, value, color=ACCENT3, fontsize=9, fontweight='bold', transform=ax.transAxes)
    y_pos -= 0.09

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig('/mnt/shared-workspace/shared/pharmacogenomics_engine_dashboard.png',
            dpi=100, bbox_inches='tight', facecolor='#0d1117')
plt.close()

import shutil
try:
    shutil.copy(__file__, '/mnt/shared-workspace/shared/pharmacogenomics_engine.py')
except shutil.SameFileError:
    pass  # already in destination

print("=== PharmacogenomicsEngine Results ===")
print(f"Patients: {N_PATIENTS}, Populations: {POPULATIONS}")
print(f"ADR prediction AUC: {auc:.3f}")
print(f"Overall ADR rate: {adr_observed.mean()*100:.1f}%")
for gene in cyp_genes:
    for ph in ['PM', 'IM', 'NM', 'UM']:
        count = (phenotype_arr[gene] == ph).sum()
        print(f"  {gene} {ph}: {count} ({count/N_PATIENTS*100:.1f}%)")
print(f"CYP2D6*4 freq by pop: {cyp2d6_4_freq}")
print(f"CYP2C19*2 freq by pop: {cyp2c19_2_freq}")
print(f"Dashboard saved: /mnt/shared-workspace/shared/pharmacogenomics_engine_dashboard.png")
