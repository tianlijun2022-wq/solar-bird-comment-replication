# -*- coding: utf-8 -*-
"""
Author: Lijun Tian (002915@hgu.edu.cn)
Reproduction script for the Comment on
"China's solar expansion policy reduces bird diversity" (Science 393, 831).

Data source: the authors' public replication package,
  bird_repo/China-s-solar-expansion-policy-reduces-bird-diversity-main/DATA/DATA
  (https://github.com/jianke22/China-s-solar-expansion-policy-reduces-bird-diversity)

Reproduces, from the authors' raw .dta files:
  - Fig. 1: county-type composition (A), sequential R^2 decomposition of the
    TWFE model (B), standardized mean differences zero-imputed vs PSI-covered
    counties (C), and the TWFE coefficient on PSI under each sample treatment (D).
  - Fig. 2: county-year raincloud distributions 2014-2023 for PSI-covered
    counties only (A: PSI, B: PV area, C: Shannon, D: Simpson), analogous to
    Fig. S1 of Zhang et al., recomputed on PSI-covered counties.
"""

from pathlib import Path
import math

import matplotlib
matplotlib.use('Agg')      
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.patches import Wedge

plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams.update({'text.color': 'black', 'axes.labelcolor': 'black',
                     'xtick.color': 'black', 'ytick.color': 'black',
                     'axes.edgecolor': 'black',
                     'font.weight': 'bold', 'axes.titleweight': 'bold',
                     'axes.labelweight': 'bold',
                     'axes.unicode_minus': False})

# shared constants
C_D, C_N = '#b2182b', '#2166ac'                           # zero-imputed / PSI-covered
RB_COLORS = ['#2166ac', '#92c5de', '#b2182b', '#d9d9d9']  # county FE, ym FE, PSI, resid
TREND_C = '#e08214'
YEARS = list(range(2014, 2024))
CMAP = plt.cm.viridis(np.linspace(0.05, 0.9, len(YEARS)))

WS = Path(__file__).resolve().parent
repo = WS / 'bird_repo/China-s-solar-expansion-policy-reduces-bird-diversity-main'
# Accept both the original layout (DATA/*.dta) and a nested layout produced
# by some extraction settings (DATA/DATA/*.dta).
candidates = [repo / 'DATA', repo / 'DATA' / 'DATA']
base = next((p for p in candidates if (p / 'Bird.dta').exists()), None)
if base is None:
    expected = ' or '.join(str(p) for p in candidates)
    raise FileNotFoundError(
        f'Original data not found. Extract DATA.rar so that Bird.dta is in: {expected}'
    )

def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))

# ---------------------------------------------------------------------
# 1. Load the authors' data
# ---------------------------------------------------------------------
bird = pd.read_stata(str(base/'Bird.dta'))
btn  = pd.read_stata(str(base/'BTN.dta'))[['id','year','BT','BN']]
pi   = pd.read_stata(str(base/'PI.dta'))[['id','YEAR','PI']]
clim = pd.read_stata(str(base/'Climate.dta'))[['id','YEAR','Avt','Wind']].rename(columns={'Avt':'Temp'})
pdd  = pd.read_stata(str(base/'PD.dta'))[['id','YEAR','PD']]
air  = pd.read_stata(str(base/'air.dta'))[['id','YEAR','CO2','PM']]
td   = pd.read_stata(str(base/'TD.dta'))[['id','YEAR','Water','Green','Farm','Grass']]
bl   = pd.read_stata(str(base/'baseline.dta'))

pi_ctys = set(pi['id'].unique())          # counties with any PSI record
CTRL = ['Temp','Wind','Pop','Duration','Carbon','Water','Green','Farm','Grass']

bird_ids = set(bird['id'].unique())
print('Sample chain (counties):')
print(f"  Bird.dta: {len(bird_ids)}; PI.dta: {len(pi_ctys)}; "
      f"bird counties without any PSI record: {len(bird_ids - pi_ctys)}")

# ---------------------------------------------------------------------
# 2. Build the analysis sample (authors' pipeline, incl. winsorizing)
# ---------------------------------------------------------------------
def build(impute_zero):
    """Merge all tables; optionally set missing PSI to 0 (authors' choice)."""
    df = bird.merge(btn, on=['id','year'], how='left')
    for d in (pi, clim, pdd, air, td):
        df = df.merge(d, on=['id','YEAR'], how='left')
    if impute_zero:
        df['PI'] = df['PI'].fillna(0)                      # the imputation at issue
    else:
        df = df[df['id'].isin(pi_ctys)].copy()             # PSI-covered counties only
    df['BTN'] = df['BT'] / df['BN']
    df = df.dropna(subset=['PI','Temp','Wind','PD','BTN','CO2','Water','Green','Farm','Grass'])
    df['Pop'] = np.log(df['PD'])
    df['Duration'] = np.log(df['BTN'] + 1)
    df['Carbon'] = np.log(df['CO2'])
    for v in ['ShannonBD','PI'] + CTRL:                    # 1%/99% winsorizing, as in authors' code
        lo, hi = df[v].quantile(0.01), df[v].quantile(0.99)
        df[v] = df[v].clip(lo, hi)
    return df

def drop_singletons(df):
    """Iteratively drop counties contributing a single observation (FE requirement)."""
    while True:
        cnt = df.groupby('id')['id'].transform('size')
        if not (cnt <= 1).any():
            break
        df = df[cnt > 1]
    return df

dfA_full = build(True)                    # analysis sample before singleton drop
dfR_orig = drop_singletons(build(True))   # original treatment (missing PSI = 0)
dfR_drop = drop_singletons(build(False))  # zero-imputed counties dropped

n_imp_full = len(set(dfA_full['id']) - pi_ctys)
n_cov_full = len(set(dfA_full['id']) & pi_ctys)
print(f"  after control-variable filtering: missing-PSI {n_imp_full} / covered {n_cov_full}")
print(f"  after singleton drop: zero-imputed {len(set(dfR_orig['id']) - pi_ctys)} / "
      f"covered {len(set(dfR_orig['id']) & pi_ctys)}")
print(f"  regression sample: N={len(dfR_orig)} obs, {dfR_orig['id'].nunique()} counties, "
      f"{dfR_orig['year'].nunique()} year-months")
print(f"  PSI-covered-only sample: N={len(dfR_drop)} obs, {dfR_drop['id'].nunique()} counties")

# ---------------------------------------------------------------------
# 3. Panel A data: county-type composition (name-suffix method; the only
#    county-level '区' not administered as districts are 神农架林区 and 六枝特区)
# ---------------------------------------------------------------------
county_names = bird.drop_duplicates('id').set_index('id')['县']

def is_district_name(name):
    s = str(name)
    return s.endswith('区') and s not in ('神农架林区', '六枝特区')

cty = dfR_orig.groupby(['id']).size().rename('n').reset_index()
cty['imputed'] = (~cty['id'].isin(pi_ctys)).astype(int)
cty['district'] = cty['id'].map(county_names).apply(is_district_name)
comp = cty.groupby(['imputed','district']).size().unstack(fill_value=0)
n_imp_d, n_imp = int(comp.loc[1, True]), int(comp.loc[1].sum())
n_cov_d, n_cov = int(comp.loc[0, True]), int(comp.loc[0].sum())
print(f"\nPanel A: zero-imputed {n_imp} counties, municipal districts {n_imp_d} ({100*n_imp_d/n_imp:.1f}%)")
print(f"         PSI-covered {n_cov} counties, municipal districts {n_cov_d} ({100*n_cov_d/n_cov:.1f}%)")

# ---------------------------------------------------------------------
# 4. Panel B/D: TWFE by within transformation (county + year-month means)
# ---------------------------------------------------------------------
def resid_on_groups(v, groups_list, tol=1e-13, maxit=500):
    out = v.astype(float).copy()
    for it in range(maxit):
        prev = out.copy()
        for fe in groups_list:
            g = pd.factorize(fe)[0]
            out -= pd.Series(out).groupby(g).transform('mean').to_numpy()
        if np.abs(out - prev).max() < tol:
            break
    return out

def twfe(df):
    """TWFE coefficient on PSI with controls; county-clustered SE."""
    y = resid_on_groups(df['ShannonBD'], [df['id'], df['year']]).to_numpy(float)
    Xc = np.column_stack([resid_on_groups(df[v], [df['id'], df['year']]).to_numpy(float)
                          for v in ['PI'] + CTRL])
    b, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    res = y - Xc @ b
    N = len(y)
    k = Xc.shape[1]
    Gc = df['id'].nunique()
    Gym = df['year'].nunique()
    g = pd.factorize(df['id'])[0]
    meat = np.zeros((Gc, k))
    for j in range(k):
        np.add.at(meat[:, j], g, Xc[:, j] * res)
    inv = np.linalg.inv(Xc.T @ Xc)
    V = inv @ (meat.T @ meat) @ inv
    se = np.sqrt(V[0, 0] * (Gc / (Gc - 1)) * ((N - 1) / (N - Gc - Gym - k)))
    return b[0], se

def r2_decomp(df):
    """Sequential R^2 decomposition on the authors' Table-1-column-1 spec
    (ShannonBD ~ PSI + county FE + year-month FE, no other controls)."""
    y = df['ShannonBD'].to_numpy(float)
    SST = ((y - y.mean())**2).sum()
    N = len(y)
    Gc = df['id'].nunique()
    Gym = df['year'].nunique()
    r2 = lambda r: 1 - (r**2).sum() / SST
    R2_cty = r2(resid_on_groups(y, [df['id']]))
    r_fe = resid_on_groups(y, [df['id'], df['year']])
    R2_fe = r2(r_fe)
    Xp = resid_on_groups(df['PI'].to_numpy(float), [df['id'], df['year']]).reshape(-1, 1)
    b = ((Xp.T @ r_fe) / (Xp.T @ Xp))[0, 0]
    R2_full = r2(r_fe - Xp[:, 0] * b)
    adj = 1 - (1 - R2_full) * (N - 1) / (N - Gc - Gym - 1 - 1)
    return dict(cty=R2_cty*100, ym=(R2_fe-R2_cty)*100, psi=(R2_full-R2_fe)*100,
                unx=(1-R2_full)*100, tot=R2_full*100, adj=adj*100)

r_orig, r_drop = r2_decomp(dfR_orig), r2_decomp(dfR_drop)
b_orig, se_orig = twfe(dfR_orig)
b_drop, se_drop = twfe(dfR_drop)
print(f"\nPanel B: original sample  R2={r_orig['tot']:.1f}% (adj {r_orig['adj']:.2f}%), "
      f"county FE {r_orig['cty']:.1f}%, year-month FE {r_orig['ym']:.1f}%, PSI {r_orig['psi']:.3f}%")
print(f"         PSI-covered only R2={r_drop['tot']:.1f}% (adj {r_drop['adj']:.2f}%), "
      f"county FE {r_drop['cty']:.1f}%, year-month FE {r_drop['ym']:.1f}%, PSI {r_drop['psi']:.3f}%")
print(f"\nPanel D: TWFE coef on PSI, original sample  {b_orig:+.4f} (SE {se_orig:.4f}, t={b_orig/se_orig:+.2f})")
print(f"         TWFE coef on PSI, PSI-covered only {b_drop:+.4f} (SE {se_drop:.4f}, t={b_drop/se_drop:+.2f})")
print(f"         attenuation: {100*(1 - b_drop/b_orig):.0f}%")

# ---------------------------------------------------------------------
# 5. Panel C: standardized mean differences (county level)
# ---------------------------------------------------------------------
dfC = dfR_orig.copy()
dfC['imputed'] = (~dfC['id'].isin(pi_ctys)).astype(int)
cty2 = dfC.groupby(['id','imputed']).agg(
    ShannonBD=('ShannonBD','mean'), Simpson=('SimpsonBD','mean'), Duration=('Duration','mean'),
    Temp=('Temp','mean'), Wind=('Wind','mean'), Pop=('Pop','mean'),
    Water=('Water','mean'), Green=('Green','mean'),
    Farm=('Farm','mean'), Grass=('Grass','mean'),
    obs_months=('ShannonBD','size'), years=('YEAR','nunique')).reset_index()
VARS = [('obs_months', 'Birdwatching months'), ('years', 'Years covered'),
        ('ShannonBD', 'Shannon diversity'), ('Simpson', 'Simpson diversity'),
        ('Duration', 'Effort per record (ln)'),
        ('Pop', 'Population density (ln)'),
        ('Green', 'Forest+shrub share'), ('Farm', 'Cropland share'),
        ('Grass', 'Grassland share'), ('Water', 'Water share')]
smd = []
print('\nPanel C: standardized mean differences (zero-imputed minus PSI-covered):')
for v, lab in VARS:
    a = cty2.loc[cty2.imputed == 1, v]
    b_cov = cty2.loc[cty2.imputed == 0, v]
    sd = np.sqrt((a.var(ddof=1) + b_cov.var(ddof=1)) / 2)
    d = (a.mean() - b_cov.mean()) / sd
    se = np.sqrt(1/len(a) + 1/len(b_cov) + d**2 / (2 * (len(a) + len(b_cov))))
    smd.append((lab, d, se))
    print(f"  {lab:26s} d={d:+.3f}  t={d/se:+.2f}  (means {a.mean():.3f} vs {b_cov.mean():.3f})")

# ---------------------------------------------------------------------
# 6. Additional statistics quoted in the letter
# ---------------------------------------------------------------------
# differential diversity trend: ShannonBD ~ year * zero-imputed (obs level)
df_trend = dfR_orig.copy()
df_trend['imp'] = (~df_trend['id'].isin(pi_ctys)).astype(int)
d2 = df_trend[['ShannonBD','YEAR','imp']].dropna()
d2['yc'] = d2['YEAR'] - d2['YEAR'].mean()
X = np.column_stack([np.ones(len(d2)), d2['yc'], d2['imp'], d2['yc'] * d2['imp']])
y = d2['ShannonBD'].to_numpy()
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
res = y - X @ beta
vb = ((res @ res) / (len(y) - X.shape[1])) * np.linalg.inv(X.T @ X)
print(f"\nLetter statistics:")
print(f"  differential diversity trend: {beta[3]:+.4f}/year (t={beta[3]/np.sqrt(vb[3,3]):.1f})")
bm = df_trend.groupby(['id','imp']).size().groupby('imp').mean()
print(f"  birdwatching county-months: zero-imputed {bm[1]:.1f} vs covered {bm[0]:.1f}")

# PSI vs actual PV area, on the published sample (missing PSI set to 0)
r_pa = bl[['PI','Area']].corr().iloc[0, 1]
print(f"  corr(PSI, PV area) = {r_pa:.3f} (baseline.dta, all county-years incl. imputed zeros)")

# Fig. 2 panel data: PSI-covered counties only, 2014-2023
covered_ids = set(df_trend.loc[df_trend.imp == 0, 'id'])
bl2 = bl[bl['id'].isin(covered_ids)].copy()
simp = (bird[bird['id'].isin(covered_ids)]
        .groupby(['id','YEAR'])['SimpsonBD'].mean().reset_index())
print(f"\nFig. 2: {bl2['id'].nunique()} PSI-covered counties in all panels")
print(f"  PSI annual means:     {bl2.groupby('YEAR')['PI'].mean().round(2).iloc[[0,-1]].to_dict()}")
print(f"  PV area annual means: {bl2.groupby('YEAR')['Area'].mean().round(3).iloc[[0,-1]].to_dict()}")
print(f"  Shannon annual means: {bl2.groupby('YEAR')['ShannonBD'].mean().round(2).iloc[[0,-1]].to_dict()}")
print(f"  Simpson annual means: {simp.groupby('YEAR')['SimpsonBD'].mean().round(2).iloc[[0,-1]].to_dict()}")

# ---------------------------------------------------------------------
# 7. Fig. 1 (2x2，ABCD) 
# ---------------------------------------------------------------------
fig = plt.figure(figsize=(13.5, 9.4))
gs = fig.add_gridspec(2, 2, left=0.155, right=0.985, top=0.94, bottom=0.085,
                      hspace=0.42, wspace=0.30, height_ratios=[1.0, 1.05])

# A: county-type pies
gsA = gs[0, 0].subgridspec(1, 2, wspace=0.42)
for k, (nd, nn, lab) in enumerate([
        (n_imp_d, n_imp - n_imp_d, f'Zero-imputed counties\n(n={n_imp})'),
        (n_cov_d, n_cov - n_cov_d, f'PSI-covered counties\n(n={n_cov})')]):
    ax = fig.add_subplot(gsA[k])
    vals = [nd, nn]
    tot = sum(vals)
    fr = [v / tot for v in vals]
    small = 0 if fr[0] < fr[1] else 1
    sa = 360*(fr[0] + fr[1]/2) if small == 1 else 360*fr[0]/2  
    wedges, _ = ax.pie(vals, colors=[C_D, C_N], startangle=sa, counterclock=False,
                       radius=2.0, center=(0, 0),
                       wedgeprops=dict(edgecolor='white', linewidth=1.5))
    for i, (w, v) in enumerate(zip(wedges, vals)):
        if i != small:
            ang = np.deg2rad((w.theta1 + w.theta2) / 2)
            ax.text(1.20*np.cos(ang), 1.20*np.sin(ang), f'{100*v/tot:.1f}%',
                    ha='center', va='center', color='white', fontsize=12.5, fontweight='bold')
        else:
            ax.text(2.18, 0.0, f'{100*v/tot:.1f}%', ha='left', va='center',
                    color=(C_D if i == 0 else C_N), fontsize=11.5, fontweight='bold')
    ax.set_title(lab, fontsize=11, pad=2, y=1.02)
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.15, 2.25)
    ax.set_aspect('equal')
fig.text(0.135, 0.955, 'A', fontsize=15, fontweight='bold')

# B: R^2 decomposition pies
gsB = gs[0, 1].subgridspec(1, 2, wspace=0.42)
for k, (r, lab) in enumerate([(r_orig, f'Original sample\n(n={n_imp + n_cov})'),
                              (r_drop, f'PSI-covered counties\n(n={n_cov})')]):
    ax = fig.add_subplot(gsB[k])
    vals = [r['cty'], r['ym'], r['psi'], r['unx']]
    wedges, _ = ax.pie(vals, colors=RB_COLORS, startangle=90, counterclock=False,
                       radius=2.0, wedgeprops=dict(edgecolor='white', linewidth=1.2))
    for w, v in zip(wedges, vals):
        if v < 1.5:
            continue
        ang = np.deg2rad((w.theta1 + w.theta2) / 2)
        if v > 12:
            ax.text(1.24*np.cos(ang), 1.24*np.sin(ang), f'{v:.1f}%', ha='center',
                    va='center', fontsize=11.5, color='white', fontweight='bold')
        else:
            ax.text(2.28*np.cos(ang), 2.28*np.sin(ang), f'{v:.1f}%', ha='center',
                    va='center', fontsize=11.5, color='black')
    # symbolic PSI sliver (true share too small to see); label reports the true value
    a0 = 90 - 3.6 * (r['cty'] + r['ym'])
    ax.add_patch(Wedge((0, 0), 2.0, a0 - 2.2, a0,
                       facecolor='#b2182b', edgecolor='white', linewidth=1.2))
    amid = np.deg2rad(a0 - 1.1)
    ax.annotate(f'PSI: {r["psi"]:.3f}%', xy=(2.02*np.cos(amid), 2.02*np.sin(amid)),
                xytext=(0.95, -2.52), ha='left', va='center', fontsize=11.5,
                color='#b2182b', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#b2182b', lw=1.1))
    ax.set_title(f'{lab}\n$R^2$={r["tot"]:.1f}% (adj. {r["adj"]:.1f}%)', fontsize=11, pad=2, y=1.02)
    ax.set_xlim(-2.2, 2.95)
    ax.set_ylim(-2.95, 2.25)
    ax.set_aspect('equal')
fig.text(0.615, 0.955, 'B', fontsize=15, fontweight='bold')

# C: SMD forest plot
axC = fig.add_subplot(gs[1, 0])
labels = [s[0] for s in smd]
ds = [s[1] for s in smd]
ses = [s[2] for s in smd]
ys = np.arange(len(smd))[::-1]
for yy, d, se in zip(ys, ds, ses):
    color = C_D if abs(d / se) > 1.96 else '#888888'
    axC.hlines(yy, d - 1.96*se, d + 1.96*se, color=color, lw=1.8)
    axC.scatter([d], [yy], s=44, color=color, zorder=3, edgecolor='white', linewidth=0.6)
axC.axvline(0, color='#444444', ls='--', lw=1)
axC.set_yticks(ys)
axC.set_yticklabels(labels, fontsize=10.5)
axC.set_xlabel('Standardized mean difference\n(Zero-imputed minus PSI-covered)', fontsize=10.5)
axC.set_title('C', fontsize=15, fontweight='bold', loc='left', pad=8)

# D: TWFE coefficients 
axD = fig.add_subplot(gs[1, 1])
ests = [('Original TWFE coefficient', b_orig, se_orig),
        ('Drop zero-imputed counties', b_drop, se_drop)]
yc = [1.5, 0.5]
for yy, (lab, b, se) in zip(yc, ests):
    pval = 2 * (1 - norm_cdf(abs(b / se)))
    ptxt = 'P < 0.001' if pval < 0.001 else f'P = {pval:.3f}'
    color = C_D if pval < 0.05 else '#888888'
    axD.hlines(yy, b - 1.96*se, b + 1.96*se, color=color, lw=2)
    axD.scatter([b], [yy], s=58, color=color, zorder=3, edgecolor='white', linewidth=0.7)
    axD.text(-0.050, yy, lab, ha='left', va='center', fontsize=11, color='black')
    axD.text(b, yy - 0.14, f'{b:+.4f}  ({ptxt})', ha='center', va='top', fontsize=10.5,
             color='black', fontweight='bold', zorder=4,
             bbox=dict(facecolor='#EAEAF2', edgecolor='none', pad=1.6))
axD.axvline(0, color='#444444', ls='--', lw=1, zorder=1)
axD.set_yticks([])
axD.set_ylim(0, 2)
axD.set_xlabel('TWFE coefficient on PSI (95% CI)', fontsize=11)
axD.set_xlim(-0.052, 0.010)
axD.set_title('D', fontsize=15, fontweight='bold', loc='left', pad=8)

hA = [plt.Rectangle((0,0),1,1,color=c) for c in [C_D, C_N]]
fig.legend(hA, ['Municipal districts', 'Non-district counties'],
           fontsize=10, loc='upper center', bbox_to_anchor=(0.335, 0.588), ncol=2, frameon=False)
hB = [plt.Rectangle((0,0),1,1,color=c) for c in RB_COLORS]
fig.legend(hB, ['County FE', 'Year-month FE', 'PSI', 'Unexplained'],
           fontsize=10, loc='upper center', bbox_to_anchor=(0.800, 0.588), ncol=4,
           frameon=False, columnspacing=1.2)
out1 = WS / 'fig_1_abcd.png'
fig.savefig(out1, dpi=2000)
plt.close(fig)
print('\nsaved:', out1)

# ---------------------------------------------------------------------
# 8. Fig. 2 (Fig. S1 analogue, 2014-2023, PSI-covered counties only)
# ---------------------------------------------------------------------
def lighten(c, f=0.45):
    r, g, b = mcolors.to_rgb(c)
    return (r + (1-r)*f, g + (1-g)*f, b + (1-b)*f)

def raincloud(ax, df, var, ylabel, letter):
    rng = np.random.default_rng(42)
    for i, yr in enumerate(YEARS):
        v = df.loc[df.YEAR == yr, var].dropna().to_numpy()
        if len(v) < 5:
            continue
        c = CMAP[i]
        vp = ax.violinplot([v], positions=[i + 0.18], widths=0.40, showextrema=False, points=200)
        for body in vp['bodies']:
            body.set_facecolor(lighten(c))
            body.set_edgecolor('none')
            body.set_alpha(0.75)
            for p in body.get_paths():
                p.vertices[:, 0] = np.clip(p.vertices[:, 0], i + 0.18, None)
        bp = ax.boxplot([v], positions=[i], widths=0.16, patch_artist=True, showfliers=False,
                        medianprops=dict(color='black', lw=1.2),
                        whiskerprops=dict(color=c), capprops=dict(color=c))
        for box in bp['boxes']:
            box.set_facecolor(c)
            box.set_alpha(0.9)
            box.set_edgecolor('none')
        ax.scatter(i + rng.uniform(-0.36, -0.20, size=len(v)), v, s=0.8,
                   color=c, alpha=0.25, linewidths=0)
    means = [df.loc[df.YEAR == yr, var].mean() for yr in YEARS]
    xs = np.arange(len(YEARS))
    k, b0 = np.polyfit(xs, means, 1)
    xf = np.linspace(xs[0] - 0.3, xs[-1] + 0.3, 60)
    ax.plot(xf, k * xf + b0, ls='--', color=TREND_C, lw=2)
    ax.set_xticks(xs)
    ax.set_xticklabels(YEARS, fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xlim(-0.7, len(YEARS) - 0.3)
    ax.set_title(letter, fontsize=13, fontweight='bold', loc='left')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)

fig2, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
raincloud(axes[0,0], bl2,  'PI',        'PV policy stringency', 'A')
raincloud(axes[0,1], bl2,  'Area',      'PV area',              'B')
raincloud(axes[1,0], bl2,  'ShannonBD', 'Shannon diversity',    'C')
raincloud(axes[1,1], simp, 'SimpsonBD', 'Simpson diversity',    'D')
fig2.tight_layout()
out2 = WS / 'fig_2_abcd.png'
fig2.savefig(out2, dpi=1000)
plt.close(fig2)
print('saved:', out2)