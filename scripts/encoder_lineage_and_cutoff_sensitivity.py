import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from scipy.stats import spearmanr, rankdata
from sklearn.linear_model import HuberRegressor
d = pd.read_csv('results/XCR-19_cross_dataset_synthesis/all_pairs.csv')
LIN = {'phikon_v2':'DINOv2-style SSL','uni':'DINOv2-style SSL','uni2_h':'DINOv2-style SSL','virchow2':'DINOv2-style SSL',
       'h_optimus_0':'DINOv2-style SSL','gigapath':'DINOv2-style SSL','dinov2_b14':'DINOv2-style SSL',
       'phikon':'iBOT','lunit_dino_s16':'DINO','lunit_dino_s8':'DINO','dino_s16_imagenet':'DINO','kaiko_b16':'DINO',
       'lunit_swav_r50':'Contrastive (SwAV/MoCo)','transpath_mocov3':'Contrastive (SwAV/MoCo)',
       'resnet50':'Supervised ImageNet','vit_b16_in21k':'Supervised ImageNet','convnext_b_in22k':'Supervised ImageNet'}
d['lineage'] = d.encoder.map(LIN); assert d.lineage.notna().all()
out = {}
# ---------- 1. taxonomy cut-off sensitivity
rows = []
for rk in (0.70, 0.75, 0.80):
    for hi in (0.80, 0.85, 0.90):
        for g in (0.03, 0.05, 0.07):
            rank = d.auroc < rk; thr = (d.auroc >= hi) & (d.gap >= g)
            t = d.assign(rank=rank, thr=thr).groupby('dataset')[['rank','thr']].mean()
            for ds, r in t.iterrows():
                rows.append(dict(rank_cut=rk, auroc_cut=hi, gap_cut=g, dataset=ds, ranking_failure=r['rank'], threshold_failure=r['thr'],
                                 dominant='threshold' if r['thr'] > r['rank'] else 'ranking'))
tax = pd.DataFrame(rows); tax.to_csv('results/revision_statistics/taxonomy_cutoff_sensitivity.csv', index=False)
summ = tax.groupby('dataset').agg(thr_min=('threshold_failure','min'), thr_max=('threshold_failure','max'),
        rank_min=('ranking_failure','min'), rank_max=('ranking_failure','max'),
        share_threshold_dominant=('dominant', lambda s: (s=='threshold').mean()))
print('TAXONOMY over 27 cut-off combinations\n', summ.round(3).to_string())
# ---------- 2. encoder-level RI vs gap, partial, CIs, lineage analyses
def pspear(ri, gap, au):
    r = lambda v: rankdata(v)
    a, b, c = r(ri), r(gap), r(au)
    def res(y, x): X = np.c_[np.ones_like(x), x]; return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return spearmanr(res(a, c), res(b, c))[0]
rng = np.random.default_rng(0); B = 5000; rows = []
for ds, g in d.groupby('dataset'):
    e = g.groupby('encoder').agg(ri=('ri_cam17','first'), gap=('gap','mean'), au=('auroc','mean'), lin=('lineage','first')).reset_index()
    rho = spearmanr(e.ri, e.gap)[0]; prho = pspear(e.ri.values, e.gap.values, e.au.values)
    bs, bp, lb, lp = [], [], [], []
    for _ in range(B):
        i = rng.integers(0, len(e), len(e)); s = e.iloc[i]
        if s.ri.nunique() > 2: bs.append(spearmanr(s.ri, s.gap)[0]); bp.append(pspear(s.ri.values, s.gap.values, s.au.values))
        L = e.lin.unique(); pick = rng.choice(L, len(L)); s = pd.concat([e[e.lin == l] for l in pick])
        if s.ri.nunique() > 2: lb.append(spearmanr(s.ri, s.gap)[0]); lp.append(pspear(s.ri.values, s.gap.values, s.au.values))
    lolo = [spearmanr(e[e.lin != l].ri, e[e.lin != l].gap)[0] for l in e.lin.unique()]
    lolo_p = [pspear(*(e[e.lin != l][c].values for c in ('ri','gap','au'))) for l in e.lin.unique()]
    q = lambda v: np.nanpercentile(v, [2.5, 97.5])
    rows.append(dict(dataset=ds, rho=rho, rho_ci_enc=q(bs).round(2).tolist(), rho_ci_lineage=q(lb).round(2).tolist(),
                     rho_leave_one_lineage_out=[round(min(lolo),2), round(max(lolo),2)],
                     partial=prho, partial_ci_enc=q(bp).round(2).tolist(), partial_ci_lineage=q(lp).round(2).tolist(),
                     partial_leave_one_lineage_out=[round(min(lolo_p),2), round(max(lolo_p),2)]))
rs = pd.DataFrame(rows); rs.to_csv('results/revision_statistics/ri_lineage_sensitivity.csv', index=False)
pd.set_option('display.width', 250); print('\nRI vs GAP\n', rs.round(3).to_string())
# ---------- 3. pooled model: dataset intercepts, z(RI), AUROC; encoder- and lineage-cluster bootstrap; Huber
z = (d.ri_cam17 - d.drop_duplicates('encoder').ri_cam17.mean()) / d.drop_duplicates('encoder').ri_cam17.std()
X = pd.get_dummies(d.dataset).astype(float); X['zri'] = z; X['auroc'] = d.auroc; y = d.gap.values
def fit(Xm, ym): return np.linalg.lstsq(Xm, ym, rcond=None)[0]
beta = fit(X.values, y); j = list(X.columns).index('zri')
def cboot(key):
    bb = []; groups = d[key].unique(); idx = {g: np.where(d[key] == g)[0] for g in groups}
    for _ in range(2000):
        ii = np.concatenate([idx[g] for g in rng.choice(groups, len(groups))]); bb.append(fit(X.values[ii], y[ii])[j])
    return np.percentile(bb, [2.5, 97.5])
hub = HuberRegressor(max_iter=2000).fit(X.values, y)
print('\nPOOLED RI effect per SD (gap points x100): OLS %.2f | encoder-cluster CI %s | lineage-cluster CI %s | Huber %.2f' % (
    100*beta[j], np.round(100*cboot('encoder'),2), np.round(100*cboot('lineage'),2), 100*hub.coef_[j]))
