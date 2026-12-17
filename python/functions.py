"""Shared helpers for the ADME notebook and port scripts."""
import os
from functools import lru_cache
from glob import glob
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from joblib import Parallel, delayed
from tqdm import tqdm

IKCACHE = 'autoresearch/predict_adme/_ikcache'   # compound -> _ik parquets, one per public/internal source


def cdd_vault_df(columns, vault=7108, token_file='~/.cdd_token', page_size=1000):
    """Read every molecule of a CDD vault in ONE walk of ``/vaults/{v}/molecules``.

    CDD has no server-side collection filter, so ``get_library.get_df`` repeats this walk one time per
    collection (vault 7108 has 20). One walk for everything is much faster, and it also returns the
    molecules that are in no collection. One row per (molecule, batch); a molecule with no batch gives
    one row. The columns resolve as in ``get_df`` (``get_library.ColumnResolver``: top level, batch,
    ``molecule_fields``, ``batch_fields``; cells are str, empty = no value). The name ``collection``
    gives the molecule's collection names, joined by ``;`` (empty = in no collection). GET requests
    only; the token stays in the session. Ported from MS_ML/python/functions.py (2026-11-19).

    :param list columns: CDD field names, e.g. ['name', 'collection']
    :param int vault: CDD vault id
    :param str token_file: one-line CDD token file
    :param int page_size: molecules per request
    :return: df with `columns`, one row per batch
    """
    from get_library import API_BASE, ColumnResolver, load_token, make_session
    from get_protocol_data import _paginate
    s, res = make_session(load_token(token_file)), ColumnResolver(columns)
    mols = tqdm(_paginate(s, f'{API_BASE}/vaults/{vault}/molecules', page_size=page_size), desc='CDD molecules', unit='mol')
    rows = [res.resolve_row(m, b, ';'.join(c['name'] for c in (m.get('collections') or []) if isinstance(c, dict) and c.get('name')))
            for m in mols for b in (m.get('batches') or [None])]
    res.warn_unmatched()   # a name that matches no CDD field gives an empty column and a WARN line, as in get_df
    return pd.DataFrame(rows, columns=columns)


def smiles_to_inchikeys(smiles, n_jobs=32, chunk=2000, v=True):
    """Parallel SMILES -> InChIKey with a progress bar.

    Batches the RDKit parse + InChIKey over n_jobs processes and shows one tqdm bar over completed
    batches. Much faster than a per-row comprehension for large sets (e.g. the ~330k MDCK frame).

    :param iterable smiles: SMILES strings
    :param int n_jobs: worker processes
    :param int chunk: SMILES per batch (one tqdm tick per batch)
    :param bool v: show the progress bar
    :return list: InChIKeys aligned to `smiles`; None for an unparseable/non-string SMILES
    """
    smiles = list(smiles)

    def _batch(batch):
        out = []
        for s in batch:
            m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
            out.append(Chem.MolToInchiKey(m) if m else None)
        return out

    # split into batches, run in parallel, keep submission order (return_as='generator')
    batches = [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)]
    gen = Parallel(n_jobs=n_jobs, return_as='generator')(delayed(_batch)(b) for b in batches)
    res = list(tqdm(gen, total=len(batches), disable=not v, desc='InChIKey'))
    return [ik for r in res for ik in r]


@lru_cache(maxsize=8)
def _load_ikcache(ikcache, id_col):
    """Read every <source>.parquet in the cache directory into one compound -> InChIKey dict (cached)."""
    ikmap = {}
    for f in sorted(glob(os.path.join(ikcache, '*.parquet'))):
        c = pd.read_parquet(f, columns=[id_col, '_ik'])
        ikmap.update(zip(c[id_col], c['_ik']))
    return ikmap


def inchikeys_for(df, id_col='compound', smiles_col='smiles', level='exact', ikcache=IKCACHE, v=False):
    """InChIKeys for a frame, from the `_ikcache` parquets first and RDKit only for what they miss.

    :param dataframe df: must contain id_col and smiles_col
    :param str level: 'exact' = the full 27-char key; 'skeleton' = block 1 only (14 chars), which also
        matches salts, stereoisomers, tautomers and charge states of the same connectivity
    :param str ikcache: directory of <source>.parquet files with columns [compound, _ik]
    :return series: keys aligned to df.index; an unparseable SMILES stays NaN
    """
    # one compound -> _ik lookup across every cached source (built once per directory)
    ikmap = _load_ikcache(ikcache, id_col)
    ik = pd.Series([ikmap.get(c) for c in df[id_col]], index=df.index, dtype=object)
    # RDKit fallback for the compounds the cache does not carry
    if ik.isna().any():
        ik.loc[ik.isna()] = smiles_to_inchikeys(df.loc[ik.isna(), smiles_col], v=v)
    return ik.str[:14] if level == 'skeleton' else ik


def drop_internal_twins(pub, internal, level='exact', id_col='compound', smiles_col='smiles',
                        ikcache=IKCACHE, v=True):
    """Remove every public row that is the SAME MOLECULE as an internal compound (leak control).

    A public row whose InChIKey matches an internal one must not pretrain a transfer model: the frozen
    encoder AND the loaded FFN head can carry a memorized molecule->value mapping into the finetune, even
    though no internal label ever enters the pretrain. Mirrors what `DATA.get_internal_public_sets` does
    for the RF augmented arms. `level='none'` disables the filter and returns `pub` unchanged.

    :param dataframe pub: public frame (the pretrain pool)
    :param dataframe internal: internal frame (every compound that can appear in a validation fold)
    :param str level: 'exact' | 'skeleton' | 'none'; see `inchikeys_for`
    :param bool v: print the dropped count
    :return tuple: (pub without the twins, boolean mask of the dropped rows on the ORIGINAL pub index)
    """
    if level == 'none':
        return pub, pd.Series(False, index=pub.index)
    # match public against internal on the requested key, then drop the matches
    keys_int = set(inchikeys_for(internal, id_col, smiles_col, level, ikcache).dropna())
    leak = inchikeys_for(pub, id_col, smiles_col, level, ikcache).isin(keys_int)
    if v:
        print(f'> leak control ({level}): dropped {int(leak.sum())} of {len(pub)} public rows '
              f'sharing a molecule with the {len(internal)} internal compounds')
    return pub[~leak].reset_index(drop=True), leak


# raw assay units -> modelling space, mirroring the transforms in ADME_build_ML._TF. Defined here
# rather than imported, because ADME_build_ML imports THIS module (an import back would be circular).
_ROUND_TRIP_TF = {'log10':     lambda v: np.log10(v),
                  'logit_pct': lambda v: np.log10(v / (100.0 - v)),
                  'identity':  lambda v: v}


def ordered_endpoints(params):
    """
    -Endpoint keys in the canonical DISPLAY order, so every figure puts the bars/panels in the same
     places. The order is the webapp column order (config webapp.endpoint_order); an endpoint that key
     omits is appended, so a new config endpoint is never silently dropped from a figure.
     Mirrors webapp/app.py::_ordered_endpoints.
    param class params: PARAMS instance (ADME_ENDPOINTS, webapp)
    return list: endpoint keys
    """
    order = params.webapp.get('endpoint_order', [])
    return ([k for k in order if k in params.ADME_ENDPOINTS]
            + [k for k in params.ADME_ENDPOINTS if k not in order])


# the three prediction arms both bar figures show, in draw order: key -> legend label
_BAR_ARMS = {'ext_->_internal': 'Transfer (public→internal)', 'internal_cv': 'Internal CV',
             'augmented_cv': 'Public-augmented CV'}
_METRIC_LABEL = {'r2': 'in-house R² (squared Pearson)',
                 'r2det': 'in-house R²det (coefficient of determination)'}
_METRIC_SHORT = {'r2': 'R²', 'r2det': 'R²det'}


def _load_metrics_pkls(directory, endpoints, in_memory=None):
    """
    -Read <directory>/<endpoint>.pkl for each endpoint, preferring an in-memory store when given.
     A pickle may hold either the endpoint's dict or a {endpoint: dict} wrapper; both are unwrapped.
    param str directory: the metrics-pickle directory
    param list endpoints: endpoint keys to load
    param dict in_memory: results already in memory (e.g. output.metrics_results), preferred
    return tuple: ({endpoint: results}, [endpoints with no pickle])
    """
    import pickle
    out, missing = {}, []
    for ep in endpoints:
        if in_memory and ep in in_memory:
            out[ep] = in_memory[ep]
            continue
        path = os.path.join(directory, f'{ep}.pkl')
        if not os.path.exists(path):
            missing.append(ep)
            continue
        with open(path, 'rb') as fh:
            loaded = pickle.load(fh)
        out[ep] = loaded[ep] if isinstance(loaded, dict) and ep in loaded else loaded
    return out, missing


def _save_fig(fig, out_png, dpi, default_name, v=True):
    """
    -Write the figure only when dpi is given: dpi is the SAVE SWITCH, so None writes nothing.
    param str out_png: destination; None falls back to output/figures/<default_name>
    param int dpi: resolution, and the switch — None means do not write a file
    return str: the path written, or None
    """
    if dpi is None:
        return None
    out_png = out_png or os.path.join('output/figures', default_name)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches='tight')   # before show(): some backends blank the figure
    if v:
        print(f'> saved {out_png} (dpi={dpi})')
    return out_png


def plot_bar_summary_RF_all_endpoints(rf_dir, params, metric='r2', rf_results=None,
                                      out_png=None, dpi=None, v=True):
    """
    -Grouped bar summary of the RF arms over every endpoint: transfer (public->internal), internal CV
     and public-augmented CV. One model family only — see plot_bar_summary_RF_CP_all_endpoints for the
     figure that also puts chemprop and near-shell in the contest. Values come from the per-endpoint
     pickles, so nothing is refitted. Endpoints run in the canonical display order (ordered_endpoints);
     one with no pickle is skipped and named.
    param str rf_dir: params.METRICS_PKL_RF_DIR — holds <endpoint>.pkl with the 6 RF arms
    param class params: PARAMS instance (ADME_ENDPOINTS, webapp.endpoint_order, SERAC_C)
    param str metric: 'r2' (squared Pearson, affine-invariant) | 'r2det' (coeff. of determination)
    param dict rf_results: in-memory results (output.metrics_results) preferred over rf_dir
    param str out_png: PNG path; default output/figures/bar_summary_RF_<metric>.png
    param int dpi: resolution AND the save switch — None writes NO file, the figure is only shown
    param bool v: print the numbers behind the bars
    return tuple: (figure, DataFrame indexed by endpoint)
    """
    import matplotlib.pyplot as plt          # lazy: keeps this module importable without a display

    rf, missing = _load_metrics_pkls(rf_dir, ordered_endpoints(params), rf_results)
    if missing and v:
        print(f'! no RF pickle in {rf_dir} for {missing} — excluded from the figure')
    eps = [ep for ep in ordered_endpoints(params) if ep in rf]
    # one row per endpoint: the internal test size plus the chosen metric for each arm
    df = pd.DataFrame([{'n': rf[ep].get('internal_cv_metrics', {}).get('n_test', 0),
                        **{a: rf[ep].get(a + '_metrics', {}).get(metric, np.nan) for a in _BAR_ARMS}}
                       for ep in eps], index=eps)

    # R2det can go strongly negative on an uncalibrated arm -> adaptive limits; R2 keeps the fixed frame
    vals = [v2 for a in _BAR_ARMS for v2 in df[a] if np.isfinite(v2)]
    if metric == 'r2':
        lo, hi, ny = 0.0, 1.12, 1.01
    else:
        pad = 0.14 * (max(vals) - min(vals))
        lo, hi, ny = min(0.0, min(vals)) - 0.4 * pad, max(vals) + 1.6 * pad, max(vals) + 0.35 * pad

    colors = [params.SERAC_C['paper'], params.SERAC_C['ember'], params.SERAC_C['azure']]
    x = np.arange(len(eps)); w = 0.27
    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=150)
    # one value-labeled bar group per arm
    for i, (arm, label) in enumerate(_BAR_ARMS.items()):
        bars = ax.bar(x + (i - 1) * w, df[arm], w, label=label, color=colors[i],
                      edgecolor='black', linewidth=0.4)
        ax.bar_label(bars, fmt='%.2f', fontsize=6, padding=1)
    # zero reference line whenever bars go below it
    if lo < 0:
        ax.axhline(0, color='#444', lw=0.8, zorder=1)
    # internal test size on top of each endpoint
    for xi, n in zip(x, df['n']):
        ax.text(xi, ny, f'n={int(n)}', ha='center', va='bottom', fontsize=7, color='#444')
    ax.set_xticks(x); ax.set_xticklabels(eps)
    ax.set_ylabel(_METRIC_LABEL[metric]); ax.set_ylim(lo, hi)
    ax.set_title(f'ADME endpoint prediction — {_METRIC_SHORT[metric]} by RF arm (internal target)', pad=26)
    ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.13))
    ax.grid(axis='y', alpha=0.3); ax.set_axisbelow(True)
    fig.tight_layout()
    _save_fig(fig, out_png, dpi, f'bar_summary_RF_{metric}.png', v)
    if v:
        print(f'RF arms, {metric}')
        print(df.round(3).to_string())
    return fig, df


def plot_bar_summary_RF_CP_all_endpoints(rf_dir, cp_dir, params, metric='r2', clip0=True,
                                         nearshell_dir='output/results/20260831_ADME_nearshell',
                                         cp_results=None, endpoints=None, bar_width=None,
                                         out_png=None, dpi=None, v=True):
    """
    -Grouped bar summary over every endpoint: transfer (public->internal), internal CV and
     public-augmented CV. Each bar is the WINNER of RF vs chemprop (vs near-shell, augmented arm only),
     so the figure answers "how well can we predict this endpoint", not "how well does one model do".
     Values come from the per-endpoint pickles, so nothing is refitted. Endpoints run in the canonical
     display order (ordered_endpoints), and one with no RF pickle is skipped and named. `endpoints`
     narrows the figure to a subset, and the figure then becomes narrower with it.
    param str rf_dir: params.METRICS_PKL_RF_DIR — holds <endpoint>.pkl with the 6 RF arms
    param str cp_dir: params.METRICS_PKL_CP_DIR — holds <endpoint>.pkl with the 3 chemprop arms
    param class params: PARAMS instance (ADME_ENDPOINTS, webapp.endpoint_order, SERAC_C)
    param str metric: 'r2' (squared Pearson, affine-invariant) | 'r2det' (coeff. of determination)
    param bool clip0: floor negative r2det bars at 0 for readability; labels keep the TRUE value
    param str nearshell_dir: directory of nested_rf_<endpoint>.json; None or absent -> arm skipped
    param dict cp_results: in-memory chemprop results (output.metrics_results_cp) preferred over cp_dir
    param list endpoints: draw only these keys, e.g. ['chromlogd']; None draws every config endpoint
    param float bar_width: drawn width of one bar. The three bars of an endpoint sit 0.27 apart, so
        None (=0.27) makes them touch, and a smaller value such as 0.20 opens a gap between them
    param str out_png: PNG path; default output/figures/bar_summary_RF_CP_<metric>.png
    param int dpi: resolution AND the save switch — None writes NO file, the figure is only shown
    param bool v: print the per-endpoint winner table
    return tuple: (figure, summary DataFrame indexed by endpoint)
    """
    import json
    import matplotlib.pyplot as plt          # lazy: keeps this module importable without a display

    LBL = {'RF': 'RF', 'cp': 'chemprop', 'ns': 'near-shell'}
    ns_key = {'r2': 'honest_r2', 'r2det': 'honest_r2det'}[metric]

    # RF is the only mandatory source: an endpoint without its pickle has no bar to draw
    want = [ep for ep in ordered_endpoints(params) if endpoints is None or ep in endpoints]
    assert want, f'none of {endpoints} is a config endpoint: {ordered_endpoints(params)}'
    rf, missing = _load_metrics_pkls(rf_dir, want)
    if missing and v:
        print(f'! no RF pickle in {rf_dir} for {missing} — excluded from the figure')
    eps = [ep for ep in want if ep in rf]
    assert eps, f'no RF pickle in {rf_dir} for any of {want} — nothing to draw'
    # chemprop: the in-memory store wins, the pickle is the restart fallback, absent is fine
    cp, _ = _load_metrics_pkls(cp_dir, eps, cp_results)
    # near-shell scores only the augmented arm, and only where its json exists
    ns = {ep: None for ep in eps}
    if nearshell_dir:
        for ep in eps:
            path = os.path.join(nearshell_dir, f'nested_rf_{ep}.json')
            if os.path.exists(path):
                with open(path) as fh:
                    ns[ep] = json.load(fh)['nested']

    def _win(ep, arm):
        """Best (value, method) for one arm of one endpoint; RF always competes."""
        cand = {'RF': rf[ep][arm + '_metrics'][metric]}
        if arm + '_metrics' in cp.get(ep, {}):
            cand['cp'] = cp[ep][arm + '_metrics'][metric]
        if arm == 'augmented_cv' and ns[ep]:
            cand['ns'] = ns[ep][ns_key]
        best = max(cand, key=cand.get)
        return cand[best], best

    # one row per endpoint: the winning value and the winning method for each of the three arms
    rows = []
    for ep in eps:
        row = {'n': rf[ep]['internal_cv_metrics']['n_test']}
        for arm in _BAR_ARMS:
            row[arm], row[arm + '_by'] = _win(ep, arm)
        row['note'] = (cp[ep]['_grouping'] if row['augmented_cv_by'] == 'cp'
                       else ('dist060_agree' if row['augmented_cv_by'] == 'ns' else 'all public'))
        rows.append(row)
    df = pd.DataFrame(rows, index=eps)

    # clip only what is DRAWN; the label keeps the true number (marked when floored)
    clip = (metric == 'r2det') and clip0
    C = params.SERAC_C
    colors = [C['paper'], C['ember'], C['azure']]
    x = np.arange(len(eps)); w = 0.27                    # 0.27 is the SLOT, bar_width is what is drawn
    bw = w if bar_width is None else float(bar_width)
    assert 0 < bw <= w, f'bar_width must be >0 and <={w}; {bar_width} would overlap the next bar'
    # a subset gets a narrower frame; the full figure keeps its 13.5 inch width
    width = 13.5 if endpoints is None else max(7.0, min(13.5, 1.2 * len(eps) + 0.3))
    fig, ax = plt.subplots(figsize=(width, 5.6))
    for i, (arm, label) in enumerate(_BAR_ARMS.items()):
        true = df[arm].to_numpy(float)
        drawn = np.clip(true, 0.0, None) if clip else true
        bars = ax.bar(x + (i - 1) * w, drawn, bw, label=label, color=colors[i], edgecolor='#333', lw=.6)
        ax.bar_label(bars, labels=[(f'↓{t:.2f}' if (clip and t < 0) else f'{t:.2f}') for t in true],
                     fontsize=7.5, padding=1.5)
    # limits from the drawn values; squared Pearson keeps the fixed 0-1.12 frame
    vals = [v2 for arm in _BAR_ARMS for v2 in (np.clip(df[arm], 0, None) if clip else df[arm]) if np.isfinite(v2)]
    if metric == 'r2':
        lo, hi, ny = 0.0, 1.12, 1.045
    else:
        pad = 0.14 * (max(vals) - min(vals))
        lo, hi, ny = min(0.0, min(vals)) - 0.4 * pad, max(vals) + 1.6 * pad, max(vals) + 0.35 * pad
    # zero reference line whenever a bar goes below it
    if lo < 0:
        ax.axhline(0, color='#444', lw=0.8, zorder=1)
    # per-endpoint internal test size across the top
    for xi, n in zip(x, df['n']):
        ax.annotate(f'n={int(n)}', (xi, ny), ha='center', fontsize=8, color='grey')
    if endpoints:
        ax.set_xlim(-0.83, len(eps) - 1 + 0.83)          # fixed frame, so bar_width sets the drawn size
    ax.set_xticks(x); ax.set_xticklabels(eps, rotation=12)
    ax.set_ylabel(_METRIC_LABEL[metric] + (' — floored at 0' if clip else '')); ax.set_ylim(lo, hi)
    ax.grid(axis='y', alpha=.25); ax.set_axisbelow(True)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    # legend just above the axes; the title pad then clears it
    ax.legend(ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.005), frameon=False)
    ax.set_title(f'ADME endpoint prediction — {_METRIC_SHORT[metric]} by arm (internal target)',
                 pad=34, fontsize=12)
    fig.tight_layout()
    name = f"bar_summary_RF_CP_{metric}{'_' + '_'.join(eps) if endpoints else ''}.png"
    _save_fig(fig, out_png, dpi, name, v)
    if v:
        show = df.copy()
        for arm in _BAR_ARMS:
            show[arm + '_by'] = show[arm + '_by'].map(LBL)
        print(f'winner per arm, {metric} (no internal compound in any transfer training set)')
        print(show.round(3).to_string())
    return fig, df


def score_round_trip(preds, truth, endpoints, id_col='id', truth_id='name',
                     pred_col=lambda k: k + '_pred', conf_col=lambda k: k + '_confidence', v=True):
    """
    -Score ANY table of raw-unit predictions against the internal experimental truth, endpoint by
     endpoint, applying exactly the steps the training path applies so that two prediction sets stay
     comparable: the config `filter` (mdck keeps MDR1 only), `label_cap_raw` winsorization, the
     non-finite drop, and the config transform into MODELLING space. Used for the deployed-model
     round trip AND for scoring an external model (which has no confidence column).
    param dataframe preds: one row per compound; id_col joins to truth[truth_id]
    param dataframe truth: the internal experimental pull (DATA.df_internal_exp_all)
    param dict endpoints: params.ADME_ENDPOINTS (col / transform / unit / filter / label_cap_raw)
    param callable pred_col: endpoint key -> its prediction column in `preds`
    param callable conf_col: endpoint key -> its confidence column, or None when there is none
    param bool v: print how many compounds matched, and which endpoints were skipped
    return tuple: (long [compound, endpoint, real_y, pred_y, conf, resid], metrics indexed by endpoint).
        An endpoint with no prediction column is SKIPPED, so the metrics index holds only what the
        table actually predicts — check `.index` before indexing it by an endpoint name.
    """
    import ML_Reg                                    # lazy: only the notebook/runner path needs it
    rt = truth.merge(preds, left_on=truth_id, right_on=id_col, how='inner')
    if v:
        print(f'> round trip: {len(rt)} of {len(truth)} internal compounds matched a prediction')
    cols = {'R2_det': 'r2det', 'R2_pears': 'r2', 'RMSE': 'rmse', 'N': 'n_test'}
    long, metrics, skipped = [], [], []
    for k, ep in endpoints.items():
        # an external table need not predict every config endpoint -> score what it has, name the rest
        if pred_col(k) not in rt.columns:
            skipped.append(k)
            continue
        d = rt
        # mdck keeps only the MDR1 cell line, exactly as DATA._endpoint_dfs does
        if ep.get('filter'):
            d = d[d[ep['filter']['col']].astype(str).str.contains(ep['filter']['contains'], na=False)]
        tf = _ROUND_TRIP_TF[ep['transform']]
        # winsorize the truth at the training cap, so a saturated assay value is not scored as an error
        real = tf(d[ep['col']].astype(float).clip(upper=ep.get('label_cap_raw')))
        pred = tf(d[pred_col(k)].astype(float))
        m = np.isfinite(real) & np.isfinite(pred)
        cc = conf_col(k) if conf_col else None
        long.append(pd.DataFrame({'compound': d.loc[m, truth_id], 'endpoint': k,
                                  'real_y': real[m], 'pred_y': pred[m],
                                  'conf': d.loc[m, cc].astype(float) if cc else np.nan}))
        r = ML_Reg.get_reg_metrics_from_preddf(long[-1], v=False)
        metrics.append({'endpoint': k, 'unit': ep.get('unit', ''),
                        # bias = mean(pred - real): a non-zero value is exactly what R2_pears hides
                        'bias': float(np.mean(long[-1].pred_y - long[-1].real_y)),
                        **{lab: r[key] for lab, key in cols.items()}})
    if skipped and v:
        print(f'> no prediction column for {skipped} — those endpoints are absent from the result')
    long = pd.concat(long, ignore_index=True)
    long['resid'] = long['pred_y'] - long['real_y']
    return long, pd.DataFrame(metrics).set_index('endpoint')


def sol_binary_frames(test, test_MF, public, public_MF, cutoff):
    """
    -Internal and public solubility frames for a binary soluble/insoluble model, plus the two stacked.
     Each side merges its labels onto its H236 features and keeps one row per SMILES; the label becomes
     1 at or above the raw-unit cutoff. Used by the 4 evaluation arms of
     vignettes/Solubility_sticky_cmps, which each rebuilt it (moved here 2026-10-19).
    param dataframe test: internal labels (compound, smiles, label in raw uM)
    param dataframe test_MF: internal H236 features (compound + feature columns)
    param dataframe public: harmonized public rows (compound, smiles, solubility)
    param dataframe public_MF: public H236 features
    param float cutoff: raw-unit solubility cutoff; label 1 at or above it
    return tuple: (internal, public, both) — all three carry the binary label
    """
    # one row per smiles on each side
    internal = pd.merge(test, test_MF).drop_duplicates('smiles')
    public = pd.merge(public.rename(columns={'solubility': 'label'})[['compound', 'smiles', 'label']],
                      public_MF).drop_duplicates('smiles')

    # binarize at the cutoff, on both sides at once
    both = pd.concat([public, internal], ignore_index=True)
    for d in (internal, public, both):
        d['label'] = (d['label'] >= cutoff) * 1

    return internal, public, both


def nn_tanimoto_dist(query_bits, ref_bits):
    """Nearest-neighbour Tanimoto distance of every query row to the reference rows.

    0 means the reference set holds an identical fingerprint, 1 means no bit is shared with any of them.

    :param array query_bits: (n_query, n_bits) binary fingerprint matrix
    :param array ref_bits: (n_ref, n_bits) binary fingerprint matrix
    :return array: (n_query,) nearest-neighbour distance
    """
    a, b = np.asarray(query_bits, np.float32), np.asarray(ref_bits, np.float32)
    inter = a @ b.T
    return 1.0 - (inter / (a.sum(1)[:, None] + b.sum(1)[None, :] - inter + 1e-9)).max(1)


def fold_nn_dist(bits, fold_ids, ref_ids=None):
    """Nearest-neighbour Tanimoto distance of every held-out row to the rows that trained its fold.

    With `ref_ids`, measure against that fixed reference set instead of each fold's own training block.
    Mirrors how an arm was actually trained, so the distance never looks at a row the model did not see.

    :param df bits: binary fingerprint columns, indexed by compound
    :param list fold_ids: [[train_ids, test_ids], ...] as DATA builds them
    :param list ref_ids: fixed reference compounds (default: the fold's own training rows)
    :return series: nearest-neighbour distance, indexed by compound
    """
    out = {}
    for tr, te in fold_ids:
        ref = bits.loc[ref_ids if ref_ids is not None else tr].to_numpy(np.uint8)
        out.update(zip(te, nn_tanimoto_dist(bits.loc[te].to_numpy(np.uint8), ref)))

    return pd.Series(out, name='dist')


def morgan_bits(smiles, n_bits=2048, radius=2):
    """Morgan bits that reproduce the H237 `F*` columns: radius 2, 2048 bits, chirality included.

    The deployed confidence needs the reference fingerprints at predict time, where only SMILES exist.
    An unparseable SMILES gives an all-zero row, which is at distance 1.0 from everything.

    :param iterable smiles: SMILES strings
    :param int n_bits: fingerprint length, matching the F column count
    :param int radius: Morgan radius
    :return array: (n, n_bits) uint8 fingerprint matrix
    """
    smiles = list(smiles)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits, includeChirality=True)
    bits = np.zeros((len(smiles), n_bits), np.uint8)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
        if mol is not None:
            DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), bits[i])

    return bits


def fit_conf_terms(cal, terms):
    """Least-squares fit of |residual| ~ a + b*uq_std + one coefficient per distance term.

    The fit is unconstrained, unlike ML_Reg.calibrate_confidence_params, because `d_train` carries a
    negative coefficient and a non-negative fit would drop it. conf_from_terms clips the result at 0.

    :param df cal: calibration rows with residuals, uq_std and every column in `terms`
    :param iterable terms: distance column names added to uq_std
    :return dict: conf_terms, conf_coefs and rmse_cv — the calibration a bundle carries
    """
    cols = ['uq_std', *terms]
    coefs = np.linalg.lstsq(np.c_[np.ones(len(cal)), cal[cols]], cal['residuals'], rcond=None)[0]

    return {'conf_terms': list(terms), 'conf_coefs': [float(c) for c in coefs],
            'rmse_cv': float(np.sqrt((cal['residuals'] ** 2).mean()))}


def conf_from_terms(frame, calib):
    """Confidence in (0, 1] from a fit_conf_terms calibration: exp(-clip(sigma, 0) / rmse_cv).

    The deploy, the webapp and the notebook all call this, so the served formula cannot drift.

    :param df frame: rows with uq_std and every column in calib['conf_terms']
    :param dict calib: a calibration holding conf_terms, conf_coefs and rmse_cv
    :return array: confidence per row
    """
    x = np.c_[np.ones(len(frame)), np.asarray(frame[['uq_std', *calib['conf_terms']]], float)]

    return np.exp(-np.clip(x @ np.asarray(calib['conf_coefs'], float), 0, None) / calib['rmse_cv'])


def _dist_conf(target, cal, cols):
    """exp(-sigma/rmse) where sigma is the least-squares |residual| fit of `cols`, learned on `cal`."""
    return conf_from_terms(target, fit_conf_terms(cal, cols[1:]))


def collection_folds(ids, collections, groups, pub_ids=None):
    """Leave-one-collection-group-out splits: one fold per group, that group held out.

    The augmented arm keeps every public row in TRAIN, exactly like DATA.fold_ids_aug, so the only thing
    that moves between folds is which internal collections are held out. The match is on the EXACT
    `Collections` value, not on a split of it, because a compound in two collections carries one joined
    string: hold out 'AP' and 'AP;AA' together to take the whole AP block. A compound whose value is in
    no group never leaves TRAIN, and the printed line says how many those are.

    :param ids: internal compound ids to split (e.g. data.int_ids)
    :param series collections: compound -> Collections string, the ';'-joined CDD names
    :param list groups: one list of Collections VALUES per fold, e.g. [['AJ'], ['AP', 'AP;AA']]
    :param list pub_ids: public ids appended to every TRAIN block; None = internal only
    :return list: [[train_ids, test_ids], ...], one entry per group, in the order given
    """
    ids = pd.Index(ids)
    col = pd.Series(collections).reindex(ids)
    folds = []
    for g in groups:
        held = col.isin(list(g))
        assert held.any(), f'no compound carries a Collections value of {list(g)} — check the exact string'
        folds.append([ids[~held].tolist() + list(pub_ids or []), ids[held].tolist()])

    never = int((~col.isin([v for g in groups for v in g])).sum())
    print(f'> collection folds: {[len(te) for _, te in folds]} held out, {never} always in train, '
          f'{len(pub_ids or [])} public in every train block')
    return folds


def fold_metrics_table(preddf, labels, folds=None):
    """One metrics row per fold of a CV arm, labelled by what that fold held out.

    `test_std` sits beside the metrics on purpose: R2det is the ratio of the error to the label spread,
    so a fold whose held-out compounds are all alike reports a poor R2det even from a good model.

    :param df preddf: predictions with a 1-indexed `fold` column (ML_Reg.K_fold_by_defined_IDs)
    :param list labels: one label per fold, in fold order
    :param list folds: the [[train_ids, test_ids], ...] that produced preddf, for the per-fold n_train
    :return df: one row per fold
    """
    import ML_Reg
    rows = [{'held out': lab, 'test_std': round(float(preddf.loc[preddf['fold'] == i, 'real_y'].std()), 3),
             **ML_Reg.get_reg_metrics_from_preddf(preddf[preddf['fold'] == i], v=False,
                                                  ntrain=len(folds[i - 1][0]) if folds else None)}
            for i, lab in enumerate(labels, 1)]
    return pd.DataFrame(rows)[['held out', 'n_train', 'n_test', 'test_std', 'rmse', 'r2', 'r2det', 'spearman_rho']]


def conf_with_distance(pred_df, bits, pub_ids, fold_ids=None, train_ids=None, cal_df=None,
                       terms=('d_pub', 'd_train'), col='conf_dist'):
    """Confidence that adds chemical distance to the RF tree spread.

    Fits |residual| ~ a + b*uq_std + one coefficient per distance term, then squashes the fitted error
    with exp(-clip(sigma, 0) / rmse) — the same form as ML_Reg.apply_confidences, so the result is
    directly comparable to conf_recal. `d_pub` is the nearest-neighbour Tanimoto distance to the public
    block; `d_train` is the distance to the rows that trained the arm.

    A CV arm (fold_ids given) calibrates leave-one-fold-out, mirroring ML_Reg.apply_confidences_lofo, so
    no row helps calibrate itself. A single-block arm (train_ids given) calibrates on cal_df with its own
    test compounds removed, mirroring the single-block branch of OUTPUT.assess_predictions.

    :param df pred_df: predictions with compound, uq_std, residuals (+ a fold column for a CV arm)
    :param df bits: binary fingerprint columns, indexed by compound
    :param list pub_ids: the public compounds, the reference for d_pub
    :param list fold_ids: [[train_ids, test_ids], ...] of a CV arm
    :param list train_ids: the rows that trained a single-block arm
    :param df cal_df: the CV arm that calibrates a single-block arm (same distance columns added)
    :param tuple terms: which distance columns to add to uq_std; only these are computed, so an endpoint
        with no public rows passes ('d_train',) and never touches pub_ids
    :param str col: name of the confidence column to write
    :return df: a copy of pred_df with the requested distance columns and `col` added
    """
    d = pred_df.copy()
    refs = {'d_pub': pub_ids, 'd_train': train_ids}
    for t in terms:
        if fold_ids is not None:
            d[t] = fold_nn_dist(bits, fold_ids, pub_ids if t == 'd_pub' else None).reindex(d['compound']).values
        else:
            d[t] = nn_tanimoto_dist(bits.loc[d['compound']].to_numpy(np.uint8),
                                    bits.loc[refs[t]].to_numpy(np.uint8))

    # a CV arm scores each fold from the others; a single-block arm scores from cal_df
    cols = ['uq_std', *terms]
    if 'fold' in d.columns and d['fold'].nunique() > 1:
        parts = [d[d['fold'] == f].assign(**{col: _dist_conf(d[d['fold'] == f], d[d['fold'] != f], cols)})
                 for f in pd.unique(d['fold'].dropna())]
        return pd.concat(parts).loc[d.index]

    return d.assign(**{col: _dist_conf(d, cal_df[~cal_df['compound'].isin(set(d['compound']))], cols)})


def parity_group_label(pred_df, tag):
    """Legend label for one parity group: n, RMSE, R2, R2det and the label spread.

    sd(y) belongs next to R2det, not as decoration: R2det = 1 - MSE/var(y), so a group with a narrow
    label range scores a low R2det at the same RMSE. Without sd(y) the two groups cannot be compared.

    :param df pred_df: rows of one group, with real_y and pred_y
    :param str tag: group name shown first
    :return str: a two-line legend label
    """
    y, p = pred_df['real_y'].to_numpy(float), pred_df['pred_y'].to_numpy(float)
    r2 = np.corrcoef(y, p)[0, 1] ** 2 if len(y) > 2 and y.std() > 0 and p.std() > 0 else np.nan
    r2det = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum() if len(y) > 1 and y.std() > 0 else np.nan

    return (f'{tag}  n={len(y)}   RMSE {np.sqrt(((y - p) ** 2).mean()):.3f}\n'
            f'R² {r2:.2f}   R²det {r2det:.2f}   sd(y) {y.std(ddof=1):.2f}')


def plot_confidence_panel(ax, conf, resid, split, colors, title='', xlabel='RF confidence',
                          ylabel='|residual|', point_colors=None):
    """
    -One confidence panel: |residual| against the confidence, the binned mean |residual| (5 bins over
     0-1), a dashed line at `split`, and the RMSE + n of each half in the two top corners. A working
     confidence puts the larger RMSE on the left (least confident) half. The title carries the
     Spearman rho of confidence vs |residual| (NaN with 2 points or fewer). Moved on 2026-10-19 from
     3 notebook cells (Multitask_adme_preds 560d161e / eb77e860, FP_preds 36f4fb87).
    param Axes ax: the panel to draw on
    param series conf: confidence per row, 0-1
    param series resid: residual per row (signed or absolute; the panel uses |resid|)
    param float split: the confidence cut (config webapp.confidence_split)
    param dict colors: params.SERAC_C (azure points, ember trend line)
    param str title: text before the rho in the title
    param tuple point_colors: (below split, at or above split) point colour, each a SERAC_C key or a
        hex. None draws every point azure. Given, the binned trend line turns neutral dark, so it
        still reads over both halves
    return tuple: (rho, pval)
    """
    from scipy import stats

    # rank association of confidence and |residual|
    absr = resid.abs()
    rho, pval = stats.spearmanr(conf, absr) if len(conf) > 2 else (np.nan, np.nan)

    # points in one colour, or one colour per side of the split
    halves = ([(slice(None), colors['azure'])] if point_colors is None
              else [(conf < split, point_colors[0]), (conf >= split, point_colors[1])])
    for half, c in halves:
        ax.scatter(conf[half], absr[half], s=16, alpha=.55, lw=.4, color=colors.get(c, c), edgecolor='white')

    # the binned mean |residual|, neutral when the points already carry two colours
    g = absr.groupby(pd.cut(conf, np.linspace(0, 1, 6)), observed=True).mean()
    ax.plot([iv.mid for iv in g.index], g.values, '-o', ms=4, lw=1.6,
            color='#333' if point_colors else colors['ember'])

    # split line, RMSE and n of each half
    ax.axvline(split, color='#6f675c', ls='--', lw=1.1, zorder=1)
    for half, x, ha in ((conf < split, .03, 'left'), (conf >= split, .97, 'right')):
        r = absr[half]
        txt = f'RMSE {np.sqrt(np.mean(r ** 2)):.3f}\nn={len(r)}' if len(r) else 'no points'
        ax.text(x, .97, txt, transform=ax.transAxes, ha=ha, va='top', fontsize=9,
                bbox=dict(fc='white', ec='#e3ddd0', boxstyle='round,pad=0.3', alpha=.9))

    # title and axes
    ax.set_title(f'{title} — rho={rho:.2f} (p={pval:.2g}), n={len(conf)}', fontsize=10)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_xlim(0, 1); ax.grid(alpha=.25)
    return rho, pval


# metrics-table columns: label -> key in <arm>_metrics, then the triage columns; the better direction
_REG_COLS = {'R2_det': 'r2det', 'R2_pears': 'r2', 'RMSE': 'rmse', 'N': 'n_test', 'n_train': 'n_train'}
_TABLE_COLS = list(_REG_COLS) + ['Accuracy', 'PPV', 'NPV', 'F1(+)', 'F1(-)', 'MCC']
_HIGHER = {'R2_det', 'R2_pears', 'Accuracy', 'PPV', 'NPV', 'F1(+)', 'F1(-)', 'MCC'}
_LOWER = {'RMSE'}


def _classif_metrics(pdf, ctf, favorable):
    """
    -Binary triage metrics of a regression pred_df at one cutoff (modelling space).
    param dataframe pdf: pred_df with real_y / pred_y
    param float ctf: cutoff in modelling space
    param str favorable: '<' (below the cutoff is the positive class) | '>=' (at or above it is)
    return dict: {Accuracy, PPV, NPV, F1(+), F1(-), MCC}; MCC is NaN when a side holds one class only
    """
    from sklearn import metrics as m

    # positive class on both sides
    d = pdf.dropna(subset=['real_y', 'pred_y'])
    yo, yp = d['real_y'].to_numpy(float), d['pred_y'].to_numpy(float)
    rc, pc = (yo < ctf, yp < ctf) if favorable == '<' else (yo >= ctf, yp >= ctf)

    return {'Accuracy': m.accuracy_score(rc, pc), 'PPV': m.precision_score(rc, pc, zero_division=0),
            'NPV': m.precision_score(~rc, ~pc, zero_division=0), 'F1(+)': m.f1_score(rc, pc, zero_division=0),
            'F1(-)': m.f1_score(rc, pc, pos_label=False, zero_division=0),
            'MCC': m.matthews_corrcoef(rc, pc) if (rc.min() != rc.max() and pc.min() != pc.max()) else np.nan}


def _td(col, v, best, worst, sep=''):
    """One right-aligned HTML table cell: the best value bold cyan, the worst orange."""
    s = 'nan' if pd.isna(v) else (f'{int(v)}' if col in ('N', 'n_train') else f'{v:.3g}')
    base = f'text-align:right;padding:2px 8px{sep}'
    if col in best and not pd.isna(v):
        if v == best[col]:
            return f'<td style="color:#0097A7;font-weight:700;{base}">{s}</td>'
        if v == worst[col] and worst[col] != best[col]:
            return f'<td style="color:#F57C00;{base}">{s}</td>'
    return f'<td style="{base}">{s}</td>'


def endpoint_metrics_table(metrics_dict, endpoint, params):
    """
    -Display one endpoint's arms as an HTML table and return the numbers. One row per arm: the
     regression metrics of <arm>_metrics, plus the triage metrics of <arm>_preddf at the config cutoff
     webapp.cutoffs[endpoint] (moved to modelling space with the endpoint's transform; `favorable`
     names the positive side). CV rows come first, temporal rows (name holds 'temp') after a double
     rule, R2det descending in each block. Inside a block the best value per column is bold cyan and
     the worst orange. Moved on 2026-10-19 from the FUNCTIONS cell of vignettes/Multitask_adme_preds.
    param dict metrics_dict: one endpoint's arm store (output.metrics_results[k] or metrics_results_cp[k])
    param str endpoint: endpoint key
    param class params: PARAMS instance (ADME_ENDPOINTS, webapp.cutoffs)
    return DataFrame: one row per arm, the columns of _TABLE_COLS
    """
    from IPython.display import HTML, display

    # triage cutoff in modelling space
    cut = params.webapp['cutoffs'][endpoint]   #_> dict={value:10,favorable:>=}
    ctf = _ROUND_TRIP_TF[params.ADME_ENDPOINTS[endpoint]['transform']](cut['value'])

    # one row per arm: regression from <arm>_metrics, triage from <arm>_preddf
    arms = [a[:-len('_metrics')] for a in metrics_dict if a.endswith('_metrics')]   #_> list[str]=[ext_->_internal,internal_cv,...]
    rows = {a: {**{c: metrics_dict[a + '_metrics'].get(src) for c, src in _REG_COLS.items()},
                **(_classif_metrics(metrics_dict[a + '_preddf'], ctf, cut['favorable']) if a + '_preddf' in metrics_dict else {})}
            for a in arms}
    df = pd.DataFrame(rows).T.reindex(columns=_TABLE_COLS).apply(pd.to_numeric, errors='coerce')

    # CV block, then the temporal block
    temp = df.index.str.contains('temp', case=False)
    blocks = [b.sort_values('R2_det', ascending=False) for b in (df[~temp], df[temp]) if len(b)]

    # body: best / worst per column inside each block, a double rule between blocks
    body = ''
    for i, b in enumerate(blocks):
        best = {c: b[c].max() if c in _HIGHER else b[c].min() for c in _HIGHER | _LOWER}
        worst = {c: b[c].min() if c in _HIGHER else b[c].max() for c in _HIGHER | _LOWER}
        for j, (arm, r) in enumerate(b.iterrows()):
            sep = ';border-top:3px double #666' if (i > 0 and j == 0) else ''
            body += (f'<tr><td style="text-align:left;font-weight:600;padding:2px 8px{sep}">{arm}</td>'
                     + ''.join(_td(c, r[c], best, worst, sep) for c in _TABLE_COLS) + '</tr>')

    # caption, header, display
    th = ''.join(f'<th style="text-align:right;padding:2px 8px;border-bottom:1px solid #999">{c}</th>' for c in _TABLE_COLS)
    cap = (f'<b>{endpoint}</b> — regression + classification @ cutoff {cut["value"]:g} (sign {cut["favorable"]}) · '
           f'<span style="color:#0097A7;font-weight:700">best</span>/<span style="color:#F57C00">worst</span> per column, '
           f'within each category (double rule = CV / temporal boundary)')
    display(HTML(f'<div style="font:13px sans-serif"><p>{cap}</p><table style="border-collapse:collapse">'
                 f'<thead><tr><th style="text-align:left;padding:2px 8px;border-bottom:1px solid #999">pred_df</th>{th}</tr></thead>'
                 f'<tbody>{body}</tbody></table></div>'))

    return pd.concat(blocks)[_TABLE_COLS]


# -------------------------------
# UNHASHED Morgan fingerprints — MOVED to Scripts/Rdkit_tools.py on 2026-09-15
# -------------------------------
# unhashed_morgan / morgan_bit_info / draw_bit_on_molecule / plot_decision_tree_MF_bits and the
# BIT_COLORS palette now live next to their hashed siblings (get_MF_bits_from_df,
# compute_H236_features, compute_H237_features) in Scripts/Rdkit_tools.py, so all the chemistry
# and depiction code sits in one module. Call them as rdkit_tools.<name>.
