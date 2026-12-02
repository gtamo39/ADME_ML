"""Unit tests for OUTPUT.deploy_endpoint (fit internal+public RF, calibrate conf_recal, register to MLTrail).

Synthetic data only (fake feature columns + a fake registry) — no vault write, no real MLTrail, no chemistry.
Checks: the augmented-CV calibration produces the conf_recal params, the model is fit on internal+public,
the bundle carries {model, feature_cols, calibration}, and a NEW H237 model is registered with the recal
scalars mirrored into metrics.
"""
import types
import numpy as np
import pandas as pd
import unittest
from sklearn.ensemble import RandomForestRegressor

import python.ADME_build_ML as m   # sets sys.path so `import ML_Reg` resolves; chdir to repo root
from python.ADME_build_ML import OUTPUT


def _fake_params():
    """A PARAMS-like namespace with a small, fast champion RF + one endpoint + a DEPLOY block."""
    return types.SimpleNamespace(
        RF_SINGLETASK={'seed': 42, 'n_jobs': 2,
                       'champion': {'n_estimators': 12, 'max_depth': 6, 'max_features': 0.5, 'min_samples_leaf': 2}},
        ADME_ENDPOINTS={'sol': {'col': 'sol_Thermodynamic Solubility', 'transform': 'log10', 'unit': 'uM'}},
        DEPLOY={'features_type': 'H237', 'experiment_suffix': '_h237'})


def _fake_data(n_int=60, n_pub=200, n_feat=8, seed=0):
    """A DATA-like namespace: a modelling frame d + int_ids/pub_ids/combo/fold_ids_aug (public in TRAIN only)."""
    rng = np.random.default_rng(seed)
    n = n_int + n_pub
    X = rng.normal(size=(n, n_feat))
    # label correlated with the features (so the RF learns signal and residuals have spread -> learnable calib)
    label = X @ rng.normal(size=n_feat) + rng.normal(scale=0.5, size=n)
    comp = [f'SRB-{i:06d}-001' for i in range(n_int)] + [f'PUB_{i}' for i in range(n_pub)]
    d = pd.DataFrame(X, columns=[f'F{j}' for j in range(n_feat)])
    d.insert(0, 'compound', comp)
    d['smiles'] = 'CCO'
    d['label'] = label
    d['source'] = ['internal'] * n_int + ['EXP'] * n_pub
    d['origin'] = ['internal'] * n_int + ['ChEMBL'] * n_pub
    d['_ik'] = 'IK'
    int_ids = np.array(comp[:n_int])
    pub_ids = comp[n_int:]
    # 5-fold CV over internal; public added to TRAIN only (never a test fold) — mirrors select_best_combo_and_update
    from sklearn.model_selection import KFold
    folds = [[list(int_ids[tr]), list(int_ids[te])] for tr, te in KFold(5, shuffle=True, random_state=42).split(int_ids)]
    fold_ids_aug = [[tr + pub_ids, te] for tr, te in folds]
    return types.SimpleNamespace(d=d, int_ids=int_ids, pub_ids=pub_ids, combo=['ChEMBL'], fold_ids_aug=fold_ids_aug)


class _FakeRegistry:
    """Captures the registry.add(...) call instead of writing a vault; returns a fixed model id.
    `entries` seeds the vault listing so OUTPUT.vault_id can resolve a name to an existing id."""
    def __init__(self, entries=()):
        self.calls = []
        self.entries = pd.DataFrame(list(entries), columns=['id', 'experiment_name'])
    def list(self):
        return self.entries
    def details(self, model_id):
        row = self.entries.loc[self.entries['id'] == int(model_id), 'experiment_name']
        if not len(row):
            raise KeyError(model_id)
        return {'id': int(model_id), 'experiment_name': row.iloc[0]}
    def add(self, **kw):
        self.calls.append(kw)
        return 99


# ---- the deployment recipe: 5 CV fits for the calibration + 1 shipped fit ----

class _CountingRF(RandomForestRegressor):
    """A champion RF that records every fit, so a test can count them and see each train size.

    K_fold_by_defined_IDs deepcopies the model per fold, so the counters live on the CLASS.
    """
    n_fits = 0
    train_sizes = []

    def fit(self, X, y, **kw):
        _CountingRF.n_fits += 1
        _CountingRF.train_sizes.append(len(y))
        return super().fit(X, y, **kw)


def _deploy_with_capture(n_int=60, n_pub=200):
    """Run deploy_endpoint with a counting model, capturing the CV frame ML_Reg was handed and returned."""
    params, data = _fake_params(), _fake_data(n_int=n_int, n_pub=n_pub)
    _CountingRF.n_fits, _CountingRF.train_sizes = 0, []
    out = OUTPUT(params)
    out.make_model = lambda *a, **kw: _CountingRF(**params.RF_SINGLETASK['champion'],
                                                  n_jobs=1, random_state=params.RF_SINGLETASK['seed'])
    cap = {}
    real = m.ML_Reg.K_fold_by_defined_IDs

    def _spy(df, ID, ID_sets, **kw):
        cap['id_sets'] = ID_sets
        res = real(df, ID, ID_sets, **kw)
        cap['cv'] = res[1]
        return res

    m.ML_Reg.K_fold_by_defined_IDs = _spy
    try:
        s = out.deploy_endpoint(data, params, registry=None, k='sol', dry_run=True)
    finally:
        m.ML_Reg.K_fold_by_defined_IDs = real
    return s, data, cap


class TestDeploy(unittest.TestCase):
    """OUTPUT.deploy_endpoint and the MLTrail id pins, with a fake registry."""

    def test_deploy_dry_run_calibration_and_fit(self):
        """dry_run: fits internal+public, calibrates conf_recal, returns the params; no registration."""
        params, data = _fake_params(), _fake_data()
        out = OUTPUT(params)
        s = out.deploy_endpoint(data, params, registry=None, k='sol', dry_run=True)
        # the 4 conf_recal calibration scalars are present and finite
        for kk in ('rmse_cv', 'recal_a', 'recal_b', 'label_std'):
            assert np.isfinite(s['calibration'][kk])
        # trained on internal + selected public, and nothing was registered
        assert s['n_train'] == len(data.int_ids) + len(data.pub_ids)
        assert s['model_id'] is None
        # a positive CV rmse was measured on the augmented folds
        assert np.isfinite(s['cv_rmse']) and s['cv_rmse'] > 0

    def test_deploy_registers_new_h237_model_with_calibration(self):
        """With a registry: registers adme_sol_h237 (features_type H237), bundling model+feature_cols+calibration."""
        params, data = _fake_params(), _fake_data()
        reg = _FakeRegistry()
        s = OUTPUT(params).deploy_endpoint(data, params, registry=reg, k='sol', dry_run=False)
        # one registration happened and the returned id matches
        assert s['model_id'] == 99 and len(reg.calls) == 1
        kw = reg.calls[0]
        # a NEW model: adme_<k><suffix>, H237, single-task sklearn regression
        assert kw['experiment_name'] == 'adme_sol_h237'
        assert kw['features_type'] == 'H237' and kw['framework'] == 'sklearn'
        assert kw['model_type'] == 'single_task_regression'
        # the artifact bundle is self-contained: fitted model + trained columns + conf_recal calibration
        bundle = kw['model']
        assert set(bundle['feature_cols']) == {f'F{j}' for j in range(8)}
        assert bundle['features'] == 'H237' and bundle['sources'] == ['internal', 'ChEMBL']
        for kk in ('rmse_cv', 'recal_a', 'recal_b', 'label_std'):
            assert kk in bundle['calibration']
        assert hasattr(bundle['model'], 'predict')            # a fitted estimator
        # recal scalars mirrored into metrics for details()/trail without loading the artifact
        for kk in ('rmse_cv', 'recal_a', 'recal_b'):
            assert kk in kw['metrics']
        # the archived training set carries source too, so the vault copy names its own public block
        assert list(kw['training_set'].columns) == ['compound', 'smiles', 'label', 'source']
        assert len(kw['training_set']) == len(data.int_ids) + len(data.pub_ids)
        # an empty vault has no id to append to, so this first deploy creates the entry
        assert kw['model_id'] is None

    def test_deploy_appends_a_version_to_the_existing_entry(self):
        """A vault that already holds adme_sol_h237 gets a new VERSION on that id, never a duplicate entry."""
        params, data = _fake_params(), _fake_data()
        reg = _FakeRegistry(entries=[(7, 'adme_other_h237'), (12, 'adme_sol_h237')])
        OUTPUT(params).deploy_endpoint(data, params, registry=reg, k='sol', dry_run=False)
        # the existing id is passed back, which MLTrail reads as "append a version"
        assert reg.calls[0]['model_id'] == 12
        # overwrite is never sent: it would reset the latest version instead of adding one
        assert 'overwrite' not in reg.calls[0]

    def test_vault_id_falls_back_to_the_name_when_unpinned(self):
        """With no MLTRAIL_IDS pin, vault_id matches experiment_name so an existing entry still gets a version."""
        params = _fake_params()
        reg = _FakeRegistry(entries=[(3, 'adme_sol_h237'), (9, 'adme_sol_h237'), (4, 'adme_ppb_h237')])
        # duplicates can exist from older deploys; the newest must win
        assert OUTPUT.vault_id(params, reg, 'sol', 'rf', 'adme_sol_h237') == 9
        # an unknown name gives None, so registry.add mints a new entry
        assert OUTPUT.vault_id(params, reg, 'mdck', 'chemprop', 'adme_mdck_cp') is None
        # an empty vault must not raise
        assert OUTPUT.vault_id(params, _FakeRegistry(), 'sol', 'rf', 'adme_sol_h237') is None

    def test_vault_id_prefers_the_config_pin(self):
        """A pinned MLTRAIL_IDS id wins over any name match, so the vault listing order cannot matter."""
        params = _fake_params()
        params.MLTRAIL_IDS = {'rf': {'sol': 3}, 'chemprop': {}}
        reg = _FakeRegistry(entries=[(3, 'adme_sol_h237'), (9, 'adme_sol_h237')])
        # the name also matches id 9, but the pin is authoritative
        assert OUTPUT.vault_id(params, reg, 'sol', 'rf', 'adme_sol_h237') == 3

    def test_vault_id_rejects_a_pin_aimed_at_another_model(self):
        """A pin pointing at a different experiment_name must raise, not silently serve the wrong property."""
        params = _fake_params()
        params.MLTRAIL_IDS = {'rf': {'sol': 4}}
        reg = _FakeRegistry(entries=[(3, 'adme_sol_h237'), (4, 'adme_ppb_h237')])
        try:
            OUTPUT.vault_id(params, reg, 'sol', 'rf', 'adme_sol_h237')
        except AssertionError as ex:
            # the message must name the config key, the wrong name and the expected one
            assert 'MLTRAIL_IDS.rf.sol' in str(ex) and 'adme_ppb_h237' in str(ex)
        else:
            raise AssertionError('a mispointed pin was accepted')

    def test_deployment_does_five_cv_fits_then_one_shipped_fit(self):
        """Expect: exactly 6 fits — 5 calibration folds (80% internal + ALL public) then 1 shipped fit
        (100% internal + ALL public). This is the recipe documented in deploy_endpoint."""
        s, data, cap = _deploy_with_capture()
        n_int, n_pub = len(data.int_ids), len(data.pub_ids)
        # 5 folds for the calibration plus the single deployable model
        assert _CountingRF.n_fits == 6, _CountingRF.n_fits
        # each of the 5 fold fits sees ~4/5 of the internal rows PLUS every public row
        for sz in _CountingRF.train_sizes[:5]:
            assert n_pub + 0.75 * n_int <= sz <= n_pub + 0.85 * n_int, sz
        # the shipped fit is the only one that sees every internal row
        assert _CountingRF.train_sizes[5] == n_int + n_pub, _CountingRF.train_sizes[5]
        assert s['n_train'] == n_int + n_pub

    def test_calibration_uses_every_internal_compound_exactly_once_and_no_public(self):
        """Expect: the calibration frame is the union of the 5 validation arms — one row per internal
        compound, none left out, and NOT a single public compound (public sits in every train block)."""
        s, data, cap = _deploy_with_capture()
        cv = cap['cv']
        # every internal compound contributes exactly one held-out row: nothing is set aside, nothing repeats
        assert len(cv) == len(data.int_ids), (len(cv), len(data.int_ids))
        assert cv['compound'].nunique() == len(data.int_ids)
        assert set(cv['compound']) == set(data.int_ids)
        # public compounds never enter a test fold, so they contribute no calibration row
        assert not set(cv['compound']) & set(data.pub_ids)
        # and the fold ids the CV was handed put the public rows in TRAIN only
        for tr, te in cap['id_sets']:
            assert set(data.pub_ids) <= set(tr) and not (set(te) & set(data.pub_ids))
        # the 5 test blocks partition the internal set
        assert sorted(cv['fold'].unique()) == [1, 2, 3, 4, 5]

    def test_bundled_calibration_is_recomputable_from_the_validation_arms(self):
        """Expect: the 3 numbers shipped in the bundle are exactly what calibrate_confidence_params gives
        when re-run on the captured CV frame — proving the calibration comes from the held-out folds."""
        s, data, cap = _deploy_with_capture()
        again = m.ML_Reg.calibrate_confidence_params(cap['cv'])
        for kk in ('rmse_cv', 'recal_a', 'recal_b', 'label_std'):
            # bit-for-bit: the deployed calibration IS the fit on the validation arms
            assert abs(s['calibration'][kk] - float(again[kk])) < 1e-12, (kk, s['calibration'][kk], again[kk])

    def test_webapp_applies_the_same_confidence_formula_as_the_deployed_calibration(self):
        """Expect: webapp._confidence(std, bundle) == exp(-clip(recal_a + recal_b*std, 0) / rmse_cv),
        so the number a user sees is the deployed calibration applied to the live tree spread."""
        from webapp.app import _confidence
        s, data, cap = _deploy_with_capture()
        c = s['calibration']
        std = np.linspace(0.0, 1.5, 25)
        want = np.exp(-np.clip(c['recal_a'] + c['recal_b'] * std, 0.0, None) / c['rmse_cv'])
        got = _confidence(std, {'calibration': c, 'sigma': None})
        # the webapp must not re-derive or rescale anything
        assert np.allclose(got, want), np.abs(got - want).max()
        # a confidence is a probability-like score in (0, 1]
        assert (got > 0).all() and (got <= 1.0 + 1e-12).all()

    def test_open_vault_refuses_a_missing_folder(self):
        """Input: MLTRAIL_VAULT naming a folder that does not exist. Expect: FileNotFoundError before any
        deploy writes, never MLTrail's fallback to a relative data/registry.json."""
        params = types.SimpleNamespace(MLTRAIL_VAULT='/nonexistent/MLTrail_vault')
        try:
            OUTPUT.open_vault(params)
        except FileNotFoundError as ex:
            # the message names the configured path
            assert '/nonexistent/MLTrail_vault' in str(ex)
        else:
            raise AssertionError('open_vault accepted a missing vault folder')


if __name__ == '__main__':
    unittest.main()


class TestDistanceConfidence(unittest.TestCase):
    """The deployed confidence adds nearest-neighbour Tanimoto distance terms to the tree spread.

    Synthetic binary fingerprints only — no chemistry file is read. Covers the deploy side (which terms
    get fitted, what the bundle pins), the webapp side (which formula serves), and the fallback that
    keeps every model deployed before 2026-12-02 working.
    """

    @staticmethod
    def _params(terms=('d_pub', 'd_train')):
        """_fake_params plus a DEPLOY.confidence_terms list."""
        p = _fake_params()
        p.DEPLOY = {**p.DEPLOY, 'confidence_terms': list(terms)}
        return p

    @staticmethod
    def _data(n_int=60, n_pub=120, n_bits=48, seed=0):
        """A DATA-like namespace whose F columns are real BITS, so a Tanimoto distance means something."""
        rng = np.random.default_rng(seed)
        n = n_int + n_pub
        # public rows drawn from a different bit distribution, so d_pub actually separates the two blocks
        bits = np.vstack([rng.random((n_int, n_bits)) < 0.30, rng.random((n_pub, n_bits)) < 0.55]).astype(np.uint8)
        label = bits @ rng.normal(size=n_bits) + rng.normal(scale=0.4, size=n)
        comp = [f'SRB-{i:06d}-001' for i in range(n_int)] + [f'PUB_{i}' for i in range(n_pub)]
        d = pd.DataFrame(bits, columns=[f'F{j}' for j in range(n_bits)])
        d.insert(0, 'compound', comp)
        d['smiles'], d['label'] = 'CCO', label
        d['source'] = ['internal'] * n_int + ['EXP'] * n_pub
        d['origin'] = ['internal'] * n_int + ['ChEMBL'] * n_pub
        d['_ik'] = 'IK'
        int_ids, pub_ids = np.array(comp[:n_int]), comp[n_int:]
        from sklearn.model_selection import KFold
        folds = [[list(int_ids[tr]), list(int_ids[te])]
                 for tr, te in KFold(5, shuffle=True, random_state=42).split(int_ids)]
        return types.SimpleNamespace(d=d, int_ids=int_ids, pub_ids=pub_ids, combo=['ChEMBL'],
                                     fold_ids_aug=[[tr + pub_ids, te] for tr, te in folds])

    def test_deploy_fits_one_coefficient_per_requested_distance_term(self):
        """Input: DEPLOY.confidence_terms [d_pub, d_train]. Expect: the bundle calibration names both
        terms and carries 4 coefficients (intercept + uq_std + the two distances), so the served sigma
        is a plane through the tree spread and the two distances, not a line through uq_std alone."""
        params, data = self._params(), self._data()
        reg = _FakeRegistry()
        OUTPUT(params).deploy_endpoint(data, params, registry=reg, k='sol', dry_run=False)
        calib = reg.calls[0]['model']['calibration']
        # the terms the config asked for, in order
        assert calib['conf_terms'] == ['d_pub', 'd_train'], calib['conf_terms']
        # intercept + uq_std + one per term
        assert len(calib['conf_coefs']) == 4, calib['conf_coefs']
        # the conf_recal scalars stay, so an old reader still works
        for kk in ('rmse_cv', 'recal_a', 'recal_b', 'label_std'):
            assert kk in calib

    def test_bundle_pins_the_compounds_each_distance_measures_against(self):
        """Expect: ref_ids['d_pub'] is the public block and ref_ids['d_train'] is every trained row, so
        the webapp rebuilds the SAME reference set the calibration used instead of guessing it."""
        params, data = self._params(), self._data()
        reg = _FakeRegistry()
        OUTPUT(params).deploy_endpoint(data, params, registry=reg, k='sol', dry_run=False)
        ref = reg.calls[0]['model']['ref_ids']
        # d_pub measures against the public rows only
        assert sorted(ref['d_pub']) == sorted(data.pub_ids)
        # d_train measures against every row the shipped model saw
        assert sorted(ref['d_train']) == sorted(list(data.int_ids) + data.pub_ids)

    def test_an_endpoint_with_no_public_rows_drops_d_pub(self):
        """Input: pub_ids empty (the ePSA case). Expect: conf_terms is ['d_train'] alone and no ref_ids
        entry for d_pub, because a distance to an empty block is undefined, not zero."""
        params, data = self._params(), self._data()
        internal = set(data.int_ids)
        data.pub_ids, data.combo = [], []
        data.d = data.d[data.d['compound'].isin(internal)]
        data.fold_ids_aug = [[[i for i in tr if i in internal], te] for tr, te in data.fold_ids_aug]
        reg = _FakeRegistry()
        OUTPUT(params).deploy_endpoint(data, params, registry=reg, k='sol', dry_run=False)
        bundle = reg.calls[0]['model']
        # d_pub is gone, d_train survives
        assert bundle['calibration']['conf_terms'] == ['d_train']
        assert set(bundle['ref_ids']) == {'d_train'}

    def test_no_confidence_terms_leaves_the_conf_recal_bundle_untouched(self):
        """Input: DEPLOY without confidence_terms (every config before 2026-12-02). Expect: no conf_terms
        key at all, so the webapp keeps serving exp(-clip(recal_a + recal_b*uq_std, 0)/rmse_cv)."""
        params, data = _fake_params(), self._data()
        reg = _FakeRegistry()
        OUTPUT(params).deploy_endpoint(data, params, registry=reg, k='sol', dry_run=False)
        bundle = reg.calls[0]['model']
        # nothing distance-shaped reaches the vault
        assert 'conf_terms' not in bundle['calibration']
        assert bundle['ref_ids'] == {}

    def test_webapp_serves_exactly_the_distance_formula_it_was_calibrated_with(self):
        """Expect: webapp._confidence(std, champion, dists) == exp(-clip(a + b*std + c*d_pub + d*d_train,
        0)/rmse_cv) with the bundled coefficients, so the number on screen is the deployed plane."""
        from webapp.app import _confidence
        params, data = self._params(), self._data()
        reg = _FakeRegistry()
        OUTPUT(params).deploy_endpoint(data, params, registry=reg, k='sol', dry_run=False)
        calib = reg.calls[0]['model']['calibration']
        rng = np.random.default_rng(1)
        std, dists = rng.random(30), {'d_pub': rng.random(30), 'd_train': rng.random(30)}
        x = np.c_[np.ones(30), std, dists['d_pub'], dists['d_train']]
        want = np.exp(-np.clip(x @ np.asarray(calib['conf_coefs']), 0, None) / calib['rmse_cv'])
        got = _confidence(std, {'calibration': calib, 'sigma': None}, dists)
        # the webapp must not re-derive or rescale anything
        assert np.allclose(got, want), np.abs(got - want).max()
        # still a probability-like score
        assert (got > 0).all() and (got <= 1.0 + 1e-12).all()

    def test_webapp_falls_back_to_conf_recal_when_the_reference_bits_are_missing(self):
        """Input: a distance-calibrated bundle but no reference bits (vault archive unreadable).
        Expect: the conf_recal line, never a crash and never a distance term silently read as zero."""
        from webapp.app import _confidence
        params, data = self._params(), self._data()
        reg = _FakeRegistry()
        OUTPUT(params).deploy_endpoint(data, params, registry=reg, k='sol', dry_run=False)
        calib = reg.calls[0]['model']['calibration']
        std = np.linspace(0.0, 1.5, 20)
        want = np.exp(-np.clip(calib['recal_a'] + calib['recal_b'] * std, 0.0, None) / calib['rmse_cv'])
        # an empty dists dict is the startup fallback signal
        assert np.allclose(_confidence(std, {'calibration': calib, 'sigma': None}, {}), want)

    def test_morgan_bits_reproduce_the_h237_fingerprint_block(self):
        """Expect: fn.morgan_bits(smiles) is bit-for-bit the F* columns of the H237 featurizer the models
        train on. If it drifts, every served distance is measured in the wrong space. Public SMILES only."""
        import python.functions as fn
        from mltrail.featurizers import BUILTIN_FEATURIZERS
        smis = ['CCO', 'c1ccccc1', 'CC(=O)Oc1ccccc1C(=O)O', 'C[C@H](N)C(=O)O']
        h = BUILTIN_FEATURIZERS['H237'](pd.DataFrame({'compound': list('abcd'), 'smiles': smis}))
        # the same bits, in the same order
        assert np.array_equal(h[[c for c in h.columns if c.startswith('F')]].to_numpy(np.uint8),
                              fn.morgan_bits(smis))

    def test_an_unparseable_smiles_is_maximally_far_from_everything(self):
        """Expect: a bad SMILES gives an all-zero fingerprint, hence distance 1.0 — the least confident
        answer. It must never read as distance 0, which would look like a perfect training-set match."""
        import python.functions as fn
        bits = fn.morgan_bits(['CCO', 'not_a_smiles'])
        # the bad row carries no bits at all
        assert bits[1].sum() == 0
        # and sits at the far end of the distance scale
        assert abs(fn.nn_tanimoto_dist(bits[1:], bits[:1])[0] - 1.0) < 1e-6

    def test_reference_bits_rebuild_from_the_vault_archive(self):
        """Input: a bundle naming ref_ids plus a vault archive holding those compounds' SMILES.
        Expect: one bit matrix per term, each with exactly the pinned number of reference rows."""
        from webapp.app import _reference_bits
        smis = ['CCO', 'c1ccccc1', 'CC(=O)Oc1ccccc1C(=O)O', 'CCCCO']
        archive = pd.DataFrame({'compound_id': ['C_0', 'C_1', 'P_0', 'P_1'], 'smiles': smis})
        reg = types.SimpleNamespace(load_training_set=lambda mid: archive)
        bundle = {'ref_ids': {'d_pub': ['P_0', 'P_1'], 'd_train': ['C_0', 'C_1', 'P_0', 'P_1']}}
        got = _reference_bits(reg, 1, bundle, {'conf_terms': ['d_pub', 'd_train']}, 'sol')
        # one reference block per term, sized by the pinned id list
        assert got['d_pub'].shape == (2, 2048) and got['d_train'].shape == (4, 2048)

    def test_reference_bits_refuse_an_incomplete_archive(self):
        """Input: a bundle pinning a compound the archive does not hold. Expect: {} — the whole set of
        terms is dropped. A SHORTER reference block would shift every distance away from the plane the
        calibration was fitted on, and the confidence would be wrong without saying so."""
        from webapp.app import _reference_bits
        archive = pd.DataFrame({'compound_id': ['C_0'], 'smiles': ['CCO']})
        reg = types.SimpleNamespace(load_training_set=lambda mid: archive)
        bundle = {'ref_ids': {'d_train': ['C_0', 'MISSING']}}
        # an incomplete block falls back rather than serving a shifted distance
        assert _reference_bits(reg, 1, bundle, {'conf_terms': ['d_train']}, 'sol') == {}

    def test_reference_bits_skip_a_model_with_no_distance_calibration(self):
        """Input: a pre-2026-12-02 bundle whose calibration has no conf_terms. Expect: {} without ever
        touching the vault archive, so an old model still loads when its training set is gone."""
        from webapp.app import _reference_bits
        def _boom(mid):
            raise AssertionError('the archive must not be read for a conf_recal-only model')
        reg = types.SimpleNamespace(load_training_set=_boom)
        # no conf_terms, no archive read
        assert _reference_bits(reg, 1, {}, {'rmse_cv': 0.5, 'recal_a': 0.0, 'recal_b': 1.0}, 'sol') == {}
