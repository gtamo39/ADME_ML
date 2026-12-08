"""Unit tests for the CDD Collections column — DATA._collection_map and where the column travels.

The vault walk (fn.cdd_vault_df) is replaced by a counting stub, so these tests check the CACHE LOGIC
and the joins, not the CDD API: when the vault is walked, what the cache holds, which rows get a
collection, and that the column stops before the modelling frame. Synthetic frames only — public
SMILES, fake compound ids, invented collection names.
"""
import os
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import python.functions as fn
from python.ADME_build_ML import DATA

# public SMILES only (RDKit examples) — safe stand-ins for real structures
CCO, BENZ, ASP, CAF = 'CCO', 'c1ccccc1', 'CC(=O)Oc1ccccc1C(=O)O', 'Cn1cnc2c1c(=O)n(C)c(=O)n2C'

# what the stubbed vault walk returns: one row per (molecule, batch), so I_1 appears twice
VAULT = [{'name': 'I_1', 'collection': 'AJ;AK'},
         {'name': 'I_1', 'collection': 'AJ;AK'},
         {'name': 'I_2', 'collection': 'BP'},
         {'name': 'I_3', 'collection': ''}]


def _params(tmp):
    """PARAMS stand-in: the two cache paths in tmp, a CDD config that only has to carry a vault id."""
    cdd = os.path.join(tmp, 'cdd.yaml')
    with open(cdd, 'w') as fh:
        fh.write('vault: 7108\n')
    return types.SimpleNamespace(
        CDD_CONFIG=cdd, CDD_TOKEN=os.path.join(tmp, 'token'),
        ADME_RAW_CSV=os.path.join(tmp, 'adme.csv'), COLLECTIONS_CSV=os.path.join(tmp, 'collections.csv'),
        ADME_ENDPOINTS={'logd': {'col': 'x', 'transform': 'identity', 'unit': 'logD7.4'}})


def _walk_stub(calls, rows=VAULT):
    """Stand in for fn.cdd_vault_df: record every call, return a fixed vault frame."""
    def stub(columns, vault=None, token_file=None, page_size=1000):
        calls.append(vault)
        return pd.DataFrame(rows, columns=columns)
    return stub


def _write_pull(params, rows):
    """Write the synthetic ADME_RAW_CSV that load_df_internal_exp_all reads."""
    pd.DataFrame(rows).to_csv(params.ADME_RAW_CSV, index=False)


class TestCollectionMap(unittest.TestCase):
    """DATA._collection_map — one vault walk, cached to COLLECTIONS_CSV."""

    def test_the_vault_is_walked_once_and_then_read_from_the_cache(self):
        """Input: no cache file, then a second call with overwrite=False. Expect: exactly ONE walk. The
        walk is ~20k molecules over the network, so a second read must never repeat it."""
        with tempfile.TemporaryDirectory() as tmp:
            params, calls = _params(tmp), []
            with mock.patch('python.ADME_build_ML.fn.cdd_vault_df', _walk_stub(calls)):
                first = DATA()._collection_map(params)
                second = DATA()._collection_map(params)
            # the vault was walked for the missing cache, and not again
            self.assertEqual(len(calls), 1)
            # the vault id came from the CDD config, not from a literal in the code
            self.assertEqual(calls[0], 7108)
            # the cache file now exists and both calls gave the same map
            self.assertTrue(os.path.exists(params.COLLECTIONS_CSV))
            self.assertEqual(first['I_1'], second['I_1'])

    def test_overwrite_walks_the_vault_again(self):
        """Input: a cache that already exists, then overwrite=True. Expect: a second walk. A compound
        moved to a new collection in CDD must reach the cache without deleting the file by hand."""
        with tempfile.TemporaryDirectory() as tmp:
            params, calls = _params(tmp), []
            with mock.patch('python.ADME_build_ML.fn.cdd_vault_df', _walk_stub(calls)):
                DATA()._collection_map(params)
                DATA()._collection_map(params, overwrite=True)
            # the cache did not stop the explicit re-pull
            self.assertEqual(len(calls), 2)

    def test_the_cache_holds_one_row_per_compound(self):
        """Input: a vault frame where I_1 has two batches, so the walk returns it twice. Expect: one
        cached row per name. A duplicated name would make the .map onto the pull raise."""
        with tempfile.TemporaryDirectory() as tmp:
            params = _params(tmp)
            with mock.patch('python.ADME_build_ML.fn.cdd_vault_df', _walk_stub([])):
                series = DATA()._collection_map(params)
            cached = pd.read_csv(params.COLLECTIONS_CSV)
            # the two I_1 batches collapsed to one row
            self.assertEqual(len(cached), 3)
            # the index is unique, which is what .map needs
            self.assertTrue(series.index.is_unique)
            # several collections stay in one ';'-joined cell, as in the CDD web export
            self.assertEqual(series['I_1'], 'AJ;AK')


class TestCollectionsColumn(unittest.TestCase):
    """Where the Collections column travels: onto the pull, onto df_all, and no further."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.params = _params(self.tmp.name)
        self.patch = mock.patch('python.ADME_build_ML.fn.cdd_vault_df', _walk_stub([]))
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_the_pull_gains_the_collections_column(self):
        """Input: a cached pull of three compounds, one of them (I_9) absent from the vault map.
        Expect: a Collections column, filled from CDD, NaN where the vault knows no such molecule."""
        _write_pull(self.params, [{'name': 'I_1', 'smiles': CCO, 'x': 1.0},
                                  {'name': 'I_2', 'smiles': BENZ, 'x': 2.0},
                                  {'name': 'I_9', 'smiles': ASP, 'x': 3.0}])
        data = DATA()
        data.load_df_internal_exp_all(self.params, overwrite=False)
        got = data.df_internal_exp_all.set_index('name')['Collections']
        # the column is there and carries the vault's ';'-joined names
        self.assertEqual(got['I_1'], 'AJ;AK')
        self.assertEqual(got['I_2'], 'BP')
        # a compound the vault map does not hold is NaN, never an empty-looking guess
        self.assertTrue(pd.isna(got['I_9']))
        # the pull keeps every row it had
        self.assertEqual(len(data.df_internal_exp_all), 3)

    def test_df_all_carries_collections_on_the_internal_rows_only(self):
        """Input: a wide frame built from one internal and one public row. Expect: the internal row
        carries its collection and the public row is NaN — a ChEMBL molecule is in no CDD collection."""
        _write_pull(self.params, [{'name': 'I_1', 'smiles': CCO, 'x': 1.0}])
        data = DATA()
        data.load_df_internal_exp_all(self.params, overwrite=False)
        data.dfs['logd'] = pd.DataFrame([
            {'compound': 'I_1', 'smiles': CCO,  'label': 1.0, 'source': 'internal', 'origin': 'internal'},
            {'compound': 'P_1', 'smiles': CAF,  'label': 2.0, 'source': 'EXP',      'origin': 'pub_a'}])
        data.load_combine_dfs(self.params)
        got = data.df_all.set_index('compound')['Collections']
        # the internal compound keeps its CDD collections
        self.assertEqual(got['I_1'], 'AJ;AK')
        # the public compound has none
        self.assertTrue(pd.isna(got['P_1']))
        # Collections is the last column, so no positional reader of df_all shifts
        self.assertEqual(list(data.df_all.columns)[-1], 'Collections')

    def test_collections_never_reaches_the_modelling_frame(self):
        """Rationale: ML_data feeds the features, the folds and the deployed training set. A stray text
        column there would reach the model. Expect: build_ML_data_<ep> has no Collections column."""
        _write_pull(self.params, [{'name': 'I_1', 'smiles': CCO, 'x': 1.0}])
        data = DATA()
        data.load_df_internal_exp_all(self.params, overwrite=False)
        data.dfs['logd'] = pd.DataFrame([
            {'compound': 'I_1', 'smiles': CCO,  'label': 1.0, 'source': 'internal', 'origin': 'internal'},
            {'compound': 'P_1', 'smiles': CAF,  'label': 2.0, 'source': 'EXP',      'origin': 'pub_a'}])
        data.load_combine_dfs(self.params)
        data.params = self.params
        data.MF_features['all'] = pd.DataFrame({'compound': ['I_1', 'P_1'], 'F0': [0.1, 0.2], 'F1': [0.3, 0.4]})
        data.build_ML_data_logd()
        # the modelling frame stops at the columns the model was always given
        self.assertNotIn('Collections', data.ML_data['logd'].columns)
        # and it still holds both compounds, so nothing was dropped by the new column
        self.assertEqual(len(data.ML_data['logd']), 2)


if __name__ == '__main__':
    unittest.main()


class TestCollectionFolds(unittest.TestCase):
    """fn.collection_folds — leave-one-collection-group-out splits, public rows always in TRAIN."""

    IDS = [f'C_{i}' for i in range(10)]
    COLL = pd.Series(['AJ'] * 4 + ['AP'] * 3 + ['AP;AA', 'BA'] + [np.nan], index=IDS)
    GROUPS = [['AJ'], ['AP', 'AP;AA'], ['BA']]

    def _folds(self, pub_ids=None):
        return fn.collection_folds(self.IDS, self.COLL, self.GROUPS, pub_ids=pub_ids)

    def test_each_group_is_held_out_exactly_once(self):
        """Input: three groups over ten compounds. Expect: one fold per group, in the order given, and
        the three test blocks are disjoint — no compound is predicted twice."""
        folds = self._folds()
        test = [te for _, te in folds]
        # one fold per group, in the order asked for
        self.assertEqual([len(t) for t in test], [4, 4, 1])
        # and no compound appears in two held-out blocks
        self.assertEqual(len(set().union(*map(set, test))), sum(len(t) for t in test))

    def test_a_held_out_compound_is_never_in_its_own_train_block(self):
        """Rationale: this is the whole point of the arm. Expect: for every fold, train and test share
        no compound. A leak here would make the held-out collection look easy."""
        for train, test in self._folds():
            # the held-out collection is absent from the model's training rows
            self.assertEqual(set(train) & set(test), set())

    def test_a_compound_in_no_group_never_leaves_train(self):
        """Input: C_9 has no collection (NaN). Expect: it trains in all three folds and is tested in
        none. Dropping it instead would throw away a labelled compound for no reason."""
        folds = self._folds()
        # it is in every train block
        self.assertTrue(all('C_9' in train for train, _ in folds))
        # and in no test block
        self.assertFalse(any('C_9' in test for _, test in folds))

    def test_the_match_is_on_the_exact_collections_value(self):
        """Input: C_7 is in two collections, so its value is the joined string 'AP;AA'. Expect: a group
        of ['AP'] alone does NOT hold it out; ['AP', 'AP;AA'] does. The join makes exact matching the
        only safe rule, and this test is what documents it."""
        narrow = fn.collection_folds(self.IDS, self.COLL, [['AP']])
        # 'AP' alone holds out the three single-collection compounds, not the joined one
        self.assertEqual(sorted(narrow[0][1]), ['C_4', 'C_5', 'C_6'])
        # the group that names the joined value takes all four
        self.assertEqual(sorted(self._folds()[1][1]), ['C_4', 'C_5', 'C_6', 'C_7'])

    def test_public_ids_join_every_train_block_and_no_test_block(self):
        """Input: two public ids. Expect: both train in all three folds and are tested in none — the
        augmented shape of DATA.fold_ids_aug, where only the internal collections move."""
        folds = self._folds(pub_ids=['P_1', 'P_2'])
        for train, test in folds:
            # the public block trains everywhere
            self.assertTrue({'P_1', 'P_2'} <= set(train))
            # and is never scored
            self.assertEqual({'P_1', 'P_2'} & set(test), set())

    def test_a_group_that_matches_nothing_raises(self):
        """Rationale: the groups are exact strings, so a typo ('AA;AP' for 'AP;AA') would silently give
        an empty test fold and a meaningless metric. Expect: an AssertionError instead."""
        with self.assertRaises(AssertionError):
            fn.collection_folds(self.IDS, self.COLL, [['AJ'], ['AA;AP']])


class TestFoldMetricsTable(unittest.TestCase):
    """fn.fold_metrics_table — one labelled metrics row per fold, with that fold's own train size."""

    def test_one_row_per_fold_with_its_own_train_size(self):
        """Input: a 3-fold pred_df and the folds that made it. Expect: one row per fold, labelled, each
        carrying its OWN n_train — the train size changes with the size of the collection held out."""
        pred = pd.DataFrame({'fold': [1, 1, 2, 2, 3, 3],
                             'real_y': [1.0, 2.0, 3.0, 4.0, 5.0, 7.0],
                             'pred_y': [1.1, 2.1, 3.1, 4.1, 5.1, 7.1]})
        folds = [[['a'] * 10, []], [['a'] * 20, []], [['a'] * 30, []]]
        got = fn.fold_metrics_table(pred, ['AJ', 'AP', 'BA'], folds)
        # one row per fold, in fold order, labelled by what it held out
        self.assertEqual(list(got['held out']), ['AJ', 'AP', 'BA'])
        # each row reports the train size of ITS fold, not a shared number
        self.assertEqual(list(got['n_train']), [10, 20, 30])
        # n_test and the label spread come from that fold alone
        self.assertEqual(list(got['n_test']), [2, 2, 2])
        self.assertEqual(got.loc[2, 'test_std'], round(float(np.std([5.0, 7.0], ddof=1)), 3))
