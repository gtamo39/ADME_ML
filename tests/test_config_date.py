"""Unit tests for the single run stamp — config DATE and the {DATE} expansion in PARAMS.load_params.

Every dated path of a config spells its date as {DATE}; load_params fills it from the config's own
DATE key. These tests check the expansion itself (nested dicts, lists, YAML aliases, an unquoted
integer date), the guard against a {DATE} with no DATE, and that the three live configs keep every
dated path on one stamp. No data is loaded and no path is created.
"""
import os
import tempfile
import unittest

import yaml

from python.ADME_build_ML import PARAMS, _fill_date

CONFIGS = ['config/config.yaml', 'config/config_chromlogd.yaml', 'config/config_epsa.yaml']
DATED = ['ADME_RAW_CSV', 'METRICS_PKL_RF_DIR', 'METRICS_PKL_CP_DIR']


def write_cfg(body):
    """Write a throwaway YAML config and return its path."""
    fh = tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False)
    fh.write(body)
    fh.close()
    return fh.name


class TestFillDate(unittest.TestCase):
    def test_replaces_in_nested_strings(self):
        """A {DATE} inside a dict, a list or a bare string is replaced; other types pass through."""
        out = _fill_date({'a': 'x/{DATE}', 'b': ['{DATE}_1', 2], 'c': {'d': '{DATE}'}, 'e': None}, '20261207')

        # every string gets the stamp, at any depth
        self.assertEqual(out, {'a': 'x/20261207', 'b': ['20261207_1', 2], 'c': {'d': '20261207'}, 'e': None})

    def test_leaves_strings_without_the_token(self):
        """A string with no {DATE} is returned unchanged, so undated paths cannot drift."""
        self.assertEqual(_fill_date('output/features/', '20261207'), 'output/features/')


class TestLoadParams(unittest.TestCase):
    def test_expands_from_the_date_key(self):
        """load_params fills {DATE} from DATE, in a top-level key and in a nested one."""
        p = PARAMS(write_cfg("DATE: '20260101'\nA: 'data/{DATE}_x.csv'\nB: {inner: 'r/{DATE}'}\n")).load_params()

        # the stamp reaches both depths
        self.assertEqual(p.A, 'data/20260101_x.csv')
        self.assertEqual(p.B['inner'], 'r/20260101')

    def test_yaml_alias_is_expanded_too(self):
        """An aliased value (*anchor) carries the filled string, not the raw {DATE}."""
        p = PARAMS(write_cfg("DATE: '20260101'\nX: &a 'd/{DATE}'\nY: {inner: *a}\n")).load_params()

        # the anchor and the alias agree, and neither keeps the token
        self.assertEqual(p.X, p.Y['inner'])
        self.assertNotIn('{DATE}', p.Y['inner'])

    def test_unquoted_integer_date(self):
        """YAML reads a bare 20261207 as an int; the expansion still produces the digits."""
        p = PARAMS(write_cfg("DATE: 20261207\nA: 'data/{DATE}_x.csv'\n")).load_params()

        # str() of the int, not '20261207.0' and not an error
        self.assertEqual(p.A, 'data/20261207_x.csv')

    def test_run_date_overrides_the_config(self):
        """--run_date wins over the DATE key, and every dated path follows the override."""
        path = write_cfg("DATE: '20260101'\nA: 'data/{DATE}_x.csv'\nB: {inner: 'r/{DATE}'}\n")
        p = PARAMS(path).load_params(run_date='20261207')

        # the override reaches DATE itself and both depths
        self.assertEqual((p.DATE, p.A, p.B['inner']), ('20261207', 'data/20261207_x.csv', 'r/20261207'))
        # the file on disk keeps its own stamp
        self.assertEqual(yaml.safe_load(open(path))['DATE'], '20260101')

    def test_run_date_on_a_config_without_the_token_raises(self):
        """--run_date against a config with literal dates fails, instead of doing nothing in silence."""
        with self.assertRaises(AssertionError):
            PARAMS(write_cfg("A: 'data/20260101_x.csv'\n")).load_params(run_date='20261207')

    def test_missing_date_key_raises(self):
        """A config that uses {DATE} without a DATE key fails loudly, instead of writing an empty stamp."""
        with self.assertRaises(AssertionError):
            PARAMS(write_cfg("A: 'data/{DATE}_x.csv'\n")).load_params()

    def test_config_without_the_token_still_loads(self):
        """A config that never says {DATE} needs no DATE key."""
        p = PARAMS(write_cfg("A: 'data/plain.csv'\n")).load_params()

        # nothing to fill, nothing to fail
        self.assertEqual(p.A, 'data/plain.csv')


class TestLiveConfigs(unittest.TestCase):
    def test_every_dated_path_uses_the_token(self):
        """In the YAML source, each dated path spells its date as {DATE} and never as digits."""
        for c in CONFIGS:
            raw = yaml.safe_load(open(c))
            for k in DATED:
                # the literal date is gone from the source value
                self.assertIn('{DATE}', raw[k], f'{c}:{k}')

    def test_one_stamp_drives_every_dated_path(self):
        """After load_params, each dated path carries the config's DATE and no leftover token."""
        for c in CONFIGS:
            p = PARAMS(c).load_params()
            for k in DATED:
                v = getattr(p, k)
                # the stamp is in the resolved path, and nothing is left to fill
                self.assertIn(str(p.DATE), v, f'{c}:{k}')
                self.assertNotIn('{DATE}', v, f'{c}:{k}')


if __name__ == '__main__':
    unittest.main()
