import numpy as np
import pandas as pd

from data_quality_check import run_checks


def test_clean_data_passes(price_df):
    report = run_checks(price_df, "TEST")
    assert report.passed


def test_missing_column_is_hard_failure(price_df):
    broken = price_df.drop(columns=["High"])
    report = run_checks(broken, "TEST")
    assert not report.passed


def test_nonpositive_price_is_hard_failure(price_df):
    broken = price_df.copy()
    broken.iloc[5, broken.columns.get_loc("Close")] = -1.0
    report = run_checks(broken, "TEST")
    assert not report.passed


def test_empty_dataframe_fails():
    empty = pd.DataFrame(columns=["Open", "High", "Low", "Close"])
    report = run_checks(empty, "TEST")
    assert not report.passed


def test_duplicate_index_is_hard_failure(price_df):
    broken = pd.concat([price_df, price_df.iloc[[0]]])
    report = run_checks(broken, "TEST")
    assert not report.passed


def test_large_gap_is_warning_not_failure(price_df):
    gappy = price_df.drop(price_df.index[100:110])
    report = run_checks(gappy, "TEST")
    assert report.passed  # gaps are warnings, not hard failures
    assert any("gap" in w.lower() for w in report.warnings)
