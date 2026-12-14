import pandas as pd
import pytest
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "Data" / "experiments" / "coverage_assessment"


@pytest.mark.skipif(not (OUT / "validation_results.csv").exists(), reason="run lemon.coverage_report first")
def test_validation_all_pass_and_counts_reconcile():
    v = pd.read_csv(OUT / "validation_results.csv")
    assert (v.result == "PASS").all()
    c = pd.read_csv(OUT / "coverage_summary.csv")
    assert c.reconciles.all()
    assert (c.in_scope_series == c.candidate_series - c.not_yet_launched - c.out_of_sow_scope).all()
    assert (c.partial_series == 0).all()
