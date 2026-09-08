from __future__ import annotations

from scripts.simulate_ingestion_pipeline import run_simulation


def test_ingestion_simulation_contract(tmp_path):
    report = run_simulation(tmp_path / "ingestion-simulation.pdf")

    assert report["status"] == "passed"
    assert report["checks_passed"] == report["checks_total"] == 24
    assert report["failed_checks"] == []
