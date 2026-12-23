"""The whole chain on the synthetic archive: build, search, finalize, report."""

import json

import pytest
import yaml
from solarsteps_screening.cli import main


@pytest.fixture
def files(tmp_path, archive):
    campaign = tmp_path / "campaign.yaml"
    campaign.write_text(
        yaml.dump(
            {
                "data": {
                    "root": str(archive),
                    "filename_format": "NetCDF4_sds_%Y-%m-%dT%H_%M_%SZ.nc",
                    "bbox": "4,50,18,62",
                },
                "sequences": {
                    "n_input": 4,
                    "n_output": 4,
                    "n_tuning": 4,
                    "n_confirmation": 3,
                    "n_test": 3,
                    "min_gap_steps": 4,
                    "seed": 1,
                },
                "evaluation": {
                    "ensemble_members": 3,
                    "test_ensemble_members": 3,
                    "workers": 1,
                },
                "workdir": str(tmp_path / "work"),
            }
        )
    )
    study = tmp_path / "study.yaml"
    study.write_text(
        yaml.dump(
            {
                "name": "e2e",
                "noise_method": "local-SSFT",
                "algorithm": "tpe",
                "max_evals": 4,
                "max_stages": 1,
                "space": {
                    "ar_order": [1, 2],
                    "noise_win_km": [100, 500],
                    "noise_std_win_km": [100, 500],
                    "scale_ratio": [1.7, 3.3],
                },
                "references": [
                    {
                        "name": "base",
                        "ar_order": 1,
                        "noise_win_km": 200,
                        "noise_std_win_km": 120,
                        "scale_ratio": 2.0,
                    },
                ],
            }
        )
    )
    return campaign, study, tmp_path / "work"


def test_the_full_chain_produces_a_report(files, capsys):
    campaign, study, work = files
    args = ["--campaign", str(campaign)]

    main(["build", *args])
    main(["search", *args, "--study", str(study)])
    main(
        ["finalize", *args, "--study", str(study), "--top-k", "2", "--noise-repeats", "2"]
    )
    main(["report", *args, "--study", str(study)])

    directory = work / "studies" / "e2e"
    final = json.loads((directory / "final.json").read_text())
    assert final["chosen"].startswith("tuned_")
    assert final["noise_floor"]["repeats"] == 2
    assert {row["name"] for row in final["test"]} == {final["chosen"], "reference: base"}
    assert "CASCADE_SCALE_RATIO" in final["sunflow_settings"]

    summary = (directory / "report" / "summary.md").read_text()
    for heading in ("## Stages and edge hits", "## Confirmation", "## Test", "Chosen"):
        assert heading in summary
    for table in ("nCRPS by lead time (confirmation):", "nCRPS by lead time (test):"):
        assert table in summary
    assert "| lead (min) |" in summary and "| mean |" in summary
    for name in ("convergence.png", "response.png", "pairs.png", "test_by_lead.png"):
        assert (directory / "report" / name).stat().st_size > 1000


def test_search_before_build_says_what_to_do(files):
    campaign, study, _ = files

    with pytest.raises(SystemExit, match="build"):
        main(["search", "--campaign", str(campaign), "--study", str(study)])


def test_a_configuration_error_is_reported_without_a_traceback(files, tmp_path):
    campaign, _, _ = files
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.dump({"name": "x", "noise_method": "SSFT", "space": {}}))

    with pytest.raises(SystemExit, match="configuration error"):
        main(["search", "--campaign", str(campaign), "--study", str(bad)])


def test_the_synthetic_command_writes_the_archive(tmp_path):
    main(
        [
            "synthetic",
            "--out",
            str(tmp_path / "data"),
            "--days",
            "1",
            "--ny",
            "20",
            "--nx",
            "30",
        ]
    )

    assert len(list((tmp_path / "data").glob("*.nc"))) == 43
