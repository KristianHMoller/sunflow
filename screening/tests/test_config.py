import pytest
import yaml
from conftest import make_study
from solarsteps_screening.config import (
    ConfigError,
    StudyConfig,
    load_campaign,
    load_study,
)


class TestStudyValidation:
    def test_a_valid_study_passes(self):
        make_study()

    def test_the_shipped_presets_are_valid(self):
        from pathlib import Path

        configs = Path(__file__).resolve().parents[1] / "configs"
        for name in ("study_local_ssft.yaml", "study_ssft.yaml"):
            study = load_study(configs / name)
            assert study.references

    @pytest.mark.parametrize(
        "overrides, message",
        [
            ({"noise_method": "other"}, "noise_method"),
            ({"algorithm": "grid"}, "algorithm"),
            ({"max_evals": 0}, "at least 1"),
            ({"edge_fraction": 0.6}, "edge_fraction"),
        ],
    )
    def test_invalid_settings_are_rejected(self, overrides, message):
        with pytest.raises(ConfigError, match=message):
            make_study(**overrides)

    def test_local_ssft_needs_the_second_window(self):
        space = {k: v for k, v in make_study().space.items() if k != "noise_std_win_km"}

        with pytest.raises(ConfigError, match="noise_std_win_km"):
            make_study(space=space)

    def test_ssft_must_not_have_the_second_window(self):
        with pytest.raises(ConfigError, match="does not use"):
            make_study(noise_method="SSFT")

    def test_exactly_one_cascade_setting_is_required(self):
        both = {**make_study().space, "n_levels": [4, 9]}
        neither = {k: v for k, v in make_study().space.items() if k != "scale_ratio"}

        for space in (both, neither):
            with pytest.raises(ConfigError, match="exactly one"):
                make_study(space=space)

    def test_a_reversed_range_is_rejected(self):
        with pytest.raises(ConfigError, match="low < high"):
            make_study(space={**make_study().space, "noise_win_km": [100, 20]})

    def test_unknown_space_keys_are_rejected(self):
        with pytest.raises(ConfigError, match="unknown space"):
            make_study(space={**make_study().space, "window": [1, 2]})

    def test_a_typo_in_a_study_file_is_reported(self, tmp_path):
        path = tmp_path / "study.yaml"
        path.write_text(
            yaml.dump({"name": "x", "noise_method": "SSFT", "max_eval": 3, "space": {}})
        )

        with pytest.raises(ConfigError, match="max_eval"):
            load_study(path)


class TestCampaignLoading:
    def write(self, tmp_path, **sections):
        path = tmp_path / "campaign.yaml"
        path.write_text(yaml.dump(sections))
        return path

    def data(self):
        return {"root": "archive", "filename_format": "%Y.nc", "bbox": "4,50,18,62"}

    def test_relative_paths_are_resolved_against_the_file(self, tmp_path):
        campaign = load_campaign(self.write(tmp_path, data=self.data(), workdir="out"))

        assert campaign.data.root == str(tmp_path / "archive")
        assert campaign.work == tmp_path / "out"

    def test_the_test_day_range_becomes_a_tuple(self, tmp_path):
        path = self.write(
            tmp_path, data=self.data(), sequences={"test_days_of_month": [5, 10]}
        )

        assert load_campaign(path).sequences.test_days_of_month == (5, 10)

    def test_unknown_sections_are_rejected(self, tmp_path):
        with pytest.raises(ConfigError, match="unknown section"):
            load_campaign(self.write(tmp_path, data=self.data(), extra={}))

    def test_a_missing_data_section_is_rejected(self, tmp_path):
        with pytest.raises(ConfigError, match="data"):
            load_campaign(self.write(tmp_path, sequences={}))

    def test_too_few_input_maps_for_ar2_are_rejected(self, tmp_path):
        path = self.write(tmp_path, data=self.data(), sequences={"n_input": 2})

        with pytest.raises(ConfigError, match="n_input"):
            load_campaign(path)

    def test_the_horizon_and_the_number_of_lead_times_exclude_each_other(self, tmp_path):
        path = self.write(
            tmp_path, data=self.data(), sequences={"n_output": 8, "horizon_minutes": 120}
        )

        with pytest.raises(ConfigError, match="either"):
            load_campaign(path)

    def test_a_horizon_alone_is_accepted(self, tmp_path):
        path = self.write(tmp_path, data=self.data(), sequences={"horizon_minutes": 120})

        assert load_campaign(path).sequences.horizon_minutes == 120

    def test_a_verification_box_inside_the_model_domain_is_accepted(self, tmp_path):
        data = {**self.data(), "verification_bbox": "8,54.5,15.3,57.8"}

        campaign = load_campaign(self.write(tmp_path, data=data))

        assert campaign.data.verification_bbox == "8,54.5,15.3,57.8"

    @pytest.mark.parametrize(
        "box, message",
        [
            ("2,50,16,57", "inside"),
            ("6,50,16,70", "inside"),
            ("6,50,16", "bbox"),
            ("16,50,6,57", "bbox"),
        ],
    )
    def test_a_verification_box_that_does_not_fit_is_rejected(
        self, tmp_path, box, message
    ):
        data = {**self.data(), "verification_bbox": box}

        with pytest.raises(ConfigError, match=message):
            load_campaign(self.write(tmp_path, data=data))

    def test_the_domain_gap_limit_must_be_a_share(self, tmp_path):
        path = self.write(
            tmp_path, data=self.data(), sequences={"max_domain_nan_fraction": 1.5}
        )

        with pytest.raises(ConfigError, match="between 0 and 1"):
            load_campaign(path)

    def test_the_shipped_campaign_files_load(self):
        from pathlib import Path

        configs = Path(__file__).resolve().parents[1] / "configs"
        for name in (
            "campaign_template.yaml",
            "campaign_poc_mtg.yaml",
            "campaign_pilot_example_data.yaml",
        ):
            assert load_campaign(configs / name).data.bbox

    def test_the_templates_run_on_denmark_plus_a_margin_and_score_denmark(self):
        from pathlib import Path

        configs = Path(__file__).resolve().parents[1] / "configs"
        for name in ("campaign_template.yaml", "campaign_poc_mtg.yaml"):
            data = load_campaign(configs / name).data

            assert data.bbox == "4.0,52.5,18.3,59.8"
            assert data.verification_bbox == "8.0,54.5,15.3,57.8"

            lon0, lat0, lon1, lat1 = (float(v) for v in data.bbox.split(","))
            v_lon0, v_lat0, v_lon1, v_lat1 = (
                float(v) for v in data.verification_bbox.split(",")
            )
            # Clouds that moved this far during 2 h (99th percentile of the measured
            # displacement within the scored box) must still start inside the domain; the
            # margin is that plus one degree on every side.
            assert v_lon0 - lon0 >= 2.5 + 1  # eastward motion: comes from the west
            assert lon1 - v_lon1 >= 1.75 + 1  # westward motion: comes from the east
            assert v_lat0 - lat0 >= 0.9 + 1  # northward motion: comes from the south
            assert lat1 - v_lat1 >= 0.4 + 1  # southward motion: comes from the north


def test_study_config_defaults_follow_the_paper():
    study = StudyConfig(name="s", noise_method="SSFT", space={})

    assert study.algorithm == "atpe"
    assert study.max_evals == 50
