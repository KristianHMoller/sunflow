from solarsteps_screening.report import _fmt, _table, lead_table

ENTRIES = [
    {"name": "tuned", "by_lead": [0.02, 0.05, 0.08]},
    {"name": "reference", "by_lead": [0.03, 0.04, 0.09]},
]


class TestLeadTable:
    def test_one_row_per_lead_time_and_a_mean(self):
        lines = lead_table(ENTRIES, 10)

        assert lines[0] == "| lead (min) | tuned | reference |"
        assert [line.split("|")[1].strip() for line in lines[2:]] == [
            "10",
            "20",
            "30",
            "mean",
        ]

    def test_the_lowest_score_of_each_row_is_bold(self):
        rows = lead_table(ENTRIES, 10)[2:]

        assert rows[0] == "| 10 | **0.02000** | 0.03000 |"
        assert rows[1] == "| 20 | 0.05000 | **0.04000** |"

    def test_the_mean_row_averages_over_the_lead_times(self):
        mean = lead_table(ENTRIES, 10)[-1]

        assert mean == "| mean | **0.05000** | 0.05333 |"

    def test_lead_times_follow_the_step_of_the_data(self):
        rows = lead_table(ENTRIES, 15)[2:]

        assert [row.split("|")[1].strip() for row in rows[:3]] == ["15", "30", "45"]

    def test_missing_scores_do_not_break_the_table(self):
        entries = [
            {"name": "a", "by_lead": [float("nan"), 0.1]},
            {"name": "b", "by_lead": [float("nan"), 0.2]},
        ]

        rows = lead_table(entries, 10)[2:]

        assert rows[0] == "| 10 | nan | nan |"
        assert rows[1] == "| 20 | **0.10000** | 0.20000 |"


class TestNumberFormat:
    def test_scores_have_five_decimals(self):
        assert _fmt(0.0652319199994) == "0.06523"

    def test_an_interval_reads_as_one_bracket(self):
        assert _fmt([0.0622073, 0.0682685]) == "[0.06221, 0.06827]"

    def test_a_paired_difference_shows_the_mean_and_its_interval(self):
        diff = {"mean": 0.0002266, "ci": [2.07e-06, 0.000461]}

        assert _fmt(diff) == "0.00023 [0.00000, 0.00046]"

    def test_text_and_parameters_are_left_alone(self):
        assert _fmt("tuned_1") == "tuned_1"
        assert _fmt({"ar_order": 1}) == "{'ar_order': 1}"

    def test_a_table_formats_its_cells(self):
        rows = [{"name": "a", "loss": 0.123456789, "ci": [0.1, 0.2]}]

        lines = _table(rows, ["name", "loss", "ci", "missing"])

        assert lines[2] == "| a | 0.12346 | [0.10000, 0.20000] |  |"
