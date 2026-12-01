"""Prepare clinical metadata and bilateral mean PTA4 for all three sessions."""

from pathlib import Path
import argparse

import pandas as pd

SITE_NAMES = {
    "Dub": "dublin",
    "Ghe": "ghent",
    "UIL": "illinois",
    "Rgb": "regensburg",
    "UKT": "tuebingen",
    "ZUR": "zuerich",
}
SITE_ABBREVIATIONS = {
    "Dub": "TCD",
    "Ghe": "BCG",
    "UIL": "UIUC",
    "Rgb": "UR",
    "UKT": "UKT",
    "ZUR": "UZH",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--master", type=Path, required=True, help="TiDe_data_FINAL_v2.csv"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = pd.read_csv(args.master, low_memory=False)
    columns = [
        "study_id",
        "Site.x",
        "Group",
        "esit_a1",
        "intro_gender",
        "PTA4_ALE",
        "PTA4_ARE",
        "THI_SCORE",
    ]
    data = (
        raw[columns]
        .rename(
            columns={
                "study_id": "participant_id",
                "Site.x": "site",
                "esit_a1": "Age",
                "intro_gender": "Gender",
                "THI_SCORE": "THI",
            }
        )
        .copy()
    )
    assert data.participant_id.is_unique
    raw_site = data.site.copy()
    data["site"] = raw_site.map(SITE_NAMES)
    data["site_abbr"] = raw_site.map(SITE_ABBREVIATIONS)
    for column in ["Age", "Gender", "PTA4_ALE", "PTA4_ARE", "THI"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    high_pta = data[["PTA4_ALE", "PTA4_ARE"]].gt(90).any(axis=1)
    excluded = data.loc[high_pta, ["participant_id"]].copy()
    data = data.loc[~high_pta].copy()
    data["PTA_AVE"] = (data.PTA4_ALE + data.PTA4_ARE) / 2
    data = data[
        [
            "participant_id",
            "site",
            "site_abbr",
            "Group",
            "Age",
            "Gender",
            "PTA_AVE",
            "THI",
        ]
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False)
    excluded.to_csv(
        args.output.with_name(args.output.stem + "_excluded_subjects.csv"), index=False
    )
    print(f"Saved metadata for {len(data)} participants; exclusions: {len(excluded)}")


if __name__ == "__main__":
    main()
