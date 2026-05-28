import argparse
import json
from pathlib import Path

import pandas as pd


BASE_COLUMNS = [
    "session_id",
    "source_endpoint",
    "source_file",
    "play_id",
    "track_id",
    "play_match_key",
    "ball_match_key",
]
TRACKING_METADATA_COLUMNS = [
    "session_id",
    "source_endpoint",
    "source_file",
    "play_id",
    "track_id",
    "ball_match_key",
    "trackStartTime",
    "kind",
    "version",
]


def clean_column_name(column_name):
    cleaned = "".join(
        character if character.isalnum() else "_"
        for character in str(column_name)
    ).strip("_")
    return cleaned or "value"


def clean_columns(columns):
    seen = {}
    cleaned_columns = []

    for column in columns:
        cleaned = clean_column_name(column)
        count = seen.get(cleaned, 0)
        seen[cleaned] = count + 1

        if count:
            cleaned = f"{cleaned}_{count + 1}"

        cleaned_columns.append(cleaned)

    return cleaned_columns


def first_existing_value(row, candidate_columns):
    for column in candidate_columns:
        if column in row and pd.notna(row[column]) and row[column] != "":
            return str(row[column])
    return None


def load_json_records(path):
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        return [data]

    return [{"value": data}]


def json_file_to_frame(path, endpoint):
    session_id = path.stem
    records = load_json_records(path)

    if records:
        frame = pd.json_normalize(records)
        frame.columns = clean_columns(frame.columns)
    else:
        frame = pd.DataFrame()

    frame.insert(0, "source_file", str(path))
    frame.insert(0, "source_endpoint", endpoint)
    frame.insert(0, "session_id", session_id)

    play_candidates = [
        "playId",
        "playID",
        "play_id",
        "play_id_id",
        "play_id_value",
        "id",
    ]
    track_candidates = [
        "trackId",
        "track_id",
        "track_id_id",
        "id",
    ]

    frame["play_id"] = frame.apply(
        lambda row: first_existing_value(row, play_candidates),
        axis=1,
    )
    frame["track_id"] = frame.apply(
        lambda row: first_existing_value(row, track_candidates),
        axis=1,
    )

    frame["play_match_key"] = frame.apply(
        lambda row: (
            f"{row['session_id']}::{row['play_id']}"
            if pd.notna(row["play_id"]) and row["play_id"]
            else None
        ),
        axis=1,
    )
    frame["ball_match_key"] = frame.apply(
        lambda row: (
            f"{row['session_id']}::{row['play_id']}::{row['track_id']}"
            if (
                endpoint == "balls"
                and pd.notna(row["play_id"])
                and row["play_id"]
                and pd.notna(row["track_id"])
                and row["track_id"]
            )
            else None
        ),
        axis=1,
    )

    ordered_columns = [
        column for column in BASE_COLUMNS if column in frame.columns
    ]
    remaining_columns = [
        column for column in frame.columns if column not in ordered_columns
    ]
    return frame[ordered_columns + remaining_columns]


def endpoint_to_frame(input_dir, endpoint):
    endpoint_dir = input_dir / endpoint
    json_files = sorted(endpoint_dir.glob("*.json"))

    if not json_files:
        return pd.DataFrame(columns=BASE_COLUMNS)

    frames = [
        json_file_to_frame(path, endpoint)
        for path in json_files
    ]
    return pd.concat(frames, ignore_index=True, sort=False)


def prepare_tracking_rows(balls, tracking_kind, prefix):
    if "play_match_key" not in balls.columns or "kind" not in balls.columns:
        return pd.DataFrame()

    kind_mask = (
        balls["kind"]
        .astype("string")
        .str.strip()
        .str.lower()
        .eq(tracking_kind)
    )
    tracking_rows = balls.loc[kind_mask].copy()
    rename_map = {
        column: f"{prefix}_{column}"
        for column in TRACKING_METADATA_COLUMNS
        if column in tracking_rows.columns and column != "play_match_key"
    }
    tracking_rows = tracking_rows.rename(columns=rename_map)

    if "play_match_key" in tracking_rows.columns:
        tracking_rows = tracking_rows.drop_duplicates(subset=["play_match_key"])

    return tracking_rows


def build_combined_trackman_events(plays, balls):
    if plays.empty:
        return plays.copy()

    combined = plays.copy()

    if "play_match_key" not in combined.columns or "play_match_key" not in balls.columns:
        combined["has_pitch_tracking"] = False
        combined["has_hit_tracking"] = False
        combined["has_any_tracking"] = False
        return combined

    pitch_tracking = prepare_tracking_rows(balls, "pitch", "pitch_tracking")
    hit_tracking = prepare_tracking_rows(balls, "hit", "hit_tracking")
    pitch_tracking_keys = set(pitch_tracking["play_match_key"].dropna())
    hit_tracking_keys = set(hit_tracking["play_match_key"].dropna())

    if not pitch_tracking.empty:
        combined = combined.merge(
            pitch_tracking,
            how="left",
            on="play_match_key",
        )

    if not hit_tracking.empty:
        combined = combined.merge(
            hit_tracking,
            how="left",
            on="play_match_key",
        )

    combined["has_pitch_tracking"] = combined["play_match_key"].isin(
        pitch_tracking_keys
    )
    combined["has_hit_tracking"] = combined["play_match_key"].isin(
        hit_tracking_keys
    )
    combined["has_any_tracking"] = (
        combined["has_pitch_tracking"] | combined["has_hit_tracking"]
    )
    return combined


def write_parquet(frame, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output_path, index=False, engine="pyarrow")


def build_ball_play_links(balls):
    link_columns = [
        "session_id",
        "play_id",
        "track_id",
        "play_match_key",
        "ball_match_key",
        "trackStartTime",
        "kind",
        "source_file",
    ]
    available_columns = [
        column for column in link_columns if column in balls.columns
    ]

    if not available_columns:
        return pd.DataFrame(columns=link_columns)

    links = balls[available_columns].copy()

    if "play_match_key" in links.columns:
        links = links[links["play_match_key"].notna()]

    return links.drop_duplicates().reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(
        description="Convert TrackMan JSON downloads into Parquet tables."
    )
    parser.add_argument(
        "--input-dir",
        default="trackman_data",
        help="Folder containing plays/ and balls/ JSON downloads.",
    )
    parser.add_argument(
        "--output-dir",
        default="trackman_data/parquet",
        help="Folder where Parquet files should be written.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    plays = endpoint_to_frame(input_dir, "plays")
    balls = endpoint_to_frame(input_dir, "balls")
    ball_play_links = build_ball_play_links(balls)
    combined_trackman_events = build_combined_trackman_events(plays, balls)

    write_parquet(plays, output_dir / "plays.parquet")
    write_parquet(balls, output_dir / "balls.parquet")
    write_parquet(ball_play_links, output_dir / "ball_play_links.parquet")
    write_parquet(
        combined_trackman_events,
        output_dir / "trackman_events_raw.parquet",
    )

    print(f"Wrote {len(plays):,} play rows to {output_dir / 'plays.parquet'}")
    print(f"Wrote {len(balls):,} ball rows to {output_dir / 'balls.parquet'}")
    print(
        "Wrote "
        f"{len(ball_play_links):,} ball/play link rows to "
        f"{output_dir / 'ball_play_links.parquet'}"
    )
    print(
        "Wrote "
        f"{len(combined_trackman_events):,} combined play rows to "
        f"{output_dir / 'trackman_events_raw.parquet'}"
    )


if __name__ == "__main__":
    main()
