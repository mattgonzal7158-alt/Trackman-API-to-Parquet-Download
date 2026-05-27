import argparse
import re
from pathlib import Path

import pandas as pd


TEXT_MISSING_VALUES = {"", "none", "null", "nan", "n/a", "na"}


def to_snake_case(column_name):
    name = str(column_name)
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    name = re.sub(r"[^0-9a-zA-Z]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_").lower()
    return name or "value"


def unique_column_names(columns):
    seen = {}
    unique = []

    for column in columns:
        count = seen.get(column, 0)
        seen[column] = count + 1

        if count:
            unique.append(f"{column}_{count + 1}")
        else:
            unique.append(column)

    return unique


def normalize_column_names(frame):
    renamed = frame.copy()
    renamed.columns = unique_column_names(
        [to_snake_case(column) for column in renamed.columns]
    )
    return renamed


def normalize_text_columns(frame):
    normalized = frame.copy()

    for column in normalized.columns:
        series = normalized[column]
        non_null = series.dropna()

        if non_null.empty:
            continue

        if not non_null.map(lambda value: isinstance(value, str)).all():
            continue

        cleaned = series.str.strip()
        missing_mask = cleaned.str.lower().isin(TEXT_MISSING_VALUES)
        normalized[column] = cleaned.mask(missing_mask, pd.NA)

    return normalized


def parse_datetime_columns(frame):
    parsed = frame.copy()

    for column in parsed.columns:
        if column in {"utc_date_time", "track_start_time"}:
            parsed[column] = pd.to_datetime(
                parsed[column],
                errors="coerce",
                utc=True,
            )
        elif column == "local_date_time":
            parsed[column] = pd.to_datetime(
                parsed[column],
                errors="coerce",
            )

    return parsed


def coerce_nullable_integer_columns(frame):
    coerced = frame.copy()
    integer_columns = [
        "tagger_behavior_pitch_no",
        "tagger_behavior_p_aofinning",
        "tagger_behavior_pitchof_p_a",
        "game_state_inning",
        "game_state_outs",
        "game_state_balls",
        "game_state_strikes",
        "play_result_outs_on_play",
        "play_result_runs_scored",
    ]

    for column in integer_columns:
        if column not in coerced.columns:
            continue

        numeric = pd.to_numeric(coerced[column], errors="coerce")
        coerced[column] = numeric.round().astype("Int64")

    return coerced


def add_play_features(plays):
    featured = plays.copy()

    if "play_result_play_result" in featured.columns:
        featured["play_result_normalized"] = (
            featured["play_result_play_result"]
            .astype("string")
            .str.strip()
            .str.lower()
        )

    if "pitch_tag_pitch_call" in featured.columns:
        featured["pitch_call_normalized"] = (
            featured["pitch_tag_pitch_call"]
            .astype("string")
            .str.strip()
            .str.lower()
        )

    if "pitch_tag_tagged_pitch_type" in featured.columns:
        featured["tagged_pitch_type_normalized"] = (
            featured["pitch_tag_tagged_pitch_type"]
            .astype("string")
            .str.strip()
            .str.lower()
        )

    return featured


def add_ball_features(balls):
    featured = balls.copy()

    if "kind" in featured.columns:
        kind = featured["kind"].astype("string").str.strip().str.lower()
        featured["kind_normalized"] = kind
        featured["is_pitch_tracking"] = kind.eq("pitch")
        featured["is_hit_tracking"] = kind.eq("hit")

    if "pitch_release_rel_speed" in featured.columns:
        featured["release_speed_mph"] = featured["pitch_release_rel_speed"]

    if "pitch_movement_induced_vert_break" in featured.columns:
        featured["induced_vertical_break"] = (
            featured["pitch_movement_induced_vert_break"]
        )

    if "pitch_location_plate_loc_height" in featured.columns:
        featured["plate_location_height"] = (
            featured["pitch_location_plate_loc_height"]
        )

    if "pitch_location_plate_loc_side" in featured.columns:
        featured["plate_location_side"] = (
            featured["pitch_location_plate_loc_side"]
        )

    if "hit_launch_exit_speed" in featured.columns:
        featured["exit_speed_mph"] = featured["hit_launch_exit_speed"]

    if "hit_launch_angle" in featured.columns:
        featured["launch_angle"] = featured["hit_launch_angle"]

    return featured


def drop_duplicate_raw_id_columns(frame):
    cleaned = frame.copy()
    duplicate_columns = [
        ("play_id_2", "play_id"),
        ("track_id_2", "track_id"),
    ]

    for duplicate_column, canonical_column in duplicate_columns:
        if (
            duplicate_column not in cleaned.columns
            or canonical_column not in cleaned.columns
        ):
            continue

        duplicate = cleaned[duplicate_column].astype("string")
        canonical = cleaned[canonical_column].astype("string")
        same_or_missing = duplicate.isna() | canonical.isna() | duplicate.eq(canonical)

        if same_or_missing.all():
            cleaned = cleaned.drop(columns=[duplicate_column])

    return cleaned


def clean_common(frame):
    cleaned = normalize_column_names(frame)
    cleaned = normalize_text_columns(cleaned)
    cleaned = parse_datetime_columns(cleaned)
    cleaned = coerce_nullable_integer_columns(cleaned)
    cleaned = drop_duplicate_raw_id_columns(cleaned)
    return cleaned


def clean_plays(plays):
    return add_play_features(clean_common(plays))


def clean_balls(balls):
    return add_ball_features(clean_common(balls))


def clean_links(links):
    return clean_common(links)


def build_balls_with_play_context(balls, plays):
    play_context_columns = [
        "play_match_key",
        "utc_date_time",
        "local_date_time",
        "pitch_uid",
        "pitcher_name",
        "pitcher_id",
        "pitcher_throws",
        "pitcher_team",
        "batter_name",
        "batter_id",
        "batter_side",
        "batter_team",
        "catcher_name",
        "catcher_id",
        "catcher_team",
        "game_state_inning",
        "game_state_top_bottom",
        "game_state_outs",
        "game_state_balls",
        "game_state_strikes",
        "pitch_tag_tagged_pitch_type",
        "pitch_tag_pitch_call",
        "pitch_tag_auto_pitch_type",
        "hit_tag_tagged_hit_type",
        "hit_tag_auto_hit_type",
        "play_result_play_result",
        "play_result_outs_on_play",
        "play_result_runs_scored",
        "play_result_normalized",
        "pitch_call_normalized",
        "tagged_pitch_type_normalized",
    ]
    available_play_columns = [
        column for column in play_context_columns if column in plays.columns
    ]

    if "play_match_key" not in balls.columns or "play_match_key" not in plays.columns:
        return balls.copy()

    play_context = plays[available_play_columns].drop_duplicates(
        subset=["play_match_key"]
    )
    play_context_keys = set(play_context["play_match_key"].dropna())

    joined = balls.merge(
        play_context,
        how="left",
        on="play_match_key",
        suffixes=("", "_play"),
    )
    joined["has_play_context"] = joined["play_match_key"].isin(play_context_keys)
    return joined


def write_parquet(frame, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output_path, index=False, engine="pyarrow")


def main():
    parser = argparse.ArgumentParser(
        description="Clean and normalize TrackMan raw Parquet tables."
    )
    parser.add_argument(
        "--input-dir",
        default="trackman_data/parquet",
        help="Folder containing raw Parquet files.",
    )
    parser.add_argument(
        "--output-dir",
        default="trackman_data/parquet_clean",
        help="Folder where cleaned Parquet files should be written.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    plays = pd.read_parquet(input_dir / "plays.parquet")
    balls = pd.read_parquet(input_dir / "balls.parquet")
    links = pd.read_parquet(input_dir / "ball_play_links.parquet")

    clean_play_table = clean_plays(plays)
    clean_ball_table = clean_balls(balls)
    clean_link_table = clean_links(links)
    balls_with_play_context = build_balls_with_play_context(
        clean_ball_table,
        clean_play_table,
    )

    write_parquet(clean_play_table, output_dir / "plays_clean.parquet")
    write_parquet(clean_ball_table, output_dir / "balls_clean.parquet")
    write_parquet(clean_link_table, output_dir / "ball_play_links_clean.parquet")
    write_parquet(
        balls_with_play_context,
        output_dir / "balls_with_play_context.parquet",
    )

    matched_rows = balls_with_play_context["has_play_context"].sum()

    print(f"Wrote {len(clean_play_table):,} rows to plays_clean.parquet")
    print(f"Wrote {len(clean_ball_table):,} rows to balls_clean.parquet")
    print(
        f"Wrote {len(clean_link_table):,} rows to "
        "ball_play_links_clean.parquet"
    )
    print(
        f"Wrote {len(balls_with_play_context):,} rows to "
        "balls_with_play_context.parquet"
    )
    print(
        f"{matched_rows:,} ball rows include matched play context "
        "from plays_clean.parquet"
    )


if __name__ == "__main__":
    main()
