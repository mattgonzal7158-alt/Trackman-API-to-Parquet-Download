import argparse
import re
from pathlib import Path

import pandas as pd


TEXT_MISSING_VALUES = {"", "none", "null", "nan", "n/a", "na"}
TRACKING_METADATA_COLUMNS = [
    "session_id",
    "source_endpoint",
    "source_file",
    "play_id",
    "track_id",
    "ball_match_key",
    "track_start_time",
    "kind",
    "kind_normalized",
    "version",
]
DOMAIN_MISSING_TOKENS = {"undefined", "unknown", "nottracked"}
PITCH_TYPE_ALIASES = {
    "changeup": "Changeup",
    "cutter": "Cutter",
    "curveball": "Curveball",
    "fourseam": "Four-Seam",
    "fourseamfastball": "Four-Seam",
    "fastball": "Fastball",
    "gyroslider": "Gyro Slider",
    "knuckleball": "Knuckleball",
    "knucklecurve": "Knuckle Curve",
    "one-seam": "One-Seam",
    "oneseam": "One-Seam",
    "screwball": "Screwball",
    "sinker": "Sinker",
    "slider": "Slider",
    "slurve": "Slurve",
    "splitchange": "Split-Change",
    "splitter": "Splitter",
    "sweeper": "Sweeper",
    "twoseam": "Two-Seam",
    "twoseamfastball": "Two-Seam",
}
PITCH_CALL_ALIASES = {
    "ballcalled": "Ball Called",
    "ballintentional": "Intentional Ball",
    "ballindirt": "Ball In Dirt",
    "foulballfieldable": "Foul Ball Fieldable",
    "foulballnotfieldable": "Foul Ball Not Fieldable",
    "foultip": "Foul Tip",
    "hitbypitch": "Hit By Pitch",
    "inplay": "In Play",
    "strikecalled": "Strike Called",
    "strikeswinging": "Strike Swinging",
    "strikeswingingblocked": "Strike Swinging Blocked",
}
HIT_TYPE_ALIASES = {
    "bunt": "Bunt",
    "flyball": "Fly Ball",
    "groundball": "Ground Ball",
    "linedrive": "Line Drive",
    "popup": "Pop Up",
}
PLAY_RESULT_ALIASES = {
    "double": "Double",
    "error": "Error",
    "fielderschoice": "Fielder's Choice",
    "homerun": "Home Run",
    "out": "Out",
    "reachedonerror": "Reached On Error",
    "sacrifice": "Sacrifice",
    "single": "Single",
    "triple": "Triple",
    "walk": "Walk",
}
HANDEDNESS_ALIASES = {
    "left": "Left",
    "right": "Right",
    "switch": "Switch",
}
BALL_ALIAS_COLUMNS = [
    ("pitch_release_rel_speed", "release_speed_mph"),
    ("pitch_release_spin_rate", "spin_rate_rpm"),
    ("pitch_release_extension", "extension_ft"),
    ("pitch_release_rel_height", "release_height_ft"),
    ("pitch_release_rel_side", "release_side_ft"),
    ("pitch_release_vert_rel_angle", "vertical_release_angle"),
    ("pitch_release_horz_rel_angle", "horizontal_release_angle"),
    ("pitch_movement_horz_break", "horizontal_break"),
    ("pitch_movement_vert_break", "vertical_break"),
    ("pitch_movement_induced_vert_break", "induced_vertical_break"),
    ("pitch_movement_spin_axis", "spin_axis"),
    ("pitch_movement_tilt", "spin_tilt"),
    ("pitch_location_plate_loc_height", "plate_location_height"),
    ("pitch_location_plate_loc_side", "plate_location_side"),
    ("pitch_location_zone_speed", "plate_speed_mph"),
    ("pitch_location_zone_time", "time_to_plate"),
    ("pitch_location_vert_appr_angle", "vertical_approach_angle"),
    ("pitch_location_horz_appr_angle", "horizontal_approach_angle"),
    ("pitch_effective_velo", "effective_velocity_mph"),
    ("pitch_speed_drop", "velocity_drop_mph"),
    ("hit_launch_exit_speed", "exit_speed_mph"),
    ("hit_launch_angle", "launch_angle"),
    ("hit_launch_direction", "spray_direction"),
    ("hit_launch_hit_spin_rate", "hit_spin_rate_rpm"),
    ("hit_launch_hit_spin_axis", "hit_spin_axis"),
    ("hit_landing_flat_distance", "landing_distance"),
    ("hit_landing_flat_bearing", "landing_bearing"),
    ("hit_landing_flat_hang_time", "hang_time"),
    ("hit_last_tracked_distance", "last_tracked_distance"),
    ("hit_max_height", "max_height"),
]


def normalize_token(value):
    text = str(value).strip().lower()
    return re.sub(r"[^0-9a-z]+", "", text)


def humanize_label(value):
    text = str(value).strip().replace("_", " ")
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.title() if text else pd.NA


def canonicalize_series(series, alias_map):
    def convert(value):
        if pd.isna(value):
            return pd.NA

        token = normalize_token(value)
        if not token or token in DOMAIN_MISSING_TOKENS:
            return pd.NA

        if token in alias_map:
            return alias_map[token]

        return humanize_label(value)

    return series.map(convert).astype("string")


def coalesce_columns(frame, columns):
    available = [column for column in columns if column in frame.columns]
    if not available:
        return pd.Series(pd.NA, index=frame.index, dtype="string")

    return frame[available].bfill(axis=1).iloc[:, 0].astype("string")


def derive_source_column(frame, ordered_sources):
    source = pd.Series(pd.NA, index=frame.index, dtype="string")

    for column, label in ordered_sources:
        if column not in frame.columns:
            continue

        mask = source.isna() & frame[column].notna()
        source.loc[mask] = label

    return source


def apply_alias_columns(frame, alias_columns):
    featured = frame.copy()

    for source_column, alias_column in alias_columns:
        if source_column in featured.columns:
            featured[alias_column] = featured[source_column]

    return featured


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

    categorical_mappings = [
        ("pitch_tag_tagged_pitch_type", PITCH_TYPE_ALIASES),
        ("pitch_tag_auto_pitch_type", PITCH_TYPE_ALIASES),
        ("pitch_tag_pitch_call", PITCH_CALL_ALIASES),
        ("hit_tag_tagged_hit_type", HIT_TYPE_ALIASES),
        ("hit_tag_auto_hit_type", HIT_TYPE_ALIASES),
        ("play_result_play_result", PLAY_RESULT_ALIASES),
        ("pitcher_throws", HANDEDNESS_ALIASES),
        ("batter_side", HANDEDNESS_ALIASES),
        ("catcher_throws", HANDEDNESS_ALIASES),
    ]

    for column, alias_map in categorical_mappings:
        if column in featured.columns:
            featured[f"{column}_canonical"] = canonicalize_series(
                featured[column].astype("string"),
                alias_map,
            )

    featured["pitch_type"] = coalesce_columns(
        featured,
        [
            "pitch_tag_tagged_pitch_type_canonical",
            "pitch_tag_auto_pitch_type_canonical",
        ],
    )
    featured["pitch_type_source"] = derive_source_column(
        featured,
        [
            ("pitch_tag_tagged_pitch_type_canonical", "tagged"),
            ("pitch_tag_auto_pitch_type_canonical", "auto"),
        ],
    )
    featured["hit_type"] = coalesce_columns(
        featured,
        [
            "hit_tag_tagged_hit_type_canonical",
            "hit_tag_auto_hit_type_canonical",
        ],
    )
    featured["hit_type_source"] = derive_source_column(
        featured,
        [
            ("hit_tag_tagged_hit_type_canonical", "tagged"),
            ("hit_tag_auto_hit_type_canonical", "auto"),
        ],
    )

    if "play_result_play_result_canonical" in featured.columns:
        featured["play_result"] = featured["play_result_play_result_canonical"]

    if "pitch_tag_pitch_call_canonical" in featured.columns:
        featured["pitch_call"] = featured["pitch_tag_pitch_call_canonical"]

    core_context_columns = [
        column
        for column in [
            "pitcher_id",
            "batter_id",
            "game_state_inning",
            "pitch_call",
        ]
        if column in featured.columns
    ]
    if core_context_columns:
        featured["has_core_context"] = featured[core_context_columns].notna().all(
            axis=1
        )

    return featured


def add_ball_features(balls):
    featured = balls.copy()

    if "kind" in featured.columns:
        kind = featured["kind"].astype("string").str.strip().str.lower()
        featured["kind_normalized"] = kind
        featured["is_pitch_tracking"] = kind.eq("pitch")
        featured["is_hit_tracking"] = kind.eq("hit")

    return apply_alias_columns(featured, BALL_ALIAS_COLUMNS)


def add_event_tracking_features(events):
    prefixed_alias_columns = []

    for source_column, alias_column in BALL_ALIAS_COLUMNS:
        if source_column.startswith("pitch_"):
            prefixed_alias_columns.append(
                (f"pitch_tracking_{source_column}", alias_column)
            )
        elif source_column.startswith("hit_"):
            prefixed_alias_columns.append(
                (f"hit_tracking_{source_column}", alias_column)
            )

    featured = apply_alias_columns(events, prefixed_alias_columns)

    if "pitch_tracking_kind" in featured.columns:
        featured["pitch_tracking_kind_normalized"] = (
            featured["pitch_tracking_kind"].astype("string").str.strip().str.lower()
        )

    if "hit_tracking_kind" in featured.columns:
        featured["hit_tracking_kind_normalized"] = (
            featured["hit_tracking_kind"].astype("string").str.strip().str.lower()
        )

    batted_ball_metric_columns = [
        column
        for column in [
            "exit_speed_mph",
            "launch_angle",
            "spray_direction",
            "landing_distance",
            "landing_bearing",
        ]
        if column in featured.columns
    ]
    if batted_ball_metric_columns:
        featured["has_batted_ball_metrics"] = featured[
            batted_ball_metric_columns
        ].notna().any(axis=1)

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


def clean_trackman_events(events):
    cleaned = clean_common(events)
    cleaned = add_play_features(cleaned)
    cleaned = add_event_tracking_features(cleaned)
    return cleaned


def prepare_tracking_rows(balls, tracking_kind, prefix):
    if "play_match_key" not in balls.columns:
        return pd.DataFrame()

    if "kind_normalized" in balls.columns:
        kind = balls["kind_normalized"]
    elif "kind" in balls.columns:
        kind = balls["kind"].astype("string").str.strip().str.lower()
    else:
        return pd.DataFrame()

    tracking_rows = balls.loc[kind.eq(tracking_kind)].copy()
    rename_map = {
        column: f"{prefix}_{column}"
        for column in TRACKING_METADATA_COLUMNS
        if column in tracking_rows.columns and column != "play_match_key"
    }
    tracking_rows = tracking_rows.rename(columns=rename_map)

    if "play_match_key" in tracking_rows.columns:
        tracking_rows = tracking_rows.drop_duplicates(subset=["play_match_key"])

    return tracking_rows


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


def build_pitch_events_with_tracking(plays, balls):
    pitch_events = plays.copy()

    if "play_match_key" not in pitch_events.columns or "play_match_key" not in balls.columns:
        pitch_events["has_pitch_tracking"] = False
        pitch_events["has_hit_tracking"] = False
        pitch_events["has_any_tracking"] = False
        return add_ball_features(pitch_events)

    pitch_tracking = prepare_tracking_rows(balls, "pitch", "pitch_tracking")
    hit_tracking = prepare_tracking_rows(balls, "hit", "hit_tracking")
    pitch_tracking_keys = set(pitch_tracking["play_match_key"].dropna())
    hit_tracking_keys = set(hit_tracking["play_match_key"].dropna())

    if not pitch_tracking.empty:
        pitch_events = pitch_events.merge(
            pitch_tracking,
            how="left",
            on="play_match_key",
        )

    if not hit_tracking.empty:
        pitch_events = pitch_events.merge(
            hit_tracking,
            how="left",
            on="play_match_key",
        )

    pitch_events["has_pitch_tracking"] = pitch_events["play_match_key"].isin(
        pitch_tracking_keys
    )
    pitch_events["has_hit_tracking"] = pitch_events["play_match_key"].isin(
        hit_tracking_keys
    )
    pitch_events["has_any_tracking"] = (
        pitch_events["has_pitch_tracking"] | pitch_events["has_hit_tracking"]
    )
    pitch_events = add_play_features(pitch_events)
    pitch_events = add_event_tracking_features(pitch_events)
    return pitch_events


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
    combined_events_path = input_dir / "trackman_events_raw.parquet"
    combined_events = (
        pd.read_parquet(combined_events_path)
        if combined_events_path.exists()
        else None
    )

    clean_play_table = clean_plays(plays)
    clean_ball_table = clean_balls(balls)
    clean_link_table = clean_links(links)
    balls_with_play_context = build_balls_with_play_context(
        clean_ball_table,
        clean_play_table,
    )
    if combined_events is not None:
        trackman_events_clean = clean_trackman_events(combined_events)
    else:
        trackman_events_clean = build_pitch_events_with_tracking(
            clean_play_table,
            clean_ball_table,
        )

    write_parquet(clean_play_table, output_dir / "plays_clean.parquet")
    write_parquet(clean_ball_table, output_dir / "balls_clean.parquet")
    write_parquet(clean_link_table, output_dir / "ball_play_links_clean.parquet")
    write_parquet(
        balls_with_play_context,
        output_dir / "balls_with_play_context.parquet",
    )
    write_parquet(
        trackman_events_clean,
        output_dir / "trackman_events_clean.parquet",
    )
    write_parquet(
        trackman_events_clean,
        output_dir / "pitch_events_with_tracking.parquet",
    )

    matched_rows = balls_with_play_context["has_play_context"].sum()
    pitch_tracking_rows = trackman_events_clean["has_pitch_tracking"].sum()
    hit_tracking_rows = trackman_events_clean["has_hit_tracking"].sum()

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
        f"Wrote {len(trackman_events_clean):,} rows to "
        "trackman_events_clean.parquet"
    )
    print(
        f"Wrote {len(trackman_events_clean):,} rows to "
        "pitch_events_with_tracking.parquet"
    )
    print(
        f"{matched_rows:,} ball rows include matched play context "
        "from plays_clean.parquet"
    )
    print(
        f"{pitch_tracking_rows:,} pitch events include pitch tracking and "
        f"{hit_tracking_rows:,} include hit tracking"
    )


if __name__ == "__main__":
    main()
