"""
extract_features.py

Parse .deepscenario XML files, extract initialization-only features,
join collision labels from CSV attribute files, output a flat DataFrame.

"""

import xml.etree.ElementTree as ET
import math
import os
import glob
import pandas as pd
import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

SPEED_THRESHOLD = 0.1
HEADING_ALIGNMENT_THRESHOLD = 0.5

OUTPUT_COLS = [
    "scenario_id", "strategy", "reward_function", "road_id",
    "is_raining", "is_night",
    "ego_speed", "is_ego_stationary",
    "ego_to_nearest_npc_dist", "closing_velocity", "heading_convergence", "nearest_npc_speed",
    "agent_count", "npc_vehicle_count",
    "pedestrian_present", "pedestrian_count",
    "static_obstacle_present", "static_obstacle_count",
    "max_closing_velocity", "mean_npc_distance",
    "collision", "collision_type",
]


def setup_logging(log_path: str = "extraction.log"):
    """Configure file + console logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="w"),
            logging.StreamHandler(),
        ],
    )


def parse_metadata_from_path(filepath: str) -> dict:
    """Extract strategy, reward_function, road_id, weather, and scenario_id from file path.

    Road and weather are only encoded in directory/file names, not in the XML.

    Returns:
        dict with keys: strategy, reward_function, road_id, is_raining, is_night, scenario_id
    """
    parts = Path(filepath).parts
    metadata = {}

    for part in parts:
        if "strategy" in part:
            metadata["strategy"] = part.replace("-strategy", "")
            break

    for part in parts:
        if part.startswith("reward-"):
            metadata["reward_function"] = part.replace("reward-", "")
            break

    # Handles both directory names ("road1-rain_day-scenarios")
    # and CSV filenames ("road1-rain_day-scenario-attributes.csv")
    for part in parts:
        if not part.startswith("road"):
            continue
        if "scenarios" in part:
            stripped = part.replace("-scenarios", "")
        elif "scenario-attributes" in part:
            stripped = part.split("-scenario-attributes")[0]
        else:
            continue
        metadata["road_id"] = stripped[:5]
        weather_str = stripped[6:]
        metadata["is_raining"] = "rain" in weather_str
        metadata["is_night"] = "night" in weather_str
        break

    metadata["scenario_id"] = Path(filepath).stem

    return metadata


def categorize_heading_convergence(
    ego_vx: float,
    ego_vz: float,
    npc_vx: float,
    npc_vz: float,
    ego_speed_xz: float,
    npc_speed_xz: float,
) -> int:
    """Return a categorical planar heading relation.

    Values:
        1  -> broadly same direction
        0  -> crossing / perpendicular / low-motion case
       -1  -> broadly opposing direction
    """ 
    if ego_speed_xz <= SPEED_THRESHOLD or npc_speed_xz <= SPEED_THRESHOLD:
        return 0

    heading_dot = (ego_vx * npc_vx + ego_vz * npc_vz) / (ego_speed_xz * npc_speed_xz)
    if heading_dot >= HEADING_ALIGNMENT_THRESHOLD:
        return 1
    if heading_dot <= -HEADING_ALIGNMENT_THRESHOLD:
        return -1
    return 0


def parse_single_xml(filepath: str) -> dict | None:
    """Parse one .deepscenario XML and return initialization features.

    Only reads the <Initialization> block (t=0 state). The <Story>/<WayPoint>
    blocks contain runtime data and would constitute leakage.

    Returns:
        dict of features, or None on parse failure.
    """
    try:
        tree = ET.parse(filepath)
        root = tree.getroot()
    except ET.ParseError as e:
        logger.warning(f"XML parse error: {filepath}: {e}")
        return None

    entities = root.findall(".//ScenarioObject")
    if not entities:
        return None

    npc_count = 0
    pedestrian_count = 0

    for entity in entities:
        param = entity.find("ObjectParameter")
        if param is None:
            continue
        obj_type = param.get("ObjectType", "")
        if obj_type == "NPC":
            npc_count += 1
        elif obj_type == "Pedestrian":
            pedestrian_count += 1

    ego_init = root.find('.//ObjectInitialization[@objectRef="Ego0"]')
    if ego_init is None:
        return None

    ego_pos = ego_init.find("ObjectInitialPosition")
    ego_vel = ego_init.find("ObjectInitialVelocity")
    if ego_pos is None or ego_vel is None:
        return None

    ego_x = float(ego_pos.get("positionX"))
    ego_z = float(ego_pos.get("positionZ"))

    ego_vx = float(ego_vel.get("velocityX"))
    ego_vz = float(ego_vel.get("velocityZ"))
    ego_speed = math.sqrt(ego_vx**2 + ego_vz**2)
    ego_speed_xz = math.sqrt(ego_vx**2 + ego_vz**2)

    # XZ plane = road plane for this capstone's initialization features.
    npc_features = []
    static_count = 0

    for init_block in root.findall(".//ObjectInitialization"):
        ref = init_block.get("objectRef")
        if ref == "Ego0":
            continue

        npc_pos = init_block.find("ObjectInitialPosition")
        npc_vel = init_block.find("ObjectInitialVelocity")
        if npc_pos is None or npc_vel is None:
            continue

        npc_x = float(npc_pos.get("positionX"))
        npc_z = float(npc_pos.get("positionZ"))
        npc_vx = float(npc_vel.get("velocityX"))
        npc_vz = float(npc_vel.get("velocityZ"))
        npc_speed_xz = math.sqrt(npc_vx**2 + npc_vz**2)

        dx = npc_x - ego_x
        dz = npc_z - ego_z
        dist = math.sqrt(dx**2 + dz**2)

        # Closing velocity: dot(relative_vel, unit_vector_ego_to_npc)
        # Positive = gap closing, negative = diverging
        if dist > 1e-6:
            ux, uz = dx / dist, dz / dist
            closing_vel = (ego_vx - npc_vx) * ux + (ego_vz - npc_vz) * uz
        else:
            closing_vel = 0.0

        heading_relation = categorize_heading_convergence(
            ego_vx,
            ego_vz,
            npc_vx,
            npc_vz,
            ego_speed_xz,
            npc_speed_xz,
        )

        if npc_speed_xz < SPEED_THRESHOLD:
            static_count += 1

        npc_features.append({
            "distance": dist,
            "closing_velocity": closing_vel,
            "heading_convergence": heading_relation,
            "npc_speed": npc_speed_xz,
        })

    if not npc_features:
        return None

    agent_count = len(npc_features)
    nearest = min(npc_features, key=lambda f: f["distance"])

    return {
        "ego_speed": ego_speed,
        "is_ego_stationary": ego_speed < SPEED_THRESHOLD,
        "ego_to_nearest_npc_dist": nearest["distance"],
        "closing_velocity": nearest["closing_velocity"],
        "heading_convergence": nearest["heading_convergence"],
        "nearest_npc_speed": nearest["npc_speed"],
        "agent_count": agent_count,
        "npc_vehicle_count": npc_count,
        "pedestrian_present": pedestrian_count > 0,
        "pedestrian_count": pedestrian_count,
        "static_obstacle_present": static_count > 0,
        "static_obstacle_count": static_count,
        "max_closing_velocity": max(f["closing_velocity"] for f in npc_features),
        "mean_npc_distance": sum(f["distance"] for f in npc_features) / agent_count,
    }


def load_labels(data_dir: str) -> pd.DataFrame:
    """Load collision labels from all CSV attribute files under data_dir.

    The raw CSVs contain one row per execution of a given scenario, so a single
    ScenarioID can appear many times. For feature joining we only want a single
    label per scenario. Here we aggregate executions per ScenarioID:

    - collision: True if any execution collided
    - collision_type: first non-null collision type among colliding executions,
      otherwise the first non-null type if present

    Returns:
        DataFrame with columns: csv_scenario_id, collision, collision_type,
        strategy, reward_function, road_id, is_raining, is_night
    """
    csv_files = glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)
    logger.info(f"Found {len(csv_files)} CSV files")

    all_labels = []
    for csv_path in csv_files:
        df = pd.read_csv(csv_path)

        required = {"ScenarioID", "Attribute[COL]", "Attribute[COLT]"}
        if not required.issubset(df.columns):
            raise ValueError(f"CSV missing columns: {csv_path}, found: {df.columns.tolist()}")

        meta = parse_metadata_from_path(csv_path)

        for _, row in df.iterrows():
            all_labels.append({
                "csv_scenario_id": str(row["ScenarioID"]),
                "collision": bool(row["Attribute[COL]"]),
                "collision_type": row["Attribute[COLT]"],
                "strategy": meta.get("strategy"),
                "reward_function": meta.get("reward_function"),
                "road_id": meta.get("road_id"),
                "is_raining": meta.get("is_raining"),
                "is_night": meta.get("is_night"),
            })

    labels_df = pd.DataFrame(all_labels)
    logger.info(f"Loaded {len(labels_df)} raw label rows from {len(csv_files)} CSVs")

    def _agg_collision(s: pd.Series) -> bool:
        return bool(s.any())

    def _agg_collision_type(s: pd.Series):
        non_null = s.dropna()
        return non_null.iloc[0] if not non_null.empty else None

    grouped = (
        labels_df
        .groupby(
            ["csv_scenario_id", "strategy", "reward_function", "road_id", "is_raining", "is_night"],
            as_index=False,
        )
        .agg(
            {
                "collision": _agg_collision,
                "collision_type": _agg_collision_type,
            }
        )
    )

    logger.info(f"Aggregated to {len(grouped)} scenario label rows")
    return grouped


def extract_all_features(data_dir: str) -> pd.DataFrame:
    """Parse all .deepscenario XML files and return features DataFrame."""
    xml_files = glob.glob(os.path.join(data_dir, "**", "*.deepscenario"), recursive=True)
    logger.info(f"Found {len(xml_files)} XML files")

    records = []
    parse_failures = 0

    for i, xml_path in enumerate(xml_files):
        if (i + 1) % 5000 == 0:
            logger.info(f"  {i + 1} / {len(xml_files)}")

        metadata = parse_metadata_from_path(xml_path)
        features = parse_single_xml(xml_path)

        if features is None:
            parse_failures += 1
            continue

        records.append({**metadata, **features})

    logger.info(f"Parsed {len(records)} ok, {parse_failures} failed")
    return pd.DataFrame(records)


def join_labels(features_df: pd.DataFrame, data_dir: str) -> pd.DataFrame:
    """Join collision labels to features.

    Each scenario is identified by:
        scenario_id + strategy + reward_function + road_id + is_raining + is_night

    Using only a subset of these fields would create many-to-one joins and
    artificially inflate the apparent match rate.
    """
    labels_df = load_labels(data_dir)

    merged = features_df.merge(
        labels_df,
        left_on=[
            "scenario_id",
            "strategy",
            "reward_function",
            "road_id",
            "is_raining",
            "is_night",
        ],
        right_on=[
            "csv_scenario_id",
            "strategy",
            "reward_function",
            "road_id",
            "is_raining",
            "is_night",
        ],
        how="left",
        suffixes=("", "_label"),
    )

    matched = merged["collision"].notna().sum()
    logger.info(f"Join: {matched}/{len(features_df)} matched ({matched/len(features_df)*100:.1f}%)")

    merged["collision"] = merged["collision"].map(
        {True: True, False: False, "True": True, "False": False}
    )

    return merged[[c for c in OUTPUT_COLS if c in merged.columns]]


def run_pipeline(data_dir: str, output_path: str = "features.csv") -> pd.DataFrame:
    """Full pipeline: parse XMLs, join labels, export CSV. Returns final DataFrame."""
    features_df = extract_all_features(data_dir)
    final_df = join_labels(features_df, data_dir)

    final_df.to_csv(output_path, index=False)
    logger.info(f"Saved {len(final_df)} rows to {output_path}")

    if final_df["collision"].notna().any():
        n_col = int(final_df["collision"].sum())
        n_total = int(final_df["collision"].notna().sum())
        logger.info(f"Collisions: {n_col}/{n_total} ({n_col/n_total*100:.1f}%)")

    return final_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output", type=str, default="features.csv")
    args = parser.parse_args()

    log_dir = os.path.dirname(args.output)
    setup_logging(os.path.join(log_dir, "extraction.log") if log_dir else "extraction.log")
    run_pipeline(args.data_dir, args.output)


if __name__ == "__main__":
    main()
