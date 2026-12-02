import re

import numpy as np
import pandas as pd

TARGET = "selling_price"
RAW_FEATURES = [
    "name",
    "year",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "mileage",
    "engine",
    "max_power",
    "torque",
    "seats",
]
NUMERIC = [
    "year",
    "km_driven",
    "mileage",
    "engine",
    "max_power",
    "torque",
    "max_torque_rpm",
    "seats",
]
CATEGORICAL = ["name", "fuel", "seller_type", "transmission", "owner", "seats"]
EXTRA_NUMERIC = [
    "year_squared",
    "power_squared",
    "bhp_per_liter",
    "log_km",
    "third_owner_or_more",
    "official_first_or_second",
]
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"


def parse_torque(value):
    """Return peak torque in N·m and the upper rpm of its plateau."""
    if pd.isna(value):
        return np.nan, np.nan
    value = str(value).lower().replace(",", "").replace("−", "-")
    moment = re.match(rf"\s*({NUMBER})", value)
    if moment is None:
        return np.nan, np.nan

    torque = float(moment[1])
    remainder = value[moment.end() :]
    primary_unit = re.match(r"\s*(nm|kgm)\b", remainder)
    uses_kgm = primary_unit[1] == "kgm" if primary_unit else "kgm" in remainder
    if uses_kgm:
        # A few labelled values would exceed 980 N·m after conversion.
        # Their units are ambiguous, so let the training median fill them.
        torque = torque * 9.80665 if torque < 100 else np.nan

    rpm_match = re.search(
        r"(?:@|\bat\b|/)\s*(\d+)(?:\s*[-–~]\s*(\d+))?",
        remainder,
    )
    rpm = float(rpm_match[2] or rpm_match[1]) if rpm_match else np.nan
    if rpm > 12_000:
        rpm = np.nan
    return torque, rpm


def parse_cars(frame):
    frame = frame.copy()
    for column in ("mileage", "engine", "max_power"):
        numeric = (
            frame[column].astype("string").str.extract(rf"^\s*({NUMBER})", expand=False)
        )
        frame[column] = pd.to_numeric(numeric, errors="coerce").astype(float)

    torque = pd.DataFrame(
        frame["torque"].map(parse_torque).tolist(),
        index=frame.index,
        columns=["torque", "max_torque_rpm"],
        dtype=float,
    )
    frame = frame.assign(**torque)
    for column in ("year", "km_driven", "seats"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    return frame.replace([np.inf, -np.inf], np.nan)


def make_model_features(frame, variant="numeric"):
    features = parse_cars(frame.loc[:, RAW_FEATURES])
    if variant == "numeric":
        return features[NUMERIC]

    name = features["name"].astype("string").str.strip().str.lower()
    features["name"] = name.str.split().str[0].astype(object)
    land_rover = name.str.startswith("land rover ", na=False)
    features.loc[land_rover, "name"] = "land rover"
    features[CATEGORICAL] = features[CATEGORICAL].replace({pd.NA: np.nan})
    if variant == "brand":
        return features

    features["year_squared"] = (features["year"] - 2000) ** 2
    features["power_squared"] = features["max_power"] ** 2
    features["bhp_per_liter"] = (
        1000 * features["max_power"] / features["engine"].where(features["engine"] > 0)
    )
    features["log_km"] = np.log1p(
        features["km_driven"].where(features["km_driven"] >= 0)
    )
    owner = features["owner"]
    features["third_owner_or_more"] = owner.isin(
        ["Third Owner", "Fourth & Above Owner"]
    ).astype(float)
    features["official_first_or_second"] = (
        owner.isin(["First Owner", "Second Owner"])
        & features["seller_type"].eq("Trustmark Dealer")
    ).astype(float)
    if variant == "nameplate":
        features["nameplate"] = name.str.split().str[:2].str.join(" ").astype(object)
        # Land Rover is one brand, and its model begins with the next token.
        features.loc[land_rover, "nameplate"] = (
            name[land_rover].str.split().str[:3].str.join(" ")
        )
        features["nameplate"] = features["nameplate"].replace({pd.NA: np.nan})
    return features
