"""
Rebuild the missing community_agents_all.json.

The original file in the authors' environment was an export of U.S. Census ACS
"place" (incorporated city + CDP) records. It is not included in the portable
export, but `realistic_engine_v3.py:build_agents()` only reads three fields
from each record:

  * name       — arbitrary label (displayed in a few UI strings)
  * region     — one of {"northeast", "midwest", "south", "west"}
  * population — numeric, used for population-weighted aggregates

Every behavioural parameter (risk_tolerance, momentum_sensitivity, etc.) is
*resampled* inside the engine from a Beta distribution; the source file is
purely a demographic skeleton. That makes it safe to regenerate the file
synthetically as long as:

  1. State -> region mapping matches the U.S. Census Bureau divisions
     (and matches the representative_agents_500.json already in the export).
  2. Each state gets a plausible number of towns proportional to its true
     population, drawn from a realistic Zipf-like size distribution.
  3. There are at least 5000 records (the engine samples 5000 without
     replacement).

The generator is fully seeded and produces byte-identical output on each run.
"""

import json
import math
import os
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.abspath(os.path.join(HERE, "..", "data", "community_agents_all.json"))

# Seed for full reproducibility.
SEED = 42

# ── Census Bureau state -> region mapping ─────────────────────────────────
# Identical to the taxonomy in representative_agents_500.json.
STATE_REGION: Dict[str, str] = {
    "Alabama": "south", "Alaska": "west", "Arizona": "west", "Arkansas": "south",
    "California": "west", "Colorado": "west", "Connecticut": "northeast",
    "Delaware": "south", "District of Columbia": "south", "Florida": "south",
    "Georgia": "south", "Hawaii": "west", "Idaho": "west", "Illinois": "midwest",
    "Indiana": "midwest", "Iowa": "midwest", "Kansas": "midwest", "Kentucky": "south",
    "Louisiana": "south", "Maine": "northeast", "Maryland": "south",
    "Massachusetts": "northeast", "Michigan": "midwest", "Minnesota": "midwest",
    "Mississippi": "south", "Missouri": "midwest", "Montana": "west",
    "Nebraska": "midwest", "Nevada": "west", "New Hampshire": "northeast",
    "New Jersey": "northeast", "New Mexico": "west", "New York": "northeast",
    "North Carolina": "south", "North Dakota": "midwest", "Ohio": "midwest",
    "Oklahoma": "south", "Oregon": "west", "Pennsylvania": "northeast",
    "Rhode Island": "northeast", "South Carolina": "south", "South Dakota": "midwest",
    "Tennessee": "south", "Texas": "south", "Utah": "west", "Vermont": "northeast",
    "Virginia": "south", "Washington": "west", "West Virginia": "south",
    "Wisconsin": "midwest", "Wyoming": "west",
}

# U.S. Census Bureau 2020 resident population by state (thousands).
# Used to distribute the synthetic town count proportionally.
STATE_POPULATION_K: Dict[str, int] = {
    "Alabama": 5024, "Alaska": 733, "Arizona": 7151, "Arkansas": 3011,
    "California": 39538, "Colorado": 5773, "Connecticut": 3605, "Delaware": 989,
    "District of Columbia": 689, "Florida": 21538, "Georgia": 10711, "Hawaii": 1455,
    "Idaho": 1839, "Illinois": 12812, "Indiana": 6785, "Iowa": 3190,
    "Kansas": 2937, "Kentucky": 4505, "Louisiana": 4657, "Maine": 1362,
    "Maryland": 6177, "Massachusetts": 7029, "Michigan": 10077, "Minnesota": 5706,
    "Mississippi": 2961, "Missouri": 6154, "Montana": 1084, "Nebraska": 1961,
    "Nevada": 3104, "New Hampshire": 1377, "New Jersey": 9288, "New Mexico": 2117,
    "New York": 20201, "North Carolina": 10439, "North Dakota": 779, "Ohio": 11799,
    "Oklahoma": 3959, "Oregon": 4237, "Pennsylvania": 13002, "Rhode Island": 1097,
    "South Carolina": 5118, "South Dakota": 886, "Tennessee": 6910, "Texas": 29145,
    "Utah": 3271, "Vermont": 643, "Virginia": 8631, "Washington": 7705,
    "West Virginia": 1793, "Wisconsin": 5893, "Wyoming": 577,
}

# Plausible U.S. place-name stems (any of these prefixes paired with any
# suffix produces a recognizable American town label). No claim of real
# geography — these are synthetic records.
NAME_STEMS: List[str] = [
    "Oak", "Maple", "Cedar", "Pine", "Willow", "Birch", "Elm", "Aspen",
    "Lake", "River", "Spring", "Summit", "Ridge", "Valley", "Hill", "Meadow",
    "Brook", "Creek", "Harbor", "Bay", "Point", "Fort", "Mount", "Cliff",
    "Prairie", "Plains", "Grove", "Forest", "Orchard", "Stone", "Iron", "Silver",
    "Gold", "Crystal", "Glen", "Falls", "Rapids", "Shore", "Park", "Heights",
    "Green", "Pleasant", "Fair", "New", "Old", "North", "South", "East",
    "West", "Cherry", "Rose", "Sun", "Deer", "Eagle", "Fox", "Wolf",
    "Bear", "Raven", "Red", "Blue", "White", "Black", "Grand", "Union",
    "Franklin", "Madison", "Jefferson", "Jackson", "Lincoln", "Washington",
    "Roosevelt", "Kennedy", "Clay", "Webster", "Monroe", "Tyler",
]

NAME_SUFFIXES: List[str] = [
    "ville", "burg", "ton", "field", "port", "ford", "wood", "dale",
    " City", " Creek", " Springs", " Heights", " Valley", " Grove",
    " Ridge", " Park", " Point", " Harbor", " Falls", " Landing",
    "", "",  # blank twice to weight bare stems slightly higher
]

PLACE_KIND_SUFFIX: List[str] = [
    " city", " town", " CDP", " village", " borough",
]


def _generate_town_populations(
    n_towns: int,
    target_total: float,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Draw town populations whose shape is Zipf-like and whose sum equals
    the target state population.

    Real U.S. incorporated places follow roughly Pop ~ rank^(-1.1). We
    produce unit-less weights of that shape (plus a small lognormal jitter),
    then rescale them so the towns in this state sum to `target_total`. A
    small constant floor (200 people) keeps the long tail from vanishing.
    """
    if n_towns <= 0:
        return np.array([], dtype=float)
    ranks = np.arange(1, n_towns + 1, dtype=float)
    shape = 1.0 / np.power(ranks, 1.1)
    jitter = rng.lognormal(mean=0.0, sigma=0.35, size=n_towns)
    weights = shape * jitter
    # Scale so the state's towns sum to its real population.
    pops = weights * (target_total / weights.sum())
    pops = np.maximum(pops, 200.0)
    # Re-normalize after the floor so the total is still correct.
    pops = pops * (target_total / pops.sum())
    return pops


def _mint_unique_name(rng: np.random.RandomState, used: set) -> str:
    """Return a synthetic place-name stem that has not been used yet."""
    for _ in range(25):
        stem = NAME_STEMS[rng.randint(len(NAME_STEMS))]
        suffix = NAME_SUFFIXES[rng.randint(len(NAME_SUFFIXES))]
        name = f"{stem}{suffix}"
        if name not in used:
            used.add(name)
            return name
    # Fall back to numeric disambiguation if we run out of combinations.
    i = 0
    while True:
        i += 1
        name = f"Township {i}"
        if name not in used:
            used.add(name)
            return name


def build_community_agents(total_records: int = 10_000) -> List[Dict]:
    rng = np.random.RandomState(SEED)

    # Allocate towns per state proportional to state population, with a
    # minimum of 8 per state so every state is represented (needed so the
    # engine can emit state_stats for all 50 + DC).
    total_state_pop = sum(STATE_POPULATION_K.values())
    min_per_state = 8
    raw_counts = {
        state: max(min_per_state,
                   int(round(total_records * pop / total_state_pop)))
        for state, pop in STATE_POPULATION_K.items()
    }
    # Normalize so counts sum exactly to total_records.
    drift = total_records - sum(raw_counts.values())
    # Push drift into the largest states (or shave from them if negative).
    if drift != 0:
        ordered_states = sorted(STATE_POPULATION_K, key=STATE_POPULATION_K.get, reverse=True)
        i = 0
        step = 1 if drift > 0 else -1
        while drift != 0:
            st = ordered_states[i % len(ordered_states)]
            if step < 0 and raw_counts[st] <= min_per_state:
                i += 1
                continue
            raw_counts[st] += step
            drift -= step
            i += 1

    records: List[Dict] = []
    used_names: set = set()
    for state, n in sorted(raw_counts.items()):
        region = STATE_REGION[state]
        # True 2020 Census population in absolute units (not thousands).
        target_total = STATE_POPULATION_K[state] * 1_000.0
        pops = _generate_town_populations(n, target_total, rng)
        for pop in pops:
            stem = _mint_unique_name(rng, used_names)
            place_kind = PLACE_KIND_SUFFIX[rng.randint(len(PLACE_KIND_SUFFIX))]
            # e.g. "Maple Grove city, Ohio"
            label = f"{stem}{place_kind}, {state}"
            records.append({
                "name": label,
                "state": state,
                "region": region,
                "population": int(round(float(pop))),
            })

    rng.shuffle(records)
    return records


def main() -> None:
    records = build_community_agents(total_records=10_000)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f)

    total_pop = sum(r["population"] for r in records)
    region_counts: Dict[str, int] = {}
    region_pop: Dict[str, int] = {}
    for r in records:
        region_counts[r["region"]] = region_counts.get(r["region"], 0) + 1
        region_pop[r["region"]] = region_pop.get(r["region"], 0) + r["population"]

    print(f"Wrote {len(records):,} community agents to {OUT_PATH}")
    print(f"Total synthetic population: {total_pop:,}")
    print("Region breakdown:")
    for region in sorted(region_counts):
        n = region_counts[region]
        p = region_pop[region]
        print(f"  {region:>9}: {n:>5,} towns, pop {p:>12,}")
    print("Smallest 3 towns:", sorted(r["population"] for r in records)[:3])
    print("Largest 3 towns: ", sorted(r["population"] for r in records)[-3:])


if __name__ == "__main__":
    main()
