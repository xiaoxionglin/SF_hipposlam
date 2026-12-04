"""Evaluation-only geometry and loop labels for a recorded sensory panel.

Near-wall labels denote measured geometric proximity, not a native collision
flag. Loop labels denote revisiting a quantized physical pose after a distinct
route; they do not certify exact state aliasing or identical sensory views.
Neither poses nor these labels enter model inputs or learning objectives.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re

import numpy as np

from hpc_runs.intrmotiv_study.geometry import entity_record
from .ca3_action_prediction import file_sha256


def legacy_map3_geometry(lua_path):
    text = Path(lua_path).read_text()
    start = text.index("local TEXT_MAP = {")
    stop = text.index("local GOAL =", start)
    layers = [x.strip("\n") for x in re.findall(r"\[\[(.*?)\]\]", text[start:stop], re.S)]
    # Bind this adapter to the active fixed-map selection, not an arbitrary
    # historical architecture snapshot or the first literal in the source.
    choices = re.findall(r"^\s*rand_num\s*=\s*(\d+)\s*(?:--[^\n]*)?$", text, re.M)
    if len(layers) != 3 or choices != ["3"]:
        raise ValueError("Legacy level no longer selects exactly the third archived map")
    record = entity_record(layers[2].replace("G", " "), map_seed=1, wall_removal_probability=0)
    record.update(lua_source_sha256=file_sha256(lua_path), selected_map=3,
                  pickup_scope="zero-reward goal is floor for wall-clearance analysis")
    return record


def wall_clearance(xy, geometry):
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Finite xy positions required")
    grid = np.asarray([list(row) for row in geometry["entity_layer"].splitlines()])
    cell = float(geometry["cell_size"])
    columns = np.floor(xy[:, 0] / cell).astype(int)
    rows = len(grid) - 1 - np.floor(xy[:, 1] / cell).astype(int)
    inside = (rows >= 0) & (rows < grid.shape[0]) & (columns >= 0) & (columns < grid.shape[1])
    if not inside.all() or (grid[rows, columns] == "*").any():
        raise ValueError("Recorded player centers disagree with archived accessible geometry")
    walls = np.argwhere(grid == "*")
    left = walls[:, 1] * cell
    bottom = (len(grid) - 1 - walls[:, 0]) * cell
    dx = np.maximum(np.maximum(left[None] - xy[:, 0, None], 0), xy[:, 0, None] - left[None] - cell)
    dy = np.maximum(np.maximum(bottom[None] - xy[:, 1, None], 0), xy[:, 1, None] - bottom[None] - cell)
    return np.sqrt(dx * dx + dy * dy).min(axis=1)


def loop_revisits(xy, yaw_degrees, actions, done, *, minimum_lag=71,
                  position_bin=50.0, heading_bin=15.0, minimum_excursion=200.0):
    """Retain same-episode near-returns with genuinely different action words."""
    xy, yaw, actions, done = map(np.asarray, (xy, yaw_degrees, actions, done))
    if (minimum_lag < 1 or min(position_bin, heading_bin, minimum_excursion) <= 0
            or not len(xy) == len(yaw) == len(actions) == len(done)
            or not np.isfinite(xy).all() or not np.isfinite(yaw).all()):
        raise ValueError("Invalid aligned loop inputs or bounds")
    labels = np.zeros(len(xy), bool)
    pairs, observed = [], {}
    episode, first = 0, 0
    for t in range(len(xy)):
        if t and done[t - 1]:
            episode += 1; first = t; observed = {}
        if t - first < minimum_lag:
            continue
        key = (*np.floor(xy[t] / position_bin).astype(int), int((yaw[t] % 360) // heading_bin))
        earlier = observed.setdefault(key, t)
        if t - earlier < minimum_lag:
            continue
        excursion = float(np.linalg.norm(xy[earlier:t + 1] - xy[earlier], axis=1).max())
        same_word = np.array_equal(actions[earlier - minimum_lag:earlier], actions[t - minimum_lag:t])
        if excursion >= minimum_excursion and not same_word:
            labels[t] = True
            pairs.append(dict(earlier=int(earlier), current=t, episode=episode,
                lag=t-earlier, position_separation=float(np.linalg.norm(xy[t]-xy[earlier])),
                heading_separation=float(abs((yaw[t]-yaw[earlier]+180)%360-180)), excursion=excursion))
    return labels, pairs


def make_strata(data, geometry, *, free_clearance=75.0, near_wall_clearance=25.0, minimum_lag=71):
    done = np.asarray(data["dones"], dtype=bool)
    if done.ndim != 2 or not done.size or not 0 < near_wall_clearance < free_clearance:
        raise ValueError("Expected temporal/stream arrays and separated wall-clearance bounds")
    shape = done.shape
    if any(np.asarray(data[key]).shape[:2] != shape for key in ("obs_pos", "obs_rot", "actions")):
        raise ValueError("Position, rotation and action arrays must align with episode boundaries")
    result = {name: np.zeros(shape, bool) for name in (
        "stratum_free_space", "stratum_wall_adjacent_transition", "stratum_loop_pose_revisit")}
    clearances = np.zeros(shape)
    pairs = []
    for stream in range(shape[1]):
        xy = np.asarray(data["obs_pos"][:, stream, :2])
        clearance = wall_clearance(xy, geometry)
        clearances[:, stream] = clearance
        live = ~done[:-1, stream]
        result["stratum_free_space"][:-1, stream] = live & (clearance[:-1] >= free_clearance) & (clearance[1:] >= free_clearance)
        result["stratum_wall_adjacent_transition"][:-1, stream] = live & (np.minimum(clearance[:-1], clearance[1:]) <= near_wall_clearance)
        loop, stream_pairs = loop_revisits(xy, data["obs_rot"][:, stream, 1],
            np.asarray(data["actions"][:, stream]).reshape(-1), done[:, stream], minimum_lag=minimum_lag)
        result["stratum_loop_pose_revisit"][:, stream] = loop
        pairs.extend(dict(pair, stream=stream) for pair in stream_pairs)
    metadata = dict(schema="intrmotiv/physical-prediction-strata/v1", geometry=geometry,
        thresholds=dict(free_clearance=free_clearance, near_wall_clearance=near_wall_clearance,
                        minimum_loop_lag=minimum_lag, pose_bin=50, yaw_bin_degrees=15, minimum_loop_excursion=200),
        counts={key:int(value.sum()) for key,value in result.items()}, loop_pairs=pairs,
        clearance_range=[float(clearances.min()),float(clearances.max())],
        geometry_pose_validation="all recorded centers occupy archived floor cells",
        free_space_scope=f"both endpoints of the initial factual transition have at least {free_clearance:g} world units wall clearance",
        wall_scope=f"initial transition endpoint within {near_wall_clearance:g} world units of a wall; proximity, not certified engine contact",
        loop_scope="same-episode pose-bin revisit after a distinct action history and at least 200-unit excursion; not exact route aliasing",
        temporal_scope="strata describe the initial factual transition or source context, including for longer forecasts",
        rotation_contract="native DEBUG.PLAYER.ROT yaw in degrees, as in canonical online spatial telemetry")
    return result, metadata


def load_strata(path, panel_sha256, expected_shape):
    with np.load(path, allow_pickle=False) as data:
        if str(data["panel_sha256"].item()) != panel_sha256:
            raise ValueError("Physical strata belong to a different observation panel")
        masks = {key:np.asarray(data[key]) for key in data.files if key.startswith("stratum_")}
        if not masks or any(value.shape != expected_shape or value.dtype != bool for value in masks.values()):
            raise ValueError("Physical strata must be aligned boolean masks")
        metadata = json.loads(str(data["metadata"].item()))
    return masks, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--lua-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-lag", type=int, default=71)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Panel telemetry analysis requires a compute allocation")
    from .submit_place_field_sweep import workspace_path
    output = workspace_path(args.output,"Physical prediction strata")
    if output.suffix != '.npz':
        raise ValueError("Physical-strata output must have an explicit .npz suffix")
    if output.exists() or output.with_suffix('.json').exists():
        raise FileExistsError(output)
    with np.load(args.panel, allow_pickle=False) as archive:
        data={key:archive[key] for key in ("dones","obs_pos","obs_rot","actions")}
    geometry = legacy_map3_geometry(args.lua_source)
    masks, metadata = make_strata(data,geometry,minimum_lag=args.minimum_lag)
    metadata.update(panel=str(args.panel),panel_sha256=file_sha256(args.panel),
                    source_sha256=file_sha256(__file__))
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,**masks,panel_sha256=metadata["panel_sha256"],metadata=json.dumps(metadata))
    output.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({key:value for key,value in metadata.items() if key not in ('loop_pairs','geometry')},indent=2))


if __name__ == "__main__":
    main()
