"""Portable, outcome-independent starts for bounded native command evaluation.

Only real observations and executed prefix actions certify a start. Recurrent
states are deliberately excluded from the cross-model digest: each frozen
model reconstructs its own state and checks exact within-model branch replay.
The optional previous-action channel is checked against the retained word;
baseline environments omit that redundant history field.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import torch


SCHEMA = "intrmotiv/matched-prefix-panel/v1"


def observation_digest(signature):
    digest = hashlib.sha256()
    for key, value in sorted(signature.items()):
        if key in {"__state", "prev_action"}:
            continue
        if torch.is_tensor(value):
            value = value.detach().cpu().numpy()
        value = np.ascontiguousarray(value)
        digest.update(json.dumps([key, str(value.dtype), value.shape]).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def validate_previous_action(signature, prefix, n_actions):
    if "prev_action" not in signature:
        return
    value = signature["prev_action"]
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    expected = prefix[-1] if prefix else n_actions
    if value.size != 1 or int(value.reshape(-1)[0]) != expected:
        raise ValueError("Previous-action channel does not match the retained executed prefix")


def panel_digest(panel):
    payload = {key: value for key, value in panel.items() if key != "sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def seal_panel(panel):
    panel = dict(panel)
    panel["sha256"] = panel_digest(panel)
    return panel


def validate_panel(panel, *, n_nodes, n_actions, regions=None):
    if panel.get("schema") != SCHEMA or panel.get("sha256") != panel_digest(panel):
        raise ValueError("Prefix panel schema or digest mismatch")
    identities, seeds = set(), set()
    for row in panel["starts"]:
        source, repeat, seed = row["source"], row["repeat"], row["seed"]
        if (not all(type(v) is int for v in (source, repeat, seed))
                or not 0 <= source < n_nodes or repeat < 0 or seed < 0):
            raise ValueError("Invalid prefix source, repeat or seed")
        if (source, repeat) in identities or (source, seed) in seeds:
            raise ValueError("Duplicate prefix source/repeat or source/seed")
        identities.add((source, repeat)); seeds.add((source, seed))
        if any(type(a) is not int or not 0 <= a < n_actions for a in row["prefix"]):
            raise ValueError("Prefix contains an invalid executed action")
        targets = row["targets"]
        if (len(targets) < 2 or len(set(targets)) != len(targets)
                or any(type(t) is not int or not 0 <= t < n_nodes or t == source for t in targets)):
            raise ValueError("Invalid common command targets")
        if regions is not None and not set(targets).issubset({int(k) for k in regions}):
            raise ValueError("Prefix target lacks independent calibration")
        signature = row["observation_sha256"]
        if len(signature) != 64 or any(c not in "0123456789abcdef" for c in signature):
            raise ValueError("Invalid observed-start digest")
    return panel


def merge_discovery_panels(panels, *, seed_start, seed_count, repeats, targets_per_source,
                           regions, n_nodes, n_actions, prefix_cap):
    """Select earliest witnessed seed per source; never inspect trial outcomes.

    Each chunk records the first exclusive event for each source in each
    native prefix. Chunks must exactly cover the declared seed interval.
    Missing sources/repeats remain explicit instead of changing the panel.
    """
    if seed_count < 1 or repeats < 1 or prefix_cap < 1 or targets_per_source < 2:
        raise ValueError("Positive discovery bounds and at least two commands required")
    expected = set(range(seed_start, seed_start + seed_count))
    seen, candidates, chunk_hashes = set(), [], []
    for panel in panels:
        validate_panel(panel, n_nodes=n_nodes, n_actions=n_actions, regions=regions)
        interval = panel["discovery_seeds"]
        if not interval or len(interval) != len(set(interval)) or seen.intersection(interval):
            raise ValueError("Duplicate or empty discovery seed coverage")
        seen.update(interval)
        if panel["prefix_cap"] != prefix_cap:
            raise ValueError("Discovery prefix cap changed between chunks")
        if any(row["seed"] not in interval or len(row["prefix"]) > prefix_cap for row in panel["starts"]):
            raise ValueError("Candidate exceeds its declared discovery interval")
        candidates.extend(panel["starts"])
        chunk_hashes.append(panel["sha256"])
    if seen != expected:
        raise ValueError("Discovery chunks do not exactly cover declared seeds")
    starts, missing = [], []
    for source in range(n_nodes):
        matches = sorted((row for row in candidates if row["source"] == source),
                         key=lambda row: (row["seed"], len(row["prefix"])))
        if len({row["seed"] for row in matches}) != len(matches):
            raise ValueError("Multiple source witnesses from the same seed")
        targets = sorted(int(k) for k in regions if int(k) != source)
        if len(targets) < 2:
            missing.append(dict(source=source, reason="insufficient_calibrated_targets"))
            continue
        for repeat, candidate in enumerate(matches[:repeats]):
            offset = repeat * targets_per_source % len(targets)
            row = dict(candidate, repeat=repeat,
                       targets=(targets[offset:] + targets[:offset])[:targets_per_source])
            starts.append(row)
        if len(matches) < repeats:
            missing.append(dict(source=source, reason="insufficient_source_witnesses",
                                requested=repeats, observed=len(matches)))
    return seal_panel(dict(schema=SCHEMA, starts=starts, missing=missing,
        discovery_seeds=sorted(seen), discovery_decisions=sum(p["discovery_decisions"] for p in panels),
        prefix_cap=prefix_cap, repeats=repeats, targets_per_source=targets_per_source,
        regions=regions, chunk_sha256=chunk_hashes,
        selection="first exclusive source per seed; earliest seeds per source; cyclic calibrated targets"))


def slice_panel(panel, start, count):
    if start < 0 or count < 1 or start + count > len(panel["starts"]):
        raise ValueError("Invalid bounded prefix slice")
    result = dict(panel, starts=panel["starts"][start:start + count],
                  parent_sha256=panel["sha256"], slice_start=start, slice_count=count)
    return seal_panel(result)
