"""Sample the U09 dog walk for support, stance, and joint-motion defects."""

import argparse
import json
from pathlib import Path

import numpy as np

from mower_pov.actors.behavior import story_track
from mower_pov.cache import load_bundle
from mower_pov.contracts import Terrain
from mower_pov.final_closeout.actor_contact import (
    ActorAsset, SupportProvider, bake_actor_motion, review_dog_track,
)


def _interior_stops(speed, yaw_rate, time_s):
    """Keep the middle of longer stops, after a paw has time to settle."""
    stationary = (speed < .015) & (abs(yaw_rate) < .035)
    edges = np.diff(np.r_[False, stationary, False].astype(int))
    settled = np.zeros(len(speed), dtype=bool)
    for first, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
        if time_s[stop - 1] - time_s[first] >= .40:
            settled |= (time_s >= time_s[first] + .15) & (time_s <= time_s[stop - 1] - .15)
    return settled


def measure(cache, start, stop, fps):
    frames = np.arange(round(start * fps), round(stop * fps)) / fps
    if len(frames) < 3 or frames[0] < cache.time_s[0] or frames[-1] > cache.time_s[-1]:
        raise ValueError("provide a window of at least three frames inside the actor track")
    poses = [cache.evaluate(float(t)) for t in frames]
    xy = np.array([pose.root.xy for pose in poses])
    speed = np.linalg.norm(np.gradient(xy, frames, axis=0), axis=1)
    walking = speed >= .18
    if not walking.any():
        raise ValueError("the window must include a dog walk at 0.18 m/s or faster")
    yaw_rate = np.gradient(np.unwrap([pose.root.heading for pose in poses]), frames)
    held = _interior_stops(speed, yaw_rate, frames)
    body_height = np.array([pose.body_z for pose in poses]) - cache.support.height_m(xy)
    names = tuple(poses[0].legs)
    planted = np.array([[pose.legs[name].planted for name in names] for pose in poses])
    count = planted.sum(axis=1)
    under_supported = walking & (count < 2)
    lifted_at_rest = held & (count != 4)

    legs = {}
    for col, name in enumerate(names):
        joints = np.array([(leg.hip, leg.knee, leg.ankle) for leg in (pose.legs[name] for pose in poses)])
        segments = np.diff(joints, axis=1)
        upper, lower = -segments[:, 0], segments[:, 1]
        cosine = np.sum(upper * lower, axis=1) / (np.linalg.norm(upper, axis=1) * np.linalg.norm(lower, axis=1))
        angle = np.degrees(np.arccos(np.clip(cosine, -1., 1.)))
        acting_support = walking & planted[:, col]
        steps = np.flatnonzero(~planted[:-1, col] & planted[1:, col]) + 1
        legs[name] = {
            "moving_planted_fraction": float(planted[walking, col].mean()),
            "walk_min_joint_angle_deg": float(angle[walking].min()),
            "walk_planted_joint_angle_p05_deg": (float(np.percentile(angle[acting_support], 5))
                                                  if acting_support.any() else None),
            "settled_joint_angle_median_deg": float(np.median(angle[held])) if held.any() else None,
            "settled_max_ankle_fore_aft_abs_m": (float(np.max(abs(joints[held, 2, 0] - joints[held, 0, 0])))
                                                if held.any() else None),
            "landings_s": frames[steps].tolist(),
        }

    spacing = {}
    for side in ("left", "right"):
        separation = np.array([pose.legs[f"front_{side}"].ankle[0] - pose.legs[f"hind_{side}"].ankle[0]
                               for pose in poses])
        closest = int(np.argmin(separation))
        spacing[side] = {"minimum_fore_hind_x_spacing_m": float(separation[closest]),
                         "minimum_time_s": float(frames[closest])}

    return {
        "motion_cache_id": cache.identity,
        "window_s": [start, stop],
        "fps": fps,
        "body_height_offset_walking_min_m": float(body_height[walking].min()),
        "body_height_offset_walking_max_m": float(body_height[walking].max()),
        "walking_sample_count": int(walking.sum()),
        "walking_support_samples_by_paw_count": np.bincount(count[walking], minlength=5).tolist(),
        "under_supported_walking_s": frames[under_supported].tolist(),
        "settled_sample_count": int(held.sum()),
        "moving_paw_at_settled_stop_s": frames[lifted_at_rest].tolist(),
        "joints": legs,
        "same_side_ankle_spacing": spacing,
        "support_checks_pass": bool(not (under_supported.any() or lifted_at_rest.any())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, help="Replay the dog from a sealed presentation render bundle")
    parser.add_argument("--window", type=float, nargs=2, metavar=("START", "STOP"), default=(0., 10.))
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--check", action="store_true", help="Fail for under-supported walking or a lifted resting paw")
    args = parser.parse_args()
    if args.fps < 1:
        parser.error("--fps must be positive")
    actor = ActorAsset("dog")
    if args.bundle:
        bundle = load_bundle(args.bundle)
        cache = bake_actor_motion(actor, story_track(bundle, "dog"), SupportProvider.from_bundle(bundle),
                                  bundle.resolved_config.seed, attention_track=bundle.trajectory)
    else:
        terrain = Terrain(np.zeros((11, 11)), np.array([-5., -5.]), 1.,
                          np.ones((11, 11), bool), (-8., -8., -7., -7.))
        cache = bake_actor_motion(actor, review_dog_track(), SupportProvider(terrain), 20261202)
    report = measure(cache, *args.window, args.fps)
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(args.check and not report["support_checks_pass"])


if __name__ == "__main__":
    raise SystemExit(main())
