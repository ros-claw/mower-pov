"""Stereo garden sound synthesized on the absolute mission clock."""

import numpy as np


def _note(samples, rate, start, duration, hz, pan, level, *, bird=False, slope=0.):
    first = int(round(start * rate))
    n = min(round(duration * rate), len(samples) - first)
    if first < 0 or n <= 0:
        return
    t = np.arange(n) / rate
    p = t / duration
    if bird:
        phase = 2 * np.pi * (hz*t + .5*slope*t*p - 40*t*np.sin(9*p))
        waveform = (np.sin(phase) + .12*np.sin(2*phase)) * np.sin(np.pi*p)**2
    else:
        phase = 2 * np.pi * hz*t
        waveform = (np.sin(phase) + .23*np.sin(2.006*phase) + .08*np.sin(3.09*phase))
        waveform *= (1 - np.exp(-280*t)) * np.exp(-5*p) * np.cos(.5*np.pi*p)**2
    gains = np.sqrt(np.array((1-pan, 1+pan)) / 2.)
    samples[first:first+n] += level * waveform[:, None] * gains


def add_cues(samples, rate, seed, product):
    """Render nearby contacts and distant answering phrases independently."""
    rng = np.random.default_rng([seed, 903])
    start = .45
    while start < len(samples)/rate:
        pan = rng.uniform(-.86, .86)
        pitch = rng.uniform(1920., 2890.)
        level = rng.uniform(.006, .017)
        for _ in range(rng.integers(2, 6)):
            duration = rng.uniform(.095, .24)
            _note(samples, rate, start, duration, pitch, pan, level, bird=True,
                  slope=rng.uniform(-840., 470.))
            pitch *= rng.uniform(.92, 1.14)
            start += duration + rng.uniform(.035, .17)
        start += rng.uniform(7., 18.)

    for start, notes in ((product["undock_s"] - .85, (587.33, 880.)),
                         (product["charging_start_s"], (880., 739.99, 587.33))):
        for i, note in enumerate(notes):
            _note(samples, rate, start + i * .133, .76, note, -.08, .048)


def mix_perspective(time, product, motor, blade, grass):
    """Attenuate the machine as the microphone moves away from its mount."""
    for event, end, reverse in ((0., product["undock_s"] + 3.7, True),
                                (product["corridor_start_s"], product["charging_start_s"], False)):
        window = slice(*np.searchsorted(time, [event, end]))
        t = (time[window] - event) / (end - event)
        u = 1 - t if reverse else t
        gain = 1. - .45*u*u*(3 - 2*u)
        for stem in (motor, blade, grass):
            stem[window] *= gain[:, None]


def add_footfall(samples, rate, landing, pan, distance, rng):
    """One soft pad impact followed by a short rustle, both after touchdown."""
    first = int(round(landing * rate))
    n = min(round(.109*rate), len(samples) - first)
    if n <= 0 or first < 0:
        return
    t = np.arange(n)/rate
    air = rng.standard_normal(n)
    filtered = np.convolve(air, np.ones(9)/3, mode="full")[:n]
    thud = np.sin(2*np.pi*(149 - 640*t)*t) * np.exp(-97*t)
    rustle = (.19*filtered + .08*air) * np.exp(-41*t)
    gain = .073 / (1. + distance**1.5)
    stereo = np.sqrt(np.array([1-pan, 1+pan])/2.)
    samples[first:first+n] += (gain*(thud+rustle)*(1-np.exp(-650*t)))[:, None]*stereo


def paw_sounds(samples, rate, bundle):
    """Use the same fitted paw anchors as the skinned mesh and grass pressure."""
    from .actors.behavior import story_track
    from .final_closeout.actor_contact import ActorAsset, SupportProvider, bake_actor_motion

    seed, path = bundle.resolved_config.seed, bundle.trajectory
    rng = np.random.default_rng([seed, 881])
    for actor in bundle.manifest["identity"].get("hero_actors", ()):
        if actor["kind"] != "dog":
            continue
        track = story_track(bundle, actor["id"])
        cache = bake_actor_motion(ActorAsset("dog"), track, SupportProvider.from_bundle(bundle),
                                  seed, attention_track=path)
        for plan in cache.plans:
            for step in plan.steps:
                i = np.searchsorted(path.time_s, step.end_s, side="right") - 1
                delta = np.asarray(step.landing[:2]) - path.position_m[i, :2]
                dist = float(np.linalg.norm(delta))
                yaw = path.unwrapped_yaw[i]
                right = np.array([np.sin(yaw), -np.cos(yaw)])
                pan = .82 * float(delta @ right) / max(dist, .001)
                add_footfall(samples, rate, step.end_s, pan, dist, rng)
