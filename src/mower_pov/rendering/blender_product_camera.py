"""U04 product shot and a reveal that leaves the exact stopped onboard pose."""

from dataclasses import dataclass

import numpy as np


def _ease(x):
    x = float(np.clip(x,0.,1.))
    return x**3 * (10. + x*(-15. + 6.*x))


def reveal_position(start,progress):
    start = np.asarray(start,dtype=float)
    u = _ease(progress)
    first = start + (0.,0.,2.35)
    second = np.array([-3.05,-2.75,4.25])
    finish = np.array([-2.60,-3.55,5.15])
    return ((1-u)**3*start + 3*(1-u)**2*u*first + 3*(1-u)*u*u*second + u**3*finish)


@dataclass(frozen=True)
class Shot:
    position: np.ndarray
    target: np.ndarray
    exterior: float
    lens: float


def morning_shot(product, mount, time):
    """A smooth handoff to the moving mount. No history or frame-local state."""
    dock = np.asarray(product["dock_pose"][:2])
    first = product["undock_s"] + 3.70
    approach = product["corridor_start_s"]
    if first <= time <= approach:
        return None

    start = product["reveal_start_s"]
    landing = product["charging_start_s"]
    if time < first:
        weight = 1. - _ease((time - 1.7) / (first - 1.7))
        sweep = _ease(time / first)
        offset = (.90 + .36*sweep, -1.13 + .22*sweep, .53 + .12*sweep)
        track = .04 + .38 * _ease((time - product["undock_s"]) / (first - product["undock_s"]))
    else:
        weight = _ease((time - approach) / (landing - approach - .72))
        offset = (.84 + .40*(1-weight), -1.09, .65)
        track = .04 + .42 * (1. - _ease((time - approach) / (landing - approach)))
    anchor = np.array([*dock, 0.])
    position = mount + weight * (anchor + offset - mount)
    # Rise above the sensor pod before traversing the casing.
    position[0] += .76 * weight * (1 - weight)
    position[2] += .80 * weight * (1 - weight)
    focus = anchor + (track, 0., .12)
    if time <= start:
        direction = focus - (anchor + offset)
        direction[2] -= 1.75 * weight * (1 - weight)
        return Shot(position, position + direction, weight, 34.)

    # Keep a genuine still at the end of the pullback.
    u = _ease((time - start) / (product["reveal_end_s"] - start - 2.65))
    position = ((1-u)**3*position + 3*(1-u)**2*u*(position + (.10, -.30, 2.4))
                + 3*(1-u)*u*u*np.array([-2.30, -3.65, 4.35])
                + u**3*np.array([-1.45, -4.10, 5.60]))
    target = focus + u * (np.array([-.28, 0., 0.]) - focus)
    return Shot(position, target, 1., 34. - 13.*u)


class ProductCameras:
    def __init__(self,replay,product):
        self.product = product
        self.camera = replay.camera
        self.dock = np.array(product["dock_pose"][:2])
        self.intro_end = product["undock_s"] + 2.6
        self.reveal_first = product["reveal_start_s"]
        self.reveal_last = product["reveal_end_s"]
        self.rigid_lens = self.camera.data.lens

    def apply(self,time):
        from mathutils import Vector

        cam = self.camera
        cam.data.lens = self.rigid_lens
        if self.product.get("art_direction") == "morning-yard":
            base = cam.matrix_world.copy()
            shot = morning_shot(self.product, np.asarray(base.translation), time)
            if shot is not None:
                cam.location = shot.position
                sight = (Vector(shot.target) - cam.location).normalized()
                forward = base.to_quaternion() @ Vector((0., 0., -1.))
                aim = forward.lerp(sight, shot.exterior)
                view = aim.to_track_quat("-Z", "Y")
                cam.rotation_euler = base.to_quaternion().slerp(view, _ease(shot.exterior / .22)).to_euler()
                cam.data.lens += shot.exterior * (shot.lens - self.rigid_lens)
            return
        if time < self.intro_end:
            cam.location = (-2.81 + .10*_ease(time/self.intro_end),-1.89,.63)
            target = Vector((self.dock[0]+.08,self.dock[1],.12))
            cam.rotation_euler = (target - cam.location).to_track_quat("-Z","Y").to_euler()
            cam.data.lens = 34.
        elif time > self.reveal_first:
            base = cam.matrix_world.copy()
            p = min(1.,(time-self.reveal_first)/(self.reveal_last-self.reveal_first))
            cam.location = reveal_position(tuple(base.translation),p)
            aim = _ease((p-.25)/.72)
            target = Vector((*(self.dock*(1-aim) + np.array([.15,.02])*aim), .14*(1-aim)))
            glance = (target - cam.location).to_track_quat("-Z","Y")
            cam.rotation_euler = base.to_quaternion().slerp(glance,_ease(p/.31)).to_euler()
            cam.data.lens = self.rigid_lens + (20.-self.rigid_lens)*_ease(p)
