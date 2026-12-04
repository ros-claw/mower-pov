"""U04 product shot and a reveal that leaves the exact stopped onboard pose."""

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


class ProductCameras:
    def __init__(self,replay,product):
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
