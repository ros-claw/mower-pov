"""Morning-yard inset. The yard is fixed, every moving mark comes from the elapsed replay."""
from dataclasses import dataclass
from functools import lru_cache
from math import atan2, degrees, hypot
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PANEL = (468, 276)
FIELD = (436, 166)
OFFSET = (16, 59)
S = 4
AA = Image.Resampling.LANCZOS
IVORY = "#F8F9EE"
MUTED = "#C0D1C8"
GRASS = "#396650"
CUT = (162, 219, 137)
INK = "#10251F"
GOLD = "#FFCA75"
BLUE = "#94DCEA"
TRAIL = "#FFEDB4"


@dataclass(frozen=True)
class Cue:
    kind: str
    label: str


def decisions(stage, actions, times):
    """Read only the active route intent. A live stop or diversion takes precedence."""
    dock = stage["docking"]
    cues = np.full(len(times), Cue("work", "待命"), dtype=object)
    steps = [
        (stage["undock_s"], "work", "驶离充电桩"),
        (stage["work_start_s"], "work", "往返割草"),
        (stage.get("recovery_start_s"), "revisit", "回访补割"),
        (stage.get("obstacle_trim_start_s"), "work", "花坛修边"),
        (stage["trim_start_s"], "work", "沿边修剪"),
        (stage["return_start_s"], "dock", "返回充电桩"),
        (dock["corridor_start_s"], "dock", "低速对接"),
        (dock["charging_start_s"], "dock", "正在充电"),
    ]
    if stage["inner_done_s"] > stage["inner_start_s"]:
        steps.insert(4, (stage["inner_start_s"], "work", "内缘补割"))
    for start, kind, label in steps:
        if start is not None:
            cues[times >= start] = Cue(kind, label)
    if "obstacle_trim_done_s" in stage:
        transit = (times >= stage["obstacle_trim_done_s"]) & (times < stage["trim_start_s"])
        if stage["inner_done_s"] > stage["inner_start_s"]:
            transit &= times >= stage["inner_done_s"]
        cues[transit] = Cue("work", "驶向外圈")
    for intent in stage.get("route_intents", []):
        label = intent["label"]
        if "回访" in label:
            continue
        active = (times >= intent["start_s"]) & (times < intent["end_s"])
        cues[active] = Cue("work", {"连接下一草行": "转入下一行", "接外圈修边": "驶向外圈",
                                    "行尾调头": "行尾掉头"}.get(label, label))
    vision = stage["perception"]
    if vision["map_updates"]:
        first = vision["map_updates"][0]["time_s"]
        handoff = vision["handoff_s"]
        cues[(times >= first) & (times < stage["work_start_s"])] = Cue("work", "驶向草坪")
        cues[(times >= first) & (times < min(first + 3., handoff))] = Cue("observe", "发现玩具车")
        cues[(times >= handoff) & (times < handoff + 3.)] = Cue("observe", "更新作业路线")
    current = np.searchsorted([a["time_s"] for a in actions], times, side="right") - 1
    modes = {"BRAKE": "减速停车", "WAIT": "停车等待", "CLEAR_CONFIRM": "确认通行"}
    for frame, idx in enumerate(current):
        if idx < 0:
            continue
        row = actions[idx]
        mode = row["mode"]
        if mode in modes:
            actor = {"dog": "小狗", "hedgehog": "刺猬", "toy-truck": "玩具车"}.get(row["blocked_by"])
            cues[frame] = Cue("wait", f"{modes[mode]} · {actor}" if actor else modes[mode])
        elif mode == "DETOUR":
            cues[frame] = Cue("defer", "暂缓此段 · 换行")
        elif mode == "RESUME":
            cues[frame] = Cue("work", "恢复作业")
    return cues


@lru_cache(maxsize=32)
def font(size, weight="Medium"):
    path = Path("/usr/share/fonts/opentype/noto") / f"NotoSansCJK-{weight}.ttc"
    return ImageFont.truetype(str(path), size, index=2)


def _box(*xy):
    return tuple(round(c * S) for c in xy)


def _points(xy):
    return [tuple(p) for p in np.rint(np.asarray(xy) * S).astype(int)]


def _canvas(size):
    return Image.new("RGBA", tuple(c * S for c in size))


def _panel():
    panel = _canvas(PANEL)
    d = ImageDraw.Draw(panel)
    d.rounded_rectangle(_box(1, 1, 467, 275), 22*S, (13, 34, 29, 232),
                        outline=(197, 226, 203, 105), width=S)
    for x, col, label in ((23, CUT, "已割"), (102, GRASS, "未割"), (181, TRAIL, "轨迹")):
        if col == TRAIL:
            d.line(_box(x, 249, x+18, 249), fill="#538979", width=5*S)
            d.line(_box(x, 249, x+18, 249), fill=TRAIL, width=2*S)
        else:
            d.rounded_rectangle(_box(x, 243, x+15, 255), 3*S, col,
                                outline="#89AC91" if col == GRASS else None, width=S)
        d.text(_box(x+25, 248), label, font=font(16*S), fill=MUTED, anchor="lm")
    return panel.resize(PANEL, AA)


@lru_cache(maxsize=2)
def _pin_legend(revisiting):
    tone = BLUE if revisiting else GOLD
    image = _canvas((89, 32))
    d = ImageDraw.Draw(image)
    d.ellipse(_box(2, 10, 14, 22), INK, tone, 2*S)
    d.ellipse(_box(6, 14, 10, 18), tone)
    d.text(_box(23, 15), "回访中" if revisiting else "待回访", font=font(16*S), fill=tone, anchor="lm")
    return image.resize((89, 32), AA)


def _field(regions, projection, dock_xy):
    surface = _canvas(FIELD)
    d = ImageDraw.Draw(surface)
    d.rectangle((0, 0, *surface.size), fill="#213932")
    for kind, fill, line, width in (("paving", "#2D403A", "#364C43", 1),
                                    ("drivable", "#576862", "#86978B", 1),
                                    ("grass", GRASS, "#9CBD90", 1.5),
                                    ("solid", "#AC7050", "#F5C698", 1)):
        for r in regions.regions:
            if r.kind != kind:
                continue
            vertices = projection.project(r.polygon_xy_m)
            poly = _points(vertices)
            d.polygon(poly, fill=fill)
            d.line(poly + poly[:1], fill=line, width=int(width*S), joint="curve")
            if kind == "solid" and np.ptp(vertices[:, 0]) > 10:
                x, y = vertices.mean(axis=0)
                d.rounded_rectangle(_box(x-8, y-4, x+8, y+4), 2*S, "#364C33")
                for i in (-5, 0, 5):
                    d.ellipse(_box(x+i-2.5, y-2.5, x+i+2.5, y+2.5), "#C5C36C" if i else "#E68A64")
    x, y = projection.project(dock_xy)
    d.rounded_rectangle(_box(x-15, y-14, x+15, y+14), 5*S, "#243932", "#C4D6C6", S)
    d.polygon(_points(np.array([(1,-10),(-7,1),(-1,1),(-2,10),(7,-2),(1,-2)]) + (x, y)), IVORY)
    return surface.resize(FIELD, AA).convert("RGB")


@lru_cache(maxsize=64)
def _cue(cue):
    image = _canvas((286, 52))
    d = ImageDraw.Draw(image)
    tone = {"wait": GOLD, "defer": GOLD, "observe": BLUE, "revisit": BLUE}.get(cue.kind, CUT)
    d.ellipse(_box(1, 12, 29, 40), tone)
    if cue.kind == "wait":
        for x in (10, 17):
            d.rounded_rectangle(_box(x, 20, x+3, 32), S, INK)
    elif cue.kind in ("defer", "revisit"):
        d.arc(_box(8, 19, 22, 33), 180, 455, INK, 2*S)
        d.polygon(_points([(5, 25), (8, 30), (12, 25)]), INK)
    elif cue.kind == "observe":
        d.ellipse(_box(8, 19, 22, 33), outline=INK, width=2*S)
        d.ellipse(_box(13, 24, 17, 28), INK)
    elif cue.kind == "dock":
        d.polygon(_points([(17,17), (9,27), (14,27), (13,35), (21,25), (16,25)]), INK)
    else:
        d.line(_points([(8, 31), (8, 21), (15, 21), (15, 31), (22, 31), (22, 21)]), INK, 2*S)
    d.text(_box(41, 25), cue.label, font=font(23*S, "Bold"), anchor="lm",
           fill=tone if cue.kind in {"wait", "defer", "revisit"} else IVORY)
    return image.resize((286, 52), AA)


@lru_cache(maxsize=32)
def _number(label, size, color):
    face = font(size*S, "Bold")
    w = round(face.getlength(label)/S) + 4
    image = _canvas((w, 52))
    ImageDraw.Draw(image).text(_box(w-2, 25), label, font=face, anchor="rm", fill=color)
    return image.resize((w, 52), AA)


@lru_cache(maxsize=8)
def _symbol(kind):
    """North is up. Local +x is the front of the mower and walking animals."""
    icon = _canvas((48, 48))
    d = ImageDraw.Draw(icon)
    if kind in ("mower", "advance", "reverse"):
        d.rounded_rectangle(_box(10, 12, 38, 36), 7*S, INK)
        d.rounded_rectangle(_box(12, 14, 36, 34), 6*S, "#FCFDF4")
        for y in (12, 32):
            d.rounded_rectangle(_box(13, y, 23, y+4), 1*S, "#102121")
        d.rounded_rectangle(_box(16, 18, 27, 30), 3*S, "#24332F")
        d.rounded_rectangle(_box(18, 20, 22, 28), S, "#F67644")
        d.line(_points([(29, 19), (33, 24), (29, 29)]), INK, 2*S)
        if kind != "mower":
            points = [(38, 17), (44, 24), (38, 31)]
            if kind == "reverse":
                points = [(48-x, y) for x, y in points]
            d.line(_points(points), INK, 5*S, joint="curve")
            d.line(_points(points), TRAIL, 2*S, joint="curve")
    elif kind == "toy":
        d.rounded_rectangle(_box(15, 18, 33, 30), 2*S, INK)
        d.rounded_rectangle(_box(16, 20, 22, 28), S, "#FFD46D")
        d.rectangle(_box(23, 20, 32, 28), "#244662", outline="#70C9FF", width=2*S)
    elif kind == "dog":
        d.line(_points([(15, 24), (8, 26), (4, 28), (1, 26)]), INK, 6*S, joint="curve")
        d.line(_points([(15, 24), (8, 26), (4, 28), (1, 26)]), "#F7DAA1", 3*S, joint="curve")
        d.ellipse(_box(9, 16, 26, 32), "#EBAD61", INK, S)
        d.ellipse(_box(19, 15, 36, 33), "#F9C97B", INK, S)
        d.ellipse(_box(14, 18, 27, 30), "#F2B365")
        d.rounded_rectangle(_box(24, 16, 29, 32), 2*S, "#6FB7B4")
        d.ellipse(_box(27, 16, 43, 32), "#FFDA92", INK, S)
        for y in (15, 27):
            d.ellipse(_box(25, y, 35, y+6), "#9C542A", INK, S)
        d.ellipse(_box(37, 20, 46, 28), "#FFEDCA", INK, S)
        d.ellipse(_box(43, 22, 47, 26), INK)
    else:
        spines = _points([(13, 28), (10, 24), (13, 24), (11, 20), (15, 21), (14, 16),
                          (18, 18), (19, 14), (22, 17), (24, 14), (26, 17), (30, 17),
                          (34, 24), (36, 29), (17, 32), (12, 30)])
        d.polygon(spines, "#75462C")
        d.line(spines + spines[:1], "#FFE1BA", S, joint="curve")
        d.polygon(_points([(28, 18), (37, 28), (22, 31)]), "#FFE3AC")
        d.ellipse(_box(28, 22, 31, 25), INK)
        d.ellipse(_box(34, 26, 38, 30), INK)
        for x, y in ((16,22), (21,19), (20,26), (23,23), (15,26)):
            d.line(_box(x, y, x+2, y+1), "#FEE8B3", S)
    return icon


@lru_cache(maxsize=400)
def _rotated(kind, angle):
    sprite = _symbol(kind).rotate(angle, resample=Image.Resampling.BICUBIC)
    return sprite.resize((48, 48), AA)


def _stamp(image, xy, kind, angle=0):
    sprite = _rotated(kind, round(angle) % 360)
    image.paste(sprite, tuple(np.rint(xy).astype(int) - 24), sprite)


class Track:
    """A last observation and a backward velocity estimate. Do not interpolate sightings."""
    def __init__(self, kind, samples, projection):
        self.kind = kind
        self.times = np.array([r["time_s"] for r in samples])
        self.xy = projection.project([(r["x_m"], r["y_m"]) for r in samples])
        self.radius = [(r["radius_m"]+r["uncertainty_m"])*projection.pixels_per_m
                       for r in samples if kind == "toy"]

    def draw(self, image, time):
        i = self.times.searchsorted(time, side="right") - 1
        if i < 0:
            return
        x, y = self.xy[i]
        if self.kind == "toy":
            r = self.radius[i]
            ImageDraw.Draw(image).ellipse((x-r, y-r, x+r, y+r), outline=BLUE, width=1)
            _stamp(image, self.xy[i], self.kind)
        elif time <= self.times[i]+.30:
            j = self.times.searchsorted(self.times[i]-.6)
            dx, dy = self.xy[i] - self.xy[j]
            if self.kind == "hedgehog":
                _stamp(image, self.xy[i], self.kind)
            else:
                angle = degrees(atan2(-dy, dx)) if hypot(dx, dy) > 1.5 else 90
                _stamp(image, self.xy[i], self.kind, angle)


class MorningYardMap:
    size = PANEL
    style = "morning-yard"

    def __init__(self, trace, stage, actions, regions, projection, coverage):
        self.frame_count = trace.config.frame_count
        self.fps = trace.config.render.fps
        self.fade_in_end_s = stage["undock_s"]
        self.fade_in_start_s = max(0., self.fade_in_end_s-1.05)
        self.fade_start_s = stage["docking"]["reveal_start_s"] + 3.
        self.fade_end_s = self.fade_start_s + 2.
        self.still_frame = min(self.frame_count-1, int(self.fade_start_s*self.fps))
        self.coverage = coverage
        self.target_id = coverage.target_id
        self.cut_fraction = 0.
        self.panel = _panel()
        self.field = np.array(_field(regions, projection, stage["dock_pose"][:2]))
        self.base = self.field.copy().reshape(-1, 3)
        self.mask = Image.new("L", tuple(n*S for n in FIELD))
        ImageDraw.Draw(self.mask).rounded_rectangle((0, 0, *self.mask.size), 12*S, 255)
        self.mask = self.mask.resize(FIELD, AA)
        self.trail = Image.new("L", tuple(n*S for n in FIELD))
        self.cursor = 0
        times = np.arange(self.frame_count) / self.fps
        self.cues = decisions(stage, actions, times)
        tr = trace.trajectory
        ticks = np.searchsorted(tr.time_s, times, side="right")-1
        self.xy = projection.project(tr.position_m[ticks, :2])
        yaw = tr.unwrapped_yaw[ticks]
        self.yaw = np.degrees(yaw)
        delta = np.diff(self.xy, axis=0, prepend=self.xy[:1])
        speed = delta[:, 0]*np.cos(yaw)-delta[:, 1]*np.sin(yaw)
        self.travel = np.where(abs(speed) < 1e-6, 0, np.sign(speed)).astype(int)
        self.tracks = []
        vision = stage["perception"]
        for kind in ("toy", "dog", "hedgehog"):
            samples = (vision["map_updates"] if kind == "toy" else
                       [r for r in vision["animal_map_updates"] if r["kind"] == kind])
            if samples:
                self.tracks.append(Track(kind, samples, projection))
        deferred = stage.get("deferral")
        self.pin = None
        if deferred:
            self.pin = projection.project(deferred["skipped_end_pose"][:2])
            self.pin_start = deferred["time_s"]
            self.pin_stop = stage["recovery_done_s"]

    def frame(self, i):
        if i < self.cursor:
            raise ValueError("morning yard frames must run forward")
        time = i / self.fps
        self.cut_fraction, changed, strength = self.coverage.advance(time)
        self.field.reshape(-1, 3)[changed] = np.rint(
            self.base[changed]*(1-strength[:, None]) + np.array(CUT)*strength[:, None])
        ImageDraw.Draw(self.trail).line(_points(self.xy[self.cursor:i+1]), fill=214, width=6)
        self.cursor = i
        if time <= self.fade_in_start_s or time >= self.fade_end_s:
            return Image.new("RGBA", PANEL)

        field = Image.fromarray(self.field)
        field.paste("#275147", mask=self.trail.resize(FIELD, AA))
        recent = self.xy[max(0, i-5*self.fps):i+1]
        if np.ptp(recent, axis=0).max() > 1:
            lo = np.floor(recent.min(axis=0)).astype(int)-4
            hi = np.ceil(recent.max(axis=0)).astype(int)+4
            highlight = _canvas(hi-lo)
            high = ImageDraw.Draw(highlight)
            high.line(_points(recent-lo), "#4D6649", width=4*S)
            high.line(_points(recent-lo), TRAIL, width=2*S)
            highlight = highlight.resize(tuple(hi-lo), AA)
            field.paste(highlight, tuple(lo), highlight)
        for track in self.tracks:
            track.draw(field, time)
        pending = self.pin is not None and self.pin_start <= time < self.pin_stop
        if pending:
            x, y = self.pin
            tone = BLUE if self.cues[i].kind == "revisit" else GOLD
            draw = ImageDraw.Draw(field)
            draw.ellipse((x-6, y-6, x+6, y+6), INK, tone, 2)
            draw.ellipse((x-2, y-2, x+2, y+2), tone)
        _stamp(field, self.xy[i], ("mower", "advance", "reverse")[self.travel[i]], self.yaw[i])
        panel = self.panel.copy()
        panel.paste(field, OFFSET, self.mask)
        if pending:
            panel.alpha_composite(_pin_legend(self.cues[i].kind == "revisit"), (260, 233))
        panel.alpha_composite(_cue(self.cues[i]), (20, 5))
        value = _number(f"{self.cut_fraction:.1%}", 35, IVORY)
        panel.alpha_composite(value, (450-value.width, 5))
        panel.alpha_composite(_number("已割", 16, MUTED), (404-value.width, 9))
        minutes, seconds = divmod(i//self.fps, 60)
        clock = _number(f"{minutes:02d}:{seconds:02d}", 19, IVORY)
        panel.alpha_composite(clock, (450-clock.width, 222))
        if time < self.fade_in_end_s or time >= self.fade_start_s:
            if time < self.fade_in_end_s:
                t = (time-self.fade_in_start_s)/(self.fade_in_end_s-self.fade_in_start_s)
            else:
                t = (self.fade_end_s-time)/(self.fade_end_s-self.fade_start_s)
            opacity = t*t*(3-2*t)
            panel.putalpha(panel.getchannel("A").point([round(n*opacity) for n in range(256)]))
        return panel

    def frames(self):
        for i in range(self.frame_count):
            yield self.frame(i)
