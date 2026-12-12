"""Render a video minimap from one sealed simulation trace."""

import argparse
from dataclasses import dataclass
from math import ceil, cos, sin
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mower_pov.cases.coverage_v2 import TargetGrid, build_target_grid
from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.cases.regions import resolve_regions
from mower_pov.cases.schema import read_json
from mower_pov.contracts import CutState, Terrain
from mower_pov.terrain import xy_to_grid

CASE_ID = "U04-product-mission"
SIZE = (312, 184)
MAP_SIZE = (286, 98)
MAP_OFFSET = (13, 50)
FONT_DIR = Path("/usr/share/fonts/opentype/noto")
GRASS = (62, 85, 70)
CUT = (134, 201, 125)
TRAIL = (225, 177, 100)
SOLID = (161, 101, 78)
TEXT = (237, 243, 235)
MUTED = (173, 190, 175)
MARKER = np.array([(8., 0.), (1., -5.), (-5., -5.), (-7., -3.),
                   (-7., 3.), (-5., 5.), (1., 5.)])


@dataclass(frozen=True)
class MapProjection:
    pixels_per_m: float
    origin_px: tuple[float, float]

    @classmethod
    def fit(cls, xy_m, size):
        low, high = np.min(xy_m, axis=0), np.max(xy_m, axis=0)
        size = np.asarray(size)
        scale = float(np.min((size - [30, 16]) / (high - low)))
        origin = size / 2 - (low + high) / 2 * [scale, -scale]
        return cls(scale, tuple(origin))

    def project(self, xy_m):
        return np.asarray(xy_m) * [self.pixels_per_m, -self.pixels_per_m] + self.origin_px


class CoverageHistory:
    """Accumulate sealed first-cut cells in timestamp order, with a fixed denominator."""

    def __init__(self, grid: TargetGrid, terrain: Terrain, cut: CutState,
                 projection: MapProjection, size: tuple[int, int]):
        self.target_id = grid.target_id
        row, col = np.nonzero(grid.target_mask)
        self.target_count = len(row)
        if not self.target_count:
            raise ValueError("U04 minimap requires a nonempty target")

        xy_m = np.column_stack((grid.x_m[col], grid.y_m[row]))
        cut_row, cut_col = xy_to_grid(terrain, xy_m).T
        cut_s = cut.t_first_cut_s[cut_row, cut_col]
        pixel_xy = np.floor(projection.project(xy_m)).astype(int)
        order = np.argsort(cut_s, kind="stable")[:np.count_nonzero(np.isfinite(cut_s))]
        self.cut_s = cut_s[order]
        width, height = size
        self.pixels = pixel_xy[order, 1] * width + pixel_xy[order, 0]
        self.index = 0
        self.cut_cells_per_pixel = np.zeros(width * height, dtype=np.int32)

        # Pad the target crop so an edge pixel's denominator includes its full 1 cm lattice.
        padding = ceil(1 / (grid.resolution_m * projection.pixels_per_m))
        sample_counts = []
        for axis, (centers, length, sign) in enumerate(zip((grid.x_m, grid.y_m), size, (1, -1))):
            # Preserve the original center coordinates bit for bit. Rebuilding them
            # can move samples across a projected pixel boundary by one ULP.
            extra = np.arange(1, padding+1) * grid.resolution_m
            lattice = np.r_[centers[0]-extra[::-1], centers, centers[-1]+extra]
            screen = projection.origin_px[axis] + sign * projection.pixels_per_m * lattice
            in_bounds = screen[(screen >= 0) & (screen < length)].astype(int)
            sample_counts.append(np.bincount(in_bounds, minlength=length))
        self.cells_per_pixel = np.outer(sample_counts[1], sample_counts[0]).ravel()

    def advance(self, time_s):
        cutoff = int(np.searchsorted(self.cut_s, time_s, side="right"))
        if cutoff < self.index:
            raise ValueError("U04 minimap must be rendered in time order")
        new_pixels = self.pixels[self.index:cutoff]
        self.index = cutoff
        np.add.at(self.cut_cells_per_pixel, new_pixels, 1)
        changed = np.unique(new_pixels)
        strength = self.cut_cells_per_pixel[changed] / self.cells_per_pixel[changed]
        return self.index / self.target_count, changed, strength


def mower_marker(center_px, yaw_rad):
    """Return the body outline, starting at the nose in the actual travel frame."""
    c, s = cos(yaw_rad), sin(yaw_rad)
    return MARKER @ [(c, -s), (s, c)] + center_px


def _font(size, bold=False):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(str(FONT_DIR / f"NotoSansCJK-{weight}.ttc"), size, index=2)


def _points(xy):
    return [tuple(point) for point in xy]


def _map_base(regions, projection, dock_xy):
    width, height = MAP_SIZE
    image = Image.new("RGB", MAP_SIZE, "#17231F")
    draw = ImageDraw.Draw(image)
    for x in range(ceil((0 - projection.origin_px[0]) / projection.pixels_per_m),
                   ceil((width - projection.origin_px[0]) / projection.pixels_per_m)):
        px, _ = projection.project((x, 0.))
        draw.line((px, 0, px, height), fill="#212E27")
    for y in range(ceil((projection.origin_px[1] - height) / projection.pixels_per_m),
                   ceil(projection.origin_px[1] / projection.pixels_per_m)):
        _, py = projection.project((0., y))
        draw.line((0, py, width, py), fill="#212E27")

    styles = (("paving", "#283731", "#31423A"), ("drivable", "#3B4844", "#60726A"),
              ("grass", GRASS, "#70877A"), ("solid", SOLID, "#D59B74"))
    for kind, fill, outline in styles:
        for region in regions.regions:
            if region.kind == kind:
                draw.polygon(_points(projection.project(region.polygon_xy_m)), fill=fill, outline=outline)

    x, y = projection.project(dock_xy)
    draw.rounded_rectangle((x-6, y-6, x+6, y+6), radius=2, fill="#516C80", outline="#A5C2D2")
    draw.text((x, y), "P", font=_font(8, bold=True), fill=TEXT, anchor="mm")
    draw.rounded_rectangle((261, 5, 280, 39), radius=6, fill="#24332B", outline="#536258")
    draw.text((270, 13), "N", font=_font(10, bold=True), fill=TEXT, anchor="mm")
    draw.polygon([(270, 20), (266, 31), (270, 28), (274, 31)], fill="#D3E1D4")
    return image


def _phase_labels(stage, actions, frame_times_s):
    docking = stage["docking"]
    parallel = {"coverage-first-parallel", "vision-mapped-precision", "observed-yard-coverage",
                "ordered-yard-coverage"}
    main = "弓字主扫" if stage.get("strategy") in parallel else "内部主扫"
    stages = [(0., "待命"), (stage["undock_s"], "出桩入场"), (stage["work_start_s"], main)]
    if stage["recovery_start_s"] is not None:
        stages.append((stage["recovery_start_s"], "回访补割"))
    if stage.get("strategy") in {"observed-yard-coverage","ordered-yard-coverage"}:
        stages.extend(((stage["perception"]["handoff_s"], "视觉更新作业路线"),
                       (stage["perception"]["handoff_s"]+3., main)))
        stages.sort(key=lambda item:item[0])
    if "obstacle_trim_start_s" in stage:
        label = "花坛修边" if stage.get("perception") else "障碍修边"
        stages.append((stage["obstacle_trim_start_s"], label))
    inner = ("内缘补割" if stage.get("perception") else "内圈修边"
             if "obstacle_trim_start_s" in stage else "内边修整")
    if stage["inner_done_s"] > stage["inner_start_s"]:
        stages.append((stage["inner_start_s"], inner))
    stages.extend(((stage["trim_start_s"], "外圈修边"),
                   (stage["return_start_s"], "返航"), (docking["corridor_start_s"], "低速对接"),
                   (docking["charging_start_s"], "对接充电")))
    stage_start, stage_names = zip(*stages)
    phases = np.asarray(stage_names, dtype=object)[np.searchsorted(stage_start, frame_times_s, side="right") - 1]
    action_times = [action["time_s"] for action in actions]
    current = np.searchsorted(action_times, frame_times_s, side="right") - 1
    status = {"BRAKE": "正在刹停", "WAIT": "停车避让", "CLEAR_CONFIRM": "确认通行", "DETOUR": "绕行改道"}
    if stage.get("strategy") == "ordered-yard-coverage":
        for row in stage["route_intents"]:
            interval = (frame_times_s >= row["start_s"]) & (frame_times_s < row["end_s"])
            phases[interval] = row["label"]
    for i, index in enumerate(current):
        if index >= 0 and (label := status.get(actions[index]["mode"])):
            actor = actions[index]["blocked_by"]
            phases[i] = {"hedgehog":"刺猬让行", "dog":"小狗让行", "toy-truck":"视觉障碍避让"}.get(actor,label)
    return phases


class ProductMinimap:
    size = SIZE
    style = "legacy"
    still_frame = None

    def __init__(self, spec, trace, stage, actions):
        self.fps = trace.config.render.fps
        self.frame_count = trace.config.frame_count
        self.frame_times_s = np.arange(self.frame_count) / self.fps
        self.fade_start_s = stage["docking"]["reveal_start_s"] + 3.
        self.fade_end_s = self.fade_start_s + 2.
        self.phase = _phase_labels(stage, actions, self.frame_times_s)

        regions = resolve_regions(spec)
        mapped_surfaces = {"drivable", "grass"}
        if stage.get("perception"):
            # The observed prop can move from the cutting lawn onto the patio.
            mapped_surfaces.add("paving")
        footprint = tuple(xy for region in regions.regions if region.kind in mapped_surfaces
                          for xy in region.polygon_xy_m)
        projection = MapProjection.fit(footprint, MAP_SIZE)
        grid = build_target_grid(regions, .01)
        self.target_id = grid.target_id
        self.coverage = CoverageHistory(grid, trace.terrain, trace.cut_state, projection, MAP_SIZE)
        self.cut_fraction = 0.

        trajectory = trace.trajectory
        time = trajectory.time_s
        xy = np.column_stack([np.interp(self.frame_times_s, time, coordinate)
                              for coordinate in trajectory.position_m[:, :2].T])
        self.xy_px = projection.project(xy)
        self.yaw = np.interp(self.frame_times_s, time, trajectory.unwrapped_yaw)
        self.toy_updates = stage.get("perception", {}).get("map_updates", ())
        self.toy_times = np.asarray([row["time_s"] for row in self.toy_updates])
        self.toy_px = [projection.project((row["x_m"], row["y_m"])) for row in self.toy_updates]
        self.toy_uncertainty_px = [(row["radius_m"] + row["uncertainty_m"])*projection.pixels_per_m
                                   for row in self.toy_updates]
        animal_updates = stage.get("perception",{}).get("animal_map_updates",())
        self.animal_map = []
        for kind in ("dog","hedgehog"):
            samples = [row for row in animal_updates if row["kind"]==kind]
            if samples:
                self.animal_map.append((np.asarray([row["time_s"] for row in samples]),
                                        [projection.project((row["x_m"],row["y_m"])) for row in samples]))

        self.map_base = np.asarray(_map_base(regions, projection, stage["dock_pose"][:2])).reshape(-1, 3)
        self.map_rgb = self.map_base.copy().reshape(MAP_SIZE[1], MAP_SIZE[0], 3)
        self.trail = Image.new("L", MAP_SIZE)
        self.draw_trail = ImageDraw.Draw(self.trail)
        self.map_mask = Image.new("L", MAP_SIZE)
        ImageDraw.Draw(self.map_mask).rounded_rectangle((0, 0, MAP_SIZE[0]-1, MAP_SIZE[1]-1), radius=8, fill=255)
        self.empty = Image.new("RGBA", SIZE)
        self.panel = self.empty.copy()
        draw = ImageDraw.Draw(self.panel)
        draw.rounded_rectangle((0, 0, SIZE[0]-1, SIZE[1]-1), radius=13,
                               fill=(22, 33, 28, 246), outline=(140, 167, 148, 182))
        self.caption = _font(11)
        self.phase_font = _font(12)
        self.value = _font(25, bold=True)
        self.timer = _font(14, bold=True)
        draw.text((14, 18), "作业地图", font=_font(17, bold=True), fill=TEXT, anchor="lm")
        draw.text((298, 38), "目标已割", font=self.caption, fill=MUTED, anchor="rm")
        for left, color, label in ((14, CUT, "已割"), (64, GRASS, "未割"),
                                   (114, TRAIL, "轨迹"), (164, SOLID, "障碍")):
            if color == TRAIL:
                draw.line((left, 165, left+10, 165), fill=color, width=2)
            else:
                draw.rounded_rectangle((left, 161, left+9, 168), radius=2, fill=color)
            draw.text((left+15, 165), label, font=self.caption, fill=MUTED, anchor="lm")
        if self.toy_updates:
            draw.rounded_rectangle((213,160,223,169), radius=3, outline="#86D7F1", width=1)
            draw.text((228,165), "视觉", font=self.caption, fill=MUTED, anchor="lm")

    def frames(self):
        for i, time_s in enumerate(self.frame_times_s):
            self.cut_fraction, changed, strength = self.coverage.advance(time_s)
            if time_s >= self.fade_end_s:
                yield self.empty
                continue

            self.map_rgb.reshape(-1, 3)[changed] = np.rint(
                self.map_base[changed] * (1 - strength[:, None]) + np.asarray(CUT) * strength[:, None]
            ).astype(np.uint8)
            if i:
                self.draw_trail.line(_points(self.xy_px[i-1:i+1]), fill=255)
            map_layer = Image.fromarray(self.map_rgb)
            map_layer.paste(TRAIL, mask=self.trail)
            marker = mower_marker(self.xy_px[i], self.yaw[i])
            draw_map = ImageDraw.Draw(map_layer)
            seen = int(np.searchsorted(self.toy_times,time_s,side="right")-1)
            if seen >= 0:
                x, y = self.toy_px[seen]
                r = max(4.,self.toy_uncertainty_px[seen])
                draw_map.ellipse((x-r,y-r,x+r,y+r),outline="#86D7F1",width=2)
                draw_map.rounded_rectangle((x-4,y-3,x+4,y+3),radius=2,fill="#73C9E3",outline="#101A16")
            for stamps, positions in self.animal_map:
                last = int(np.searchsorted(stamps,time_s,side="right")-1)
                if last >= 0 and time_s-stamps[last] <= .30:
                    x,y = positions[last]
                    draw_map.polygon(((x,y-5),(x+5,y),(x,y+5),(x-5,y)),fill="#F5C36E",outline="#101A16")
            draw_map.polygon(_points(marker + (0., 1.)), fill="#101A16", width=3, outline="#101A16")
            draw_map.polygon(_points(marker), fill="#F2F7EB", outline="#263A31")
            draw_map.polygon(_points(marker[[0, 1, -1]]), fill="#DDF2D8")

            panel = self.panel.copy()
            panel.paste(map_layer, MAP_OFFSET, self.map_mask)
            draw = ImageDraw.Draw(panel)
            phase = self.phase[i]
            badge = TRAIL if phase in ("正在刹停", "停车避让", "确认通行", "绕行改道",
                                       "刺猬让行", "小狗让行", "视觉障碍避让") else CUT
            draw.ellipse((14, 35, 19, 40), fill=badge)
            draw.text((25, 37), phase, font=self.phase_font, fill=MUTED, anchor="lm")
            draw.text((298, 18), f"{self.cut_fraction:.1%}", font=self.value, fill=TEXT, anchor="rm")
            minutes, seconds = divmod(i // self.fps, 60)
            draw.text((298, 165), f"{minutes:02d}:{seconds:02d}", font=self.timer, fill=TEXT, anchor="rm")
            if time_s >= self.fade_start_s:
                fade = (time_s - self.fade_start_s) / (self.fade_end_s - self.fade_start_s)
                opacity = 1 - fade * fade * (3 - 2 * fade)
                panel.putalpha(panel.getchannel("A").point([round(n * opacity) for n in range(256)]))
            yield panel


def make_minimap(spec, trace, stage, actions, style="legacy"):
    if style == "legacy":
        return ProductMinimap(spec, trace, stage, actions)
    if style != "morning-yard":
        raise ValueError(f"unknown minimap style {style!r}")
    from morning_yard_map import FIELD, MorningYardMap

    regions = resolve_regions(spec)
    yard = [xy for r in regions.regions if r.kind in {"grass", "drivable"}
            for xy in r.polygon_xy_m]
    projection = MapProjection.fit(yard, FIELD)
    coverage = CoverageHistory(build_target_grid(regions, .01), trace.terrain,
                               trace.cut_state, projection, FIELD)
    return MorningYardMap(trace, stage, actions, regions, projection, coverage)


def render_minimap(run: Path, output: Path, case_id=CASE_ID, style="legacy"):
    spec, trace, verdict = load_episode(run, case_id)
    if not verdict["passed"]:
        raise ValueError("minimap requires a passing sealed episode")
    episode = run / "episodes" / case_id
    stage = read_json(episode / "continuous-course.json")
    actions = read_json(episode / "observation-action-log.json")["actions"]
    hud = make_minimap(spec, trace, stage, actions, style)
    if hud.target_id != verdict["metrics"]["target_id"]:
        raise ValueError("minimap uses a different target from the sealed episode")
    encode_minimap(hud, output, trace.state_id)


def encode_minimap(hud, output: Path, state_id):
    width, height = hud.size
    still = None
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=f".{output.stem}.", suffix=".mkv", dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pixel_format", "rgba", "-video_size", f"{width}x{height}", "-framerate", str(hud.fps),
               "-i", "pipe:0", "-an", "-c:v", "ffv1", "-threads", "2", "-pix_fmt", "bgra",
               "-g", str(hud.fps), str(temporary)]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                with encoder.stdin as picture:
                    for i, frame in enumerate(hud.frames()):
                        if i == hud.still_frame:
                            still = frame
                        picture.write(frame.tobytes())
            except BrokenPipeError:
                raise subprocess.CalledProcessError(encoder.wait(), command) from None
            if code := encoder.wait():
                raise subprocess.CalledProcessError(code, command)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)

    extras = {}
    if still is not None:
        snapshot = output.with_suffix(".png")
        still.save(snapshot)
        extras = {"style": hud.style, "still_frame": hud.still_frame, "still_sha256": hash_file(snapshot),
                  "fade_in_start_s": hud.fade_in_start_s, "fade_in_end_s": hud.fade_in_end_s}
    write_json(output.with_suffix(".json"), {
        "state_id": state_id,
        "sha256": hash_file(output),
        **extras,
        "width": width,
        "height": height,
        "frame_count": hud.frame_count,
        "first_frame": 0,
        "last_frame": hud.frame_count - 1,
        "fps": hud.fps,
        "target_id": hud.target_id,
        "final_coverage_percent": 100 * hud.cut_fraction,
        "fade_start_s": hud.fade_start_s,
        "fade_end_s": hud.fade_end_s,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--case-id", default=CASE_ID)
    parser.add_argument("--style", choices=("legacy", "morning-yard"), default="legacy",
                        help="morning-yard also saves a pre-fade PNG beside the lossless stream")
    parser.add_argument("--output", required=True, type=Path, help="FFV1/BGRA Matroska stream (.mkv)")
    args = parser.parse_args()
    if args.output.suffix != ".mkv":
        parser.error("--output must use the .mkv extension")
    render_minimap(args.run, args.output, args.case_id, args.style)


if __name__ == "__main__":
    main()
