"""Plot the historical and presentation packaging from evaluated Blender vertices."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, Polygon, Rectangle
import numpy as np

from mower_pov.final_closeout.geometry_audit import presentation_280_profile, research_408_profile

_OUTLINE = "#67757e"
_DRIVE = "#29485d"
_SWEEP = "#c9652e"
_GUARD = "#478575"


def _outline(points):
    xy = sorted(map(tuple, np.unique(np.round(points, 5), axis=0)))

    def profile(sequence):
        line = []
        for point in sequence:
            while len(line) > 1:
                a, b = line[-2], line[-1]
                if (b[0] - a[0]) * (point[1] - a[1]) > (b[1] - a[1]) * (point[0] - a[0]):
                    break
                line.pop()
            line.append(point)
        return line[:-1]

    return profile(xy) + profile(reversed(xy))


def _mesh_shape(ax, vertices, index, color, alpha, label=None):
    ax.add_patch(Polygon(_outline(vertices[:, index] * 1000), closed=True, facecolor=color,
                         edgecolor=color, alpha=alpha, linewidth=1.2, label=label))


def _bottom(ax, profile, mesh, details):
    width, length = np.array((profile.width_m, profile.length_m)) * 1000
    ax.add_patch(Rectangle((-width / 2, -length / 2), width, length, fill=False,
                           edgecolor=_OUTLINE, linestyle="--", label="碰撞包络"))
    _mesh_shape(ax, mesh["lower_housing"], [1, 0], _OUTLINE, .15, "下壳投影")
    ax.add_patch(Circle((0, 0), profile.blade_radius_m * 1000, color=_SWEEP, alpha=.29,
                        label="刀尖有效扫掠"))
    ax.add_patch(Circle((0, 0), profile.guard_radius_m * 1000, edgecolor=_GUARD, linestyle=":",
                        facecolor="none", linewidth=2., label="护罩外径"))
    for i, name in enumerate(("left", "right", "caster")):
        _mesh_shape(ax, mesh[f"wheel_{name}"], [1, 0], _DRIVE, .56, "实际轮体投影" if i == 0 else None)
    if len(profile.wheels) == 4:
        _mesh_shape(ax, mesh["wheel_front_roller"], [1, 0], _DRIVE, .56)
    if details:
        offset = profile.contact_half_spacing_m * 1000
        ax.scatter((-offset, offset), (profile.contact_x_m * 1000,) * 2, s=34, marker="s", color="#997239",
                   label="前进式充电触点", zorder=5)
        ax.text(0, -282, "刀盘直径 280 mm", color=_SWEEP, ha="center", fontsize=10)
    else:
        ax.text(0, -282, "刀盘直径 408 mm · 与轮体相交", color=_SWEEP, ha="center", fontsize=10)
    ax.axhline(0, color=_OUTLINE, lw=.7, alpha=.45)
    ax.axvline(0, color=_OUTLINE, lw=.7, alpha=.45)
    ax.set(xlim=(-254, 254), ylim=(-307, 270), aspect="equal", xlabel="横向 Y（mm，正值为左）",
           ylabel="纵向 X（mm，正值为前）")


def _section(ax, profile, mesh, details):
    for i, name in enumerate(("left", "right")):
        vertices = mesh[f"wheel_{name}"]
        near = vertices[abs(vertices[:, 0]) <= .004]
        _mesh_shape(ax, near, [1, 2], _DRIVE, .64, "驱动轮轴截面" if i == 0 else None)
    radius = profile.blade_radius_m * 1000
    zmin, zmax = np.asarray(profile.blade_z_m) * 1000
    ax.add_patch(Rectangle((-radius, zmin), 2 * radius, zmax - zmin, color=_SWEEP, alpha=.84,
                           label="刀尖扫掠截面"))
    shroud = profile.guard_radius_m * 1000
    low, high = np.asarray(profile.guard_z_m) * 1000
    for side in (-1., 1.):
        span = sorted((side * shroud, side * (shroud - 3.)))
        ax.add_patch(Rectangle((span[0], low), span[1] - span[0], high - low, color=_GUARD, alpha=.93,
                               label="护罩外缘" if side == 1. else None))
    for side in (-1., 1.):
        ax.axvline(side * profile.width_m * 500, color=_OUTLINE, linestyle="--", lw=1.)
    ax.axhline(0, color=_OUTLINE, linestyle="--", lw=1.)
    drive = profile.wheels[0]
    inner = (drive.center_m[1] - drive.half_width_m) * 1000
    ax.axvline(inner, color=_DRIVE, linestyle=":", lw=.9)
    if details:
        ax.annotate("护罩距轮胎 2.5 mm", xy=((shroud + inner) * .5, high), xytext=(-14, 108),
                    ha="center", arrowprops={"arrowstyle": "->", "color": _GUARD}, color=_GUARD)
        ax.annotate("刀尖名义 45 mm", xy=(0, (zmin + zmax) / 2), xytext=(-24, 22),
                    ha="center", arrowprops={"arrowstyle": "->", "color": _SWEEP}, color=_SWEEP)
    else:
        ax.annotate("刀尖与轮胎重叠 86 mm", xy=((inner + radius) * .5, (zmin + zmax) / 2), xytext=(19, 99),
                    ha="center", arrowprops={"arrowstyle": "->", "color": _SWEEP}, color=_SWEEP)
    ax.set(xlim=(-230, 230), ylim=(-12, 184), aspect="equal", xlabel="横向 Y（mm，正值为左）",
           ylabel="离地高度 Z（mm）")


def render(geometry):
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    entries = ((research_408_profile(), "U08 · 408 mm 研究档", False),
               (presentation_280_profile(), "U09 · 280 mm 演示档", True))
    for draw, filename, title, size in (
            (_bottom, "packaging-bottom", "下壳投影与刀盘扫掠", (10.3, 7.7)),
            (_section, "packaging-section", "驱动轮轴与有效刀尖平面", (11.6, 4.3))):
        figure, axes = plt.subplots(1, 2, figsize=size, layout="constrained")
        figure.suptitle(title, fontsize=16, fontweight="bold")
        for ax, (profile, label, details) in zip(axes, entries, strict=True):
            ax.set_title(label, fontsize=12)
            with np.load(geometry / f"{profile.id}-mesh.npz") as mesh:
                draw(ax, profile, mesh, details)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.13)
        handles, labels = axes[-1].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False, fontsize=9)
        figure.savefig(geometry / f"{filename}.png", dpi=190, facecolor="white")
        figure.savefig(geometry / f"{filename}.pdf", facecolor="white")
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    render(parser.parse_args().geometry)


if __name__ == "__main__":
    main()
