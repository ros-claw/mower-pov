"""Compare the same onboard pose before and after the final perimeter lap."""

from math import ceil, floor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.cases.schema import read_json
from render_challenge import verified_frames
from render_enclosed import CASE_ID


def perimeter_pair(numeric, scratch, output, case_id=CASE_ID):
    _, trace, verdict = load_episode(numeric, case_id)
    if not verdict["passed"]:
        raise ValueError("a paired comparison requires a passing run")
    course = read_json(numeric/"episodes"/case_id/"continuous-course.json")
    traj, fps = trace.trajectory, trace.config.render.fps
    start = np.searchsorted(traj.time_s, course["trim_start_s"] - 1e-9)
    position = traj.position_m[start]
    yaw = traj.unwrapped_yaw[start]
    yaw_difference = np.arctan2(np.sin(traj.unwrapped_yaw - yaw),np.cos(traj.unwrapped_yaw - yaw))
    at_pose = ((np.linalg.norm(traj.position_m - position,axis=1) < .0005)
               & (abs(yaw_difference) < .0005))
    earliest = np.flatnonzero(at_pose & (traj.time_s < course["trim_start_s"])
                             & (traj.time_s > course["trim_start_s"] - 2.0))[0]
    before = ceil(traj.time_s[earliest]*fps - 1e-9)
    after = min(trace.config.frame_count-1, ceil(course["trim_done_s"]*fps) + 10)
    expected = (before,after)
    if not before/fps < course["trim_start_s"] < course["trim_done_s"] <= after/fps:
        raise ValueError("selected views do not bracket the actual perimeter lap")
    for index in expected:
        sample = np.searchsorted(traj.time_s,index/fps - 1e-9)
        if not at_pose[sample]:
            raise ValueError("source poses differ from the same closed-lap position")

    sheet = Image.new("RGB",(1330,485),"#14201a")
    draw = ImageDraw.Draw(sheet)
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font = ImageFont.truetype(font_path,23)
    title = ImageFont.truetype(font_path,36)
    draw.text((27,17),"同一机位｜连续修边一圈前后",font=title,fill="#e8f2ea")
    sources = []
    for index, (frame, title) in enumerate(zip(expected,("进修边圈前","完成整圈后"),strict=True)):
        folders = [base for base in scratch.glob("frames-*") if (base/f"frame-{frame:06d}.png").is_file()]
        folder, = folders
        source, = verified_frames(folder,(frame,))
        with Image.open(source) as photograph:
            sheet.paste(photograph.convert("RGB").resize((625,352),Image.Resampling.LANCZOS),(27+650*index,76))
        timestamp = f"{floor(frame/fps/60):02d}:{frame/fps%60:05.2f}"
        draw.text((27+650*index,437),f"{timestamp}   {title}",font=font,fill="#e8f2ea")
        sources.append({"frame":frame,"time_s":frame/fps,"raw_frame_sha256":hash_file(source)})
    path = output/"trim-before-after.jpg"
    sheet.save(path,quality=95,subsampling=0)
    write_json(output/"trim-before-after.json",{
        "state_id":trace.state_id,"frames":sources,"image_sha256":hash_file(path),
        "maximum_pose_difference_m":.0005,"maximum_yaw_difference_rad":.0005
    })
    return path
