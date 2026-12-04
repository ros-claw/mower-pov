"""Render the U04 timed feature and rigid-camera edition from one sealed simulation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

from mower_pov.audio import synthesize_audio
from mower_pov.cache import load_bundle
from mower_pov.cases.evidence import hash_file, load_episode, write_json
from mower_pov.cases.render_failure import _bundle
from mower_pov.cases.schema import read_json
from mower_pov.rendering.driver import RenderRequest, render_frames
from package_continuous import _picture_timing
from render_challenge import verified_frames

CASE_ID = "U04-product-mission"
FPS = 30
SAMPLES_PER_FRAME = 1600


@dataclass(frozen=True)
class Section:
    title: str
    source_first: int
    source_stop: int
    output_frames: int

    @property
    def source_frames(self):
        return self.source_stop - self.source_first

    def images(self):
        return (self.source_first + index*self.source_frames//self.output_frames
                for index in range(self.output_frames))


def make_edit(stage,dog,hedge,frames):
    """Budget only long, noncritical traversals. Stop, retreat and latch play in real time."""
    def to_frame(time):
        return round(time * FPS)

    end = frames / FPS
    work,primary = stage["work_start_s"],stage["primary_stop_s"]
    docking = stage["docking"]
    intro_end = min(work,stage["undock_s"]+3.55)
    dog = (max(work,dog[0]),min(primary,dog[1]))
    hedge = (max(dog[1],hedge[0]),min(primary,hedge[1]))
    active = ((work,dog[0]),(dog[1],hedge[0]),(hedge[1],primary))
    active_seconds = sum(b-a for a,b in active)
    remaining = 76. - (dog[1]-dog[0]) - (hedge[1]-hedge[0])
    desired_rate = max(1.,active_seconds / max(20.,remaining))
    raw = [
        ("停靠与倒出",0.,intro_end,None),
        ("转向驶入草坪",intro_end,work,6.4),
        ("内部主扫",*active[0],(active[0][1]-active[0][0])/desired_rate),
        ("小狗横穿",*dog,None),
        ("继续内部主扫",*active[1],(active[1][1]-active[1][0])/desired_rate),
        ("刺猬停留与改道",*hedge,None),
        ("延期受阻行，继续其他区域",*active[2],(active[2][1]-active[2][0])/desired_rate),
        ("回访并补割",primary,stage["inner_start_s"],15.5),
        ("内边修边",stage["inner_start_s"],stage["trim_start_s"],20.),
        ("外边连续修一圈",stage["trim_start_s"],stage["return_start_s"],25.),
        ("刀盘停转后返回",stage["return_start_s"],docking["corridor_start_s"],12.2),
        ("低速对接",docking["corridor_start_s"],docking["reveal_start_s"],None),
        ("结尾全景",docking["reveal_start_s"],end,None),
    ]
    sections = []
    for name,first,stop,target in raw:
        a,b = to_frame(first),to_frame(stop)
        if b > a:
            duration = b-a if target is None else min(b-a,max(1,to_frame(target)))
            sections.append(Section(name,a,b,duration))
    if sections[-1].source_stop != frames or not all(
            a.source_stop == b.source_first for a,b in zip(sections,sections[1:])):
        raise ValueError("the edit does not cover one uninterrupted simulation timeline")
    return tuple(sections)


def _timings(episode,stage):
    actions = read_json(episode/"observation-action-log.json")["actions"]
    def first_brake(actor):
        return next(row["time_s"] for row in actions if row["mode"]=="BRAKE" and row["blocked_by"]==actor)
    dog = first_brake("dog")
    resumed = next(row["time_s"] for row in actions if row["mode"]=="RESUME" and row["time_s"] > dog)
    hedge = first_brake("hedgehog")
    return (dog-1.15,resumed+2.1),(hedge-1.35,stage["deferral"]["time_s"]+4.)


def _partition(frames, devices):
    for i,device in enumerate(devices):
        yield device,frames[len(frames)*i//len(devices):len(frames)*(i+1)//len(devices)]


def _render(bundle,indices,blender,scratch,tag,devices=(0,1,2,3)):
    def shard(pair):
        device,frames = pair
        folder = scratch/f"{tag}-{device}"
        result = render_frames(RenderRequest(bundle,tuple(frames),"continuous",folder,blender,
                                             device="OPTIX",gpu_index=device,deep_focus=True,png_only=True))
        if result.failed_frames or result.produced_frames != tuple(frames):
            raise RuntimeError(f"incomplete U04 render {folder}. See {result.worker_log}")
        sources = dict(zip(frames,verified_frames(folder,frames),strict=True))
        print(f"{tag} GPU {device}: verified {len(sources)} pictures",flush=True)
        return folder,sources
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        jobs = [item for item in _partition(indices,devices) if len(item[1])]
        chunks = list(pool.map(shard,jobs))
    return [folder for folder,_ in chunks],{key:value for _,images in chunks for key,value in images.items()}


def _timestamp(frames):
    ms = round(frames*1000/FPS)
    seconds,ms = divmod(ms,1000)
    minutes,seconds = divmod(seconds,60)
    hours,minutes = divmod(minutes,60)
    return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"


def _subtitles(path,sections):
    captions = []
    cursor = 0
    for i,stage in enumerate(sections,1):
        stop = cursor+stage.output_frames
        speed = stage.source_frames/stage.output_frames
        rate = f" · {speed:.1f}×" if speed > 1.05 else ""
        captions.append(f"{i}\n{_timestamp(cursor)} --> {_timestamp(min(stop,cursor+6*FPS))}\n{stage.title}{rate}\n")
        cursor = stop
    path.write_text("\n".join(captions),encoding="utf-8")


def _audio_edit(wav,sections,destination):
    parts = []
    for i,row in enumerate(sections):
        rate = row.source_frames/row.output_frames
        filters = [f"atrim=start_sample={row.source_first*SAMPLES_PER_FRAME}:end_sample={row.source_stop*SAMPLES_PER_FRAME}",
                   "asetpts=PTS-STARTPTS"]
        while rate > 2.:
            filters.append("atempo=2")
            rate /= 2.
        if rate > 1.000001:
            filters.append(f"atempo={rate:.10f}")
        filters.extend(("apad",f"atrim=end_sample={row.output_frames*SAMPLES_PER_FRAME}"))
        parts.append("[0:a]"+",".join(filters)+f"[a{i}]")
    parts.append("".join(f"[a{i}]" for i in range(len(sections))) + f"concat=n={len(sections)}:v=0:a=1[out]")
    subprocess.run(["ffmpeg","-nostdin","-v","error","-xerror","-y","-i",str(wav),
                    "-filter_complex",";".join(parts),"-map","[out]","-c:a","pcm_s16le",str(destination)],check=True)


def _encode(destination,sections,sources,source_wav):
    destination.parent.mkdir(parents=True,exist_ok=True)
    subtitles = destination.with_suffix(".srt")
    _subtitles(subtitles,sections)
    indices = tuple(index for row in sections for index in row.images())
    with TemporaryDirectory(prefix=".u04-encoding-",dir=destination.parent) as temp:
        stage = Path(temp)
        pcm = stage/"audio.wav"
        _audio_edit(source_wav,sections,pcm)
        for i,frame in enumerate(indices):
            (stage/f"{i:06d}.png").symlink_to(sources[frame].resolve())
        color = ("format=gbrp,zscale=matrixin=gbr:transferin=iec61966-2-1:"
                 "primariesin=709:rangein=full:matrix=709:transfer=709:primaries=709:range=limited,format=yuv420p")
        movie = stage/"out.mp4"
        subprocess.run([
            "ffmpeg","-nostdin","-v","error","-xerror","-framerate",str(FPS),"-i",str(stage/"%06d.png"),
            "-i",str(pcm),"-i",str(subtitles),"-map","0:v:0","-map","1:a:0","-map","2:s:0",
            "-vf",color,"-filter_threads","4","-threads:v","8","-c:v","libx264","-preset","fast","-crf","18",
            "-color_primaries","bt709","-color_trc","bt709","-colorspace","bt709","-color_range","tv",
            "-c:a","aac","-b:a","224k","-c:s","mov_text","-metadata:s:s:0","language=zho",
            "-movflags","+faststart",str(movie)],check=True)
        timing = _picture_timing(movie,len(indices))
        decoded = subprocess.check_output([
            "ffmpeg","-nostdin","-v","error","-xerror","-threads","6","-i",str(movie),
            "-map","0:v:0","-map","0:a:0","-threads:v","1","-c:v","rawvideo","-c:a","pcm_s16le",
            "-f","streamhash","-hash","SHA256","-"],text=True)
        if len(decoded.splitlines()) != 2:
            raise RuntimeError("video/audio stream decode did not finish")
        destination.with_suffix(".decode.sha256").write_text(decoded,encoding="ascii")
        movie.replace(destination)
    return {**timing,"sha256":hash_file(destination),"file":destination.name,
            "duration_s":len(indices)/FPS,"sections":[asdict(row) for row in sections]}


def _keyframes(stage,dog,hedge,last):
    return {0:"桩上待命",round((stage["undock_s"]+2.3)*FPS):"倒出充电桩",
            round((dog[0]+2.8)*FPS):"小狗进场",round((hedge[0]+5.)*FPS):"等待刺猬",
            round((stage["deferral"]["time_s"]+2.)*FPS):"保留受阻行并撤离",
            round((stage["inner_start_s"]+6.)*FPS):"内边修边",round((stage["trim_start_s"]+7.)*FPS):"外边修边",
            round((stage["docking"]["corridor_start_s"]+3.)*FPS):"低速对接",
            round((stage["docking"]["reveal_start_s"]+6.)*FPS):"镜头升离机身",last-1:"全庭院全景"}


def _sheet(sources,labels,path):
    canvas = Image.new("RGB",(1300,1040),"#17231d")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",18)
    for i,(frame,title) in enumerate(sorted(labels.items())):
        x,y = 9+(i%3)*430,8+(i//3)*257
        with Image.open(sources[frame]) as img:
            canvas.paste(img.convert("RGB").resize((415,233),Image.Resampling.LANCZOS),(x,y))
        draw.text((x,y+233),f"{title}   仿真 {_timestamp(frame)[:-4]}",fill="#ecf5ef",font=font)
    canvas.save(path,quality=93)


def _render_product(args):
    spec,trace,verdict = load_episode(args.run,CASE_ID)
    if not verdict["passed"]:
        raise ValueError("film requires a passing sealed U04 mission")
    episode = args.run/"episodes"/CASE_ID
    stage = read_json(episode/"continuous-course.json")
    dog,hedge = _timings(episode,stage)
    frame_count = trace.config.frame_count
    edit = make_edit(stage,dog,hedge,frame_count)
    target = args.output
    target.mkdir(parents=True,exist_ok=True)
    args.scratch.mkdir(parents=True,exist_ok=True)
    camera = {"dock_pose":stage["dock_pose"],"undock_s":stage["undock_s"],**stage["docking"]}
    cine = _bundle(spec,trace,target/"state",product={**camera,"camera_edition":"cinematic"})
    labels = _keyframes(stage,dog,hedge,frame_count)
    # A short continuous preview of actual undocking is reused by the final edit.
    pre_frames = tuple(range(round(stage["undock_s"]*FPS)-20,round(stage["undock_s"]*FPS)+60))
    assert len(pre_frames)>0
    first = sorted(set(labels)|set(pre_frames))
    ledgers,sources = _render(cine,first,args.blender,args.scratch,"priority")
    _sheet(sources,labels,target/"U04-contact-sheet.jpg")
    write_json(target/"U04-keyframes.json",[
        {"frame":frame,"title":title,"sha256":hash_file(sources[frame])} for frame,title in sorted(labels.items())])
    wav = synthesize_audio(load_bundle(cine),target/"timeline.wav")
    _encode(target/"preview"/"U04-undock-preview.mp4",
            (Section("倒出充电桩",pre_frames[0],pre_frames[-1]+1,len(pre_frames)),),sources,wav)
    if args.preview:
        return

    shots = sorted({frame for row in edit for frame in row.images()}-set(sources))
    more,full_sources = _render(cine,shots,args.blender,args.scratch,"feature")
    sources.update(full_sources)
    ledgers.extend(more)
    pov = _bundle(spec,trace,target/"state",product={**camera,"camera_edition":"onboard"})
    pov_edit = edit[:-1]
    first_cut = (stage["undock_s"]+2.6)*FPS
    pov_opening = sorted({frame for row in pov_edit for frame in row.images() if frame < first_cut})
    more,pov_sources = _render(pov,pov_opening,args.blender,args.scratch,"onboard")
    ledgers.extend(more)
    variants = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        feature = pool.submit(_encode,target/"film"/"U04-Challenge-v3.mp4",edit,sources,wav)
        onboard = pool.submit(_encode,target/"film"/"U04-Onboard.mp4",pov_edit,{**sources,**pov_sources},wav)
        variants["cinematic"] = feature.result()
        variants["onboard"] = onboard.result()
    evidence = target/"render-ledgers"
    for ledger in ledgers:
        folder = evidence/ledger.name
        folder.mkdir(parents=True,exist_ok=True)
        for name in ("request.json","frames.jsonl"):
            (folder/name).write_bytes((ledger/name).read_bytes())
    write_json(target/"film-manifest.json",{"state_id":trace.state_id,"source_frames":frame_count,
               "variants":variants,"ledgers":{str(p.relative_to(target)):hash_file(p) for p in evidence.glob("*/*")}})
    print(target/"film-manifest.json",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("run","output","scratch","blender"):
        parser.add_argument("--"+option,type=Path,required=True)
    parser.add_argument("--preview",action="store_true")
    _render_product(parser.parse_args())


if __name__ == "__main__":
    main()
