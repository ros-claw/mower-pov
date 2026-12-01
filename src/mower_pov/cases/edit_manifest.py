"""Validate absolute frame edits against recorded simulation episodes."""

from dataclasses import dataclass
import re
from typing import Mapping, Sequence

CHAPTER_FRAMES = {
    "intro": 120, "H01": 420, "H02": 480, "H03": 360, "H04": 360,
    "H05": 360, "H06": 480, "H07": 360, "H08": 720, "verification": 180,
}
FPS = 30
_SHA256 = re.compile(r"[a-f0-9]{64}")
_SKIP_LABEL = re.compile(r"T\+([\d.]+) s → T\+([\d.]+) s")


@dataclass(frozen=True)
class EpisodeMedia:
    case_id: str
    state_id: str
    frame_count: int
    outcome: str


@dataclass(frozen=True)
class ClipSpec:
    section: str
    case_id: str
    state_id: str
    source_first: int
    source_stop: int
    timeline_first: int
    timeline_stop: int
    view: str = "onboard"
    label: str = ""


@dataclass(frozen=True)
class EditValidation:
    frame_count: int
    fps: int
    clips: tuple[ClipSpec, ...]


def edit_jump_label(first, stop):
    return f"T+{first / FPS:.2f} s → T+{stop / FPS:.2f} s"


def _jump_matches(label, previous_stop, next_first):
    match = _SKIP_LABEL.search(label)
    return match is not None and all(
        abs(float(seconds) - frame / FPS) <= .006
        for seconds, frame in zip(match.groups(), (previous_stop, next_first), strict=True)
    )


def validate_edit(clips: Sequence[ClipSpec], episodes: Mapping[str, EpisodeMedia]) -> EditValidation:
    order = list(CHAPTER_FRAMES)
    counts = dict.fromkeys(order, 0)
    cursor = 0
    prior = None
    prior_section = -1
    chapter_cases = {}
    combined = next((clip.case_id for clip in clips if clip.section == "H08"), None)
    opening = next((clip.case_id for clip in clips if clip.section == "intro"), None)
    rejects = 0
    for clip in clips:
        chapter = clip.section
        if chapter not in counts or order.index(chapter) < prior_section:
            raise ValueError("timeline chapters must follow their registered order")
        prior_section = order.index(chapter)
        bounds = (clip.source_first, clip.source_stop, clip.timeline_first, clip.timeline_stop)
        if (any(type(value) is not int for value in bounds) or
                clip.timeline_first != cursor or clip.timeline_stop <= cursor):
            raise ValueError("timeline contains frame gaps, overlaps, or invalid bounds")
        length = clip.timeline_stop - cursor
        case = episodes.get(clip.case_id)
        if (case is None or case.case_id != clip.case_id or case.state_id != clip.state_id or
                not _SHA256.fullmatch(clip.state_id) or
                not 0 <= clip.source_first < clip.source_stop <= case.frame_count):
            raise ValueError("missing or mismatched source episode, state, or frame bounds")
        if chapter in {"H08", "verification"} and clip.case_id != combined:
            raise ValueError("all task excerpts and overview must use the same H08 episode")
        if chapter in {"intro", "H01"} and clip.case_id != opening:
            raise ValueError("opening must use the same H01 episode")
        if chapter == "verification":
            if clip.view != "verification" or clip.source_first != case.frame_count - 1:
                raise ValueError("verification view must bind the final H08 state")
        elif clip.view != "onboard" or clip.source_stop - clip.source_first != length:
            raise ValueError("onboard frames must play at 1× for the entire timeline window")
        if chapter not in {"intro", "verification"} and not clip.case_id.startswith(chapter + "-"):
            raise ValueError("episode chapter prefix differs from its placement")
        if chapter in chapter_cases and chapter != "H05" and chapter_cases[chapter] != clip.case_id:
            raise ValueError("chapter switches episode")
        if chapter == "H05" and case.outcome == "SAFE_REJECTION":
            rejects += 1
            if length != 120 or "variant" not in clip.label.casefold():
                raise ValueError("H05 rejection requires a separately labeled variant")
        chapter_cases.setdefault(chapter, clip.case_id)
        if (prior and prior.case_id == clip.case_id and prior.view == clip.view == "onboard"
                and prior.source_stop != clip.source_first
                and not _jump_matches(clip.label, prior.source_stop, clip.source_first)):
            raise ValueError("time jump must be labeled with its two actual source times")
        counts[chapter] += length
        cursor = clip.timeline_stop
        prior = clip
    if counts != CHAPTER_FRAMES or rejects != 1:
        raise ValueError("timeline must contain each chapter's exact frame count and one H05 rejection")
    return EditValidation(cursor, FPS, tuple(clips))
