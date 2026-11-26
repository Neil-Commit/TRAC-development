"""Spatial association between the assigned AprilTag and ONE detected person (pure geometry, no I/O).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence, Tuple

from .human_pose import HIPS, SHOULDERS, PersonPose

# (start, end) of the region along shoulder-midpoint (0.0) to hip-midpoint (1.0), in torso lengths.
MOUNT_SPAN = {"torso": (0.0, 1.0), "chest": (0.0, 0.5), "belt": (0.8, 1.2)}
MIN_HALF_WIDTH_TORSO = 0.35
MIN_TORSO_LENGTH_PX = 4.0

Point = Tuple[float, float]


class AssociationStatus(str, Enum):
    ASSOCIATED = "ASSOCIATED"    # exactly one person passes
    AMBIGUOUS = "AMBIGUOUS"      # two or more people pass
    NO_MATCH = "NO_MATCH"        # people were detected but none passes
    NO_PEOPLE = "NO_PEOPLE"      # no person detected


@dataclass(frozen=True)
class MountRegion:
    center: Point
    axis: Point              
    half_length: float       
    half_width: float        
    torso_length: float     

    def corners(self) -> Tuple[Point, Point, Point, Point]:
        ux, uy = self.axis
        px, py = -uy, ux
        cx, cy = self.center
        pts = []
        for a, b in ((-1, -1), (-1, 1), (1, 1), (1, -1)):
            pts.append((cx + a * self.half_length * ux + b * self.half_width * px,
                        cy + a * self.half_length * uy + b * self.half_width * py))
        return tuple(pts)  


@dataclass(frozen=True)
class AssociationResult:
    status: AssociationStatus
    person_index: Optional[int]              
    passing: Tuple[int, ...]                  
    scores: Tuple[Optional[float], ...]     
    not_scorable: int                         
    reason: str


def _mid(person: PersonPose, names: Sequence[str], min_vis: float) -> Optional[Point]:
    pts = [(lm.x, lm.y) for n in names if (lm := person.visible(n, min_vis)) is not None]
    if not pts:
        return None
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def _width(person: PersonPose, names: Sequence[str], min_vis: float) -> float:
    a, b = (person.visible(n, min_vis) for n in names)
    return math.hypot(a.x - b.x, a.y - b.y) if a is not None and b is not None else 0.0


def mount_region(person: PersonPose, mount: str, min_visibility: float) -> Optional[MountRegion]:
    """The region where this person's tag is expected, or None if shoulders AND hips are not visible."""
    shoulders = _mid(person, SHOULDERS, min_visibility)
    hips = _mid(person, HIPS, min_visibility)
    if shoulders is None or hips is None:
        return None
    dx, dy = hips[0] - shoulders[0], hips[1] - shoulders[1]
    length = math.hypot(dx, dy)
    if length < MIN_TORSO_LENGTH_PX:
        return None
    axis = (dx / length, dy / length)
    start, end = MOUNT_SPAN[mount]
    mid = (start + end) / 2
    center = (shoulders[0] + dx * mid, shoulders[1] + dy * mid)
    body_width = max(_width(person, SHOULDERS, min_visibility), _width(person, HIPS, min_visibility))
    return MountRegion(
        center=center, axis=axis, half_length=(end - start) / 2 * length,
        half_width=max(0.5 * body_width, MIN_HALF_WIDTH_TORSO * length), torso_length=length,
    )


def outside_distance(point: Point, region: MountRegion) -> float:
    """Distance of ``point`` outside the region in torso lengths (0 when inside)."""
    vx, vy = point[0] - region.center[0], point[1] - region.center[1]
    along = vx * region.axis[0] + vy * region.axis[1]
    across = -vx * region.axis[1] + vy * region.axis[0]
    out_a = max(abs(along) - region.half_length, 0.0)
    out_b = max(abs(across) - region.half_width, 0.0)
    return math.hypot(out_a, out_b) / region.torso_length


def associate_tag_to_person(tag_center: Point, people: Sequence[PersonPose], mount: str, margin: float,
                            min_visibility: float) -> AssociationResult:
    """Decide which (if any) single person the tag belongs to. See the module docstring for the policy."""
    if not people:
        return AssociationResult(AssociationStatus.NO_PEOPLE, None, (), (), 0, "no person detected")
    scores = []
    for person in people:
        region = mount_region(person, mount, min_visibility)
        scores.append(None if region is None else outside_distance(tag_center, region))
    passing = tuple(i for i, s in enumerate(scores) if s is not None and s <= margin)
    not_scorable = sum(1 for s in scores if s is None)
    if len(passing) == 1:
        return AssociationResult(AssociationStatus.ASSOCIATED, passing[0], passing, tuple(scores), not_scorable,
                                 "assigned tag is on exactly one person")
    if len(passing) > 1:
        return AssociationResult(AssociationStatus.AMBIGUOUS, None, passing, tuple(scores), not_scorable,
                                 f"ambiguous: the assigned tag is within the mount region of {len(passing)} people")
    if not_scorable == len(people):
        reason = "no detected person has both shoulders and hips visible"
    else:
        reason = "the assigned tag is not on any detected person"
    return AssociationResult(AssociationStatus.NO_MATCH, None, (), tuple(scores), not_scorable, reason)
