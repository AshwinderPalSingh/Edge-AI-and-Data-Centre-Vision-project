"""RGB evidence for an opposite-lane bypass, with no simulator-state inputs."""
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .behavior import rotation
from .geometry import Camera


BYPASS_SPEED = 2.25
HISTORY = 1.2
PROBE_SPACING = .27
MAX_AGE = .45
FEATURES = ("visible_pixels", "exposed_fraction", "crop", "width_pixels")
REGION_FEATURES = ("geometric", "single", "reach_m", "rgb_age_s")


def sigmoid(logits):
    return 1. / (1. + np.exp(-np.clip(logits, -30., 30.)))


def fit_logistic(design, labels):
    labels = np.asarray(labels, dtype=float)
    if set(labels) != {0., 1.} or len(design) != len(labels):
        raise ValueError("Logistic fitting requires examples of both outcomes")
    coefficients = np.zeros(design.shape[1])
    regularizer = np.eye(design.shape[1])
    regularizer[0, 0] = .1
    for _ in range(25):
        p = sigmoid(design @ coefficients)
        weights = np.maximum(p * (1. - p), 1e-6)
        update = np.linalg.solve(design.T @ (weights[:, None] * design) + regularizer,
                                 design.T @ (labels - p) - regularizer @ coefficients)
        coefficients += update
        if np.linalg.norm(update) < 1e-6:
            break
    return coefficients


def crop_bounds(width, height):
    margin = int(width * .26)
    return margin, int(height * .18), width - margin, int(height * .55)


@dataclass(frozen=True)
class View:
    stamp: float
    origin: np.ndarray
    yaw: float
    boxes: tuple
    cropped: bool

    @classmethod
    def from_observation(cls, data, origin, yaw):
        boxes = tuple((*item["box"], item["xy"][0]) for item in data["vehicles"]
                      if item.get("xy") is not None and item["confidence"] >= .17)
        return cls(data["stamp"], np.asarray(origin, dtype=float).copy(), float(yaw), boxes,
                   bool(data.get("traffic_crop", False)))


class Detectability:
    """Regularized logistic model fitted to independent target associations."""
    def __init__(self, coefficients, threshold=.5, region=None):
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.threshold = float(threshold)
        self.region = None if region is None else np.asarray(region, dtype=float)
        if (self.coefficients.shape != (1 + len(FEATURES),) or
                not np.isfinite(self.coefficients).all() or not 0. <= self.threshold <= 1.):
            raise ValueError("Invalid clearance model parameters")
        if self.region is not None and (self.region.shape != (2+len(REGION_FEATURES),) or
                                        not np.isfinite(self.region).all()):
            raise ValueError("Invalid temporal region model parameters")

    @classmethod
    def load(cls, path):
        document = json.loads(Path(path).read_text())
        if (document["schema"] != 1 or tuple(document["features"]) != FEATURES or
                tuple(document["region_features"]) != REGION_FEATURES + ("temporal",)):
            raise ValueError("Unsupported clearance model schema")
        return cls(document["coefficients"], document["threshold"], document["region_coefficients"])

    @staticmethod
    def design(features):
        pixels, visible, crop, width = np.asarray(features).T
        return np.column_stack((np.ones_like(pixels), np.log1p(pixels) / 5., visible, crop,
                                np.log1p(width) / 4.))

    def predict(self, features):
        probabilities = sigmoid(self.design(features) @ self.coefficients)
        return np.where(features[:, 1] > 0., probabilities, 0.)

    @classmethod
    def fit(cls, features, labels):
        return cls(fit_logistic(cls.design(features),labels))


def region_design(result, temporal=True):
    line=[1.,result["geometric"],result["single"],min(result["reach_m"],120.)/90.,
          min(result["rgb_age_s"],MAX_AGE)/MAX_AGE]
    if temporal:
        line.append(result["temporal"])
    return np.asarray(line)


def region_score(result, coefficients, *, temporal=True):
    if result["rgb_age_s"] is None or result["rgb_age_s"] > MAX_AGE or result["geometric"] <= 0.:
        return 0.
    return float(1. - sigmoid(region_design(result,temporal) @ coefficients))


def projected_box(camera, points):
    """Project the upright envelope of a compact car from its ground-plane centre."""
    corners = np.array([(x, y, z) for x in (-1.9, 1.9) for y in (-.9, .9) for z in (0., 1.5)])
    x = points[:, :1] + corners[:, 0] - camera.forward
    y = points[:, 1:] + corners[:, 1]
    z = camera.z - corners[:, 2]
    c, s = np.cos(camera.pitch), np.sin(camera.pitch)
    depth = c * x + s * z
    u = (camera.width + 1) / 2. - camera.focal * y / np.maximum(depth, .25)
    v = (camera.height + 1) / 2. + camera.focal * (c * z - s * x) / np.maximum(depth, .25)
    return np.column_stack((u.min(1), v.min(1), u.max(1), v.max(1))), np.all(depth > .25, axis=1)


def view_features(camera, points, view):
    local = (points - view.origin) @ rotation(view.yaw)
    bounds, in_front = projected_box(camera, local)
    x1, y1, x2, y2 = bounds.T
    width, height = x2 - x1, y2 - y1
    grid = (np.arange(5) + .5) / 5.
    u = x1[:, None, None] + width[:, None, None] * grid[None, :, None]
    v = y1[:, None, None] + height[:, None, None] * grid[None, None, :]
    visible = ((u >= 0.) & (u < camera.width) & (v >= 0.) & (v < camera.height))
    visible &= (in_front & (local[:, 0] < 98.))[:, None, None]
    for left, top, right, bottom, distance in view.boxes:
        # Avoid using candidates at the queried position as their own occluders.
        closer = (distance < local[:, 0] - 2.) & ((right - left) * (bottom - top) > 1.1 * width * height)
        visible &= ~(closer[:, None, None] & (u >= left) & (u <= right) & (v >= top) & (v <= bottom))
    exposure = visible.mean(axis=(1, 2))
    a, b, c, d = crop_bounds(camera.width, camera.height)
    crop = view.cropped & (x1 > a + 2.) & (x2 < c - 2.) & (y1 > b + 2.) & (y2 < d - 2.)
    return np.column_stack((width * height * exposure, exposure, crop, width))


@dataclass(frozen=True)
class PassQuery:
    """A fixed straight-road pass and plausible upstream actor positions."""
    origin: np.ndarray
    direction: np.ndarray
    opposing_offset: float
    first: float
    last_opposite: float
    finish: float
    oncoming_speed: float
    junction: float

    @property
    def deadline(self):
        # The query remains open through the return to the travel lane.
        return self.finish / BYPASS_SPEED

    @property
    def reach(self):
        return self.last_opposite + self.oncoming_speed * (self.last_opposite / BYPASS_SPEED + MAX_AGE)

    def hypotheses(self):
        cross = np.array([-self.direction[1], self.direction[0]])
        moving = np.linspace(self.first, self.reach, 16)
        # The return lane is occupied again at the end of the same trajectory.
        returning = np.linspace(self.last_opposite, self.finish + 2., 5)
        points = np.concatenate((self.origin + moving[:, None] * self.direction + self.opposing_offset * cross,
                                 self.origin + returning[:, None] * self.direction))
        speed = np.r_[np.full(len(moving), self.oncoming_speed), np.zeros(len(returning))]
        return points, speed


class Clearance:
    def __init__(self, model=None, camera=None):
        self.model = model
        self.camera = camera or Camera()
        self.history = deque(maxlen=60)

    def observe(self, data, origin, yaw):
        view = View.from_observation(data, origin, yaw)
        if self.history and view.stamp <= self.history[-1].stamp:
            return
        while self.history and view.stamp - self.history[0].stamp > HISTORY + MAX_AGE:
            self.history.popleft()
        self.history.append(view)

    def assess(self, query, now, occupied=False, *, propagate=True):
        points, speeds = query.hypotheses()
        views = []
        previous = float("inf")
        for view in reversed(self.history):
            age = now - view.stamp
            if 0. <= age <= HISTORY and previous - view.stamp >= PROBE_SPACING:
                historical = points + age * speeds[:, None] * query.direction if propagate else points
                views.append(view_features(self.camera, historical, view))
                previous = view.stamp
        freshest = now - self.history[-1].stamp if self.history else float("inf")
        usable = bool(views) and 0. <= freshest <= MAX_AGE
        single = temporal = geometric = 0.
        if usable:
            geometric = float(views[0][:, 1].mean())
        if usable and self.model is not None:
            probability = np.asarray([self.model.predict(features) for features in views])
            single = float(probability[0].mean())
            # Track confirmation needs two probes. The conservative cap keeps
            # repeated, correlated views from manufacturing high confidence.
            p_none, p_once = np.ones(len(points)), np.zeros(len(points))
            for p in probability:
                p_once = p_once * (1. - p) + p_none * p
                p_none *= 1. - p
            temporal = float(np.minimum(np.maximum(0., 1. - p_none - p_once), probability.max(axis=0)).mean())
        result = dict(geometric=geometric, single=single, temporal=temporal,probes=len(views),
                      rgb_age_s=float(freshest) if np.isfinite(freshest) else None,
                      reach_m=float(query.reach), duration_s=float(query.deadline))
        score = (region_score(result,self.model.region) if self.model is not None and
                 self.model.region is not None else temporal)
        side_ingress = query.reach + 4. >= query.junction
        state, reason = "unknown", "insufficient camera evidence"
        if occupied:
            state, reason = "occupied", "tracked conflict"
        elif not usable:
            reason = "stale or missing RGB"
        elif side_ingress:
            reason = "unchecked junction approach"
        elif self.model is None:
            reason = "missing fitted detectability model"
        elif temporal > 0. and score >= self.model.threshold:
            state, reason = "clear", "supported within modeled approach"
        return dict(result, state=state, reason=reason, score=score, junction_ingress=bool(side_ingress))
