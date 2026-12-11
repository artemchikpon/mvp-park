"""Трекинг лиц: один проход человека мимо камеры = один трек = один вход.

Почему не хватает узнавания по лицу в каждом кадре: на реальной камере
(ночь, движение, поворот головы) похожесть одного и того же человека в
соседних кадрах в среднем ~0.3, а порог узнавания в галерее 0.65. Без
трекинга почти каждый кадр становился "новым посетителем" (на записи с
камеры парка: 6 человек -> 71 вход).

Трек — человек, которого камера видела в последние TRACK_MAX_GAP_S секунд.
Лицо в новом кадре продолжает трек, если оно рядом с прошлым положением
лица (в пределах TRACK_MAX_DISTANCE ширин лица) или похоже на лица трека
(сходство >= TRACK_SIMILARITY). Между соседними кадрами кандидатов мало,
поэтому здесь безопасен порог ниже, чем в галерее persons. Вход
засчитывается один раз на трек, когда лицо замечено в TRACK_MIN_HITS
кадрах (одиночные ложные срабатывания детектора не считаются) и выросло
хотя бы в TRACK_MIN_GROWTH раз — человек подошёл к камере. Кто стоит на
месте (охрана у ворот) или уходит спиной, не растёт и не считается: на
записях с камер парка 32 -> 19 входов при 15 реальных посетителях, днём
ни один посетитель не потерян.

Память недавних треков (apply_memory): человек, который долго стоит у
камеры (охрана у ворот), отворачивается больше чем на TRACK_MAX_GAP_S и
снова поворачивается — это новый трек. Подтверждённый новый трек не
считается входом, если его лица похожи на лица трека, который камера видела
за последние TRACK_MEMORY_S секунд (на записи с выхода: 29 -> 10 входов,
посетители не потерялись).

Кадры одной камеры могут обрабатывать разные реплики воркера (GPU и
CPU-подстраховка), поэтому треки лежат в Redis и меняются под блокировкой
на камеру. Время кадра берётся из ID сообщения Redis Stream (момент, когда
producer отправил кадр), а не из времени обработки.
"""

from __future__ import annotations

import base64
import json
import logging
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import redis

import redis_conn
from config import (
    TRACK_MAX_DISTANCE, TRACK_MAX_GAP_S, TRACK_MEMORY_EMBEDDINGS, TRACK_MEMORY_S,
    TRACK_MEMORY_SIMILARITY, TRACK_MIN_GROWTH, TRACK_MIN_HITS, TRACK_SIMILARITY,
)
from core.redis_keys import (
    FACE_TRACK_EMB_PREFIX, FACE_TRACK_RECENT_PREFIX, FACE_TRACKS_LOCK_PREFIX,
    FACE_TRACKS_PREFIX, FACE_TRACKS_SEQ_PREFIX,
)

log = logging.getLogger("worker")

# Сколько последних векторов лица хранить в треке для сравнения.
TRACK_EMBEDDINGS = 5
# Бонус к сходству, если лицо рядом с прошлым положением: при выборе
# между треками положение весит больше, чем пограничное сходство.
NEAR_BONUS = 0.3

LOCK_TTL_MS = 2000
LOCK_WAIT_S = 2.0
LOCK_RETRY_S = 0.005


class TrackLockTimeout(Exception):
    """Не дождались блокировки треков камеры."""


def _normed(emb) -> np.ndarray:
    v = np.asarray(emb, dtype=np.float32).ravel()
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _enc(v: np.ndarray) -> str:
    return base64.b64encode(np.asarray(v, dtype=np.float32).tobytes()).decode()


def _dec(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.float32)


@dataclass
class Track:
    id: int
    first_ts: float
    last_ts: float
    bbox: tuple[float, float, float, float]
    hits: int = 0
    counted: bool = False
    embs: list[np.ndarray] = field(default_factory=list)  # нормированные
    best_emb: np.ndarray | None = None                   # как от модели
    best_quality: float = -1.0
    first_width: float = 0.0   # ширина лица в первом кадре трека
    max_width: float = 0.0     # самое крупное лицо трека

    @property
    def growth(self) -> float:
        return self.max_width / self.first_width if self.first_width > 0 else 1.0

    def to_dict(self) -> dict:
        return {
            "id": self.id, "first_ts": self.first_ts, "last_ts": self.last_ts,
            "bbox": list(self.bbox), "hits": self.hits, "counted": self.counted,
            "embs": [_enc(e) for e in self.embs],
            "best_emb": None if self.best_emb is None else _enc(self.best_emb),
            "best_quality": self.best_quality,
            "first_width": self.first_width, "max_width": self.max_width,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Track":
        return cls(
            id=d["id"], first_ts=d["first_ts"], last_ts=d["last_ts"],
            bbox=tuple(d["bbox"]), hits=d["hits"], counted=d["counted"],
            embs=[_dec(e) for e in d["embs"]],
            best_emb=None if d["best_emb"] is None else _dec(d["best_emb"]),
            best_quality=d["best_quality"],
            first_width=d.get("first_width", 0.0), max_width=d.get("max_width", 0.0),
        )


@dataclass
class TrackState:
    next_id: int = 1
    tracks: list[Track] = field(default_factory=list)


@dataclass
class Detection:
    """Лицо в кадре, как его видит трекер."""
    bbox: tuple[float, float, float, float]
    embedding: np.ndarray
    score: float = 1.0


@dataclass
class Assignment:
    track: Track
    confirmed: bool          # трек только что набрал TRACK_MIN_HITS — пора считать вход
    repeat: bool = False     # ...но это человек из недавнего трека (apply_memory) — не считаем


def _center_width(bbox) -> tuple[float, float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, 1.0)


def _quality(det: Detection) -> float:
    """Чем крупнее и увереннее лицо, тем лучше его вектор для галереи."""
    return (det.bbox[2] - det.bbox[0]) * det.score


def update_tracks(state: TrackState, detections: list[Detection], ts: float,
                  max_gap_s: float = TRACK_MAX_GAP_S,
                  max_distance: float = TRACK_MAX_DISTANCE,
                  similarity: float = TRACK_SIMILARITY,
                  min_hits: int = TRACK_MIN_HITS,
                  min_growth: float | None = None) -> list[Assignment]:
    """Сопоставляет лица кадра с треками и обновляет state.

    Возвращает по Assignment на каждое лицо (в порядке detections).
    Чистая функция над state — без Redis, чтобы её было просто тестировать.
    min_growth по умолчанию — TRACK_MIN_GROWTH этого модуля (тесты подменяют).
    """
    if min_growth is None:
        min_growth = TRACK_MIN_GROWTH
    # Треки, которых давно не видели, больше не продолжаются.
    state.tracks = [t for t in state.tracks if ts - t.last_ts <= max_gap_s]

    normed = [_normed(d.embedding) for d in detections]

    # Все допустимые пары (лицо, трек) с оценкой; жадно берём лучшие,
    # каждое лицо и каждый трек — не больше одного раза за кадр.
    pairs = []
    for i, det in enumerate(detections):
        cx, cy, w = _center_width(det.bbox)
        for track in state.tracks:
            tx, ty, tw = _center_width(track.bbox)
            near = np.hypot(cx - tx, cy - ty) <= max_distance * max(w, tw)
            sim = max((float(e @ normed[i]) for e in track.embs), default=-1.0)
            if near or sim >= similarity:
                pairs.append((sim + (NEAR_BONUS if near else 0.0), i, track))
    pairs.sort(key=lambda p: p[0], reverse=True)

    matched: dict[int, Track] = {}
    used_tracks: set[int] = set()
    for _, i, track in pairs:
        if i in matched or track.id in used_tracks:
            continue
        matched[i] = track
        used_tracks.add(track.id)

    result = []
    for i, det in enumerate(detections):
        track = matched.get(i)
        if track is None:
            track = Track(id=state.next_id, first_ts=ts, last_ts=ts, bbox=det.bbox)
            state.next_id += 1
            state.tracks.append(track)
        # Кадры одной камеры могут прийти не по порядку (разные реплики):
        # время трека только растёт.
        track.last_ts = max(track.last_ts, ts)
        track.bbox = tuple(float(x) for x in det.bbox)
        track.hits += 1
        width = float(det.bbox[2] - det.bbox[0])
        if track.first_width <= 0:
            track.first_width = width
        track.max_width = max(track.max_width, width)
        track.embs = (track.embs + [normed[i]])[-TRACK_EMBEDDINGS:]
        q = _quality(det)
        if q > track.best_quality:
            track.best_quality = q
            track.best_emb = np.asarray(det.embedding, dtype=np.float32).ravel()
        confirmed = (not track.counted and track.hits >= min_hits
                     and track.growth >= min_growth)
        if confirmed:
            track.counted = True
        result.append(Assignment(track=track, confirmed=confirmed))
    return result


# ── хранение в Redis ─────────────────────────────────────────────────────────

def _state_key(camera_id: int) -> str:
    return f"{FACE_TRACKS_PREFIX}:{camera_id}"


def _lock_key(camera_id: int) -> str:
    return f"{FACE_TRACKS_LOCK_PREFIX}:{camera_id}"


def _seq_key(camera_id: int) -> str:
    return f"{FACE_TRACKS_SEQ_PREFIX}:{camera_id}"


def load_state(camera_id: int) -> TrackState:
    raw = redis_conn.r.get(_state_key(camera_id))
    if not raw:
        # Треки истекли (камера долго без людей), но номера продолжаются:
        # по номеру трека в Redis лежит его память (apply_memory).
        seq = redis_conn.r.get(_seq_key(camera_id))
        return TrackState(next_id=int(seq) + 1 if seq else 1)
    d = json.loads(raw)
    return TrackState(next_id=d["next_id"], tracks=[Track.from_dict(t) for t in d["tracks"]])


def save_state(camera_id: int, state: TrackState) -> None:
    payload = json.dumps({"next_id": state.next_id,
                          "tracks": [t.to_dict() for t in state.tracks]})
    # Камера без людей: треки сами исчезнут из Redis.
    ttl = max(int(TRACK_MAX_GAP_S * 2) + 10, 10)
    with redis_conn.r.pipeline(transaction=False) as pipe:
        pipe.set(_state_key(camera_id), payload, ex=ttl)
        pipe.set(_seq_key(camera_id), state.next_id - 1)
        pipe.execute()


# ── память недавних треков ───────────────────────────────────────────────────

def _recent_key(camera_id: int) -> str:
    return f"{FACE_TRACK_RECENT_PREFIX}:{camera_id}"


def _emb_key(camera_id: int, track_id: int) -> str:
    return f"{FACE_TRACK_EMB_PREFIX}:{camera_id}:{track_id}"


def _is_repeat(camera_id: int, track: Track, ts: float, memory_s: float, similarity: float) -> bool:
    """Похож ли трек на другой трек камеры за последние memory_s секунд."""
    r = redis_conn.r
    own = np.stack(track.embs)
    for raw_id in r.zrangebyscore(_recent_key(camera_id), ts - memory_s, "+inf"):
        other_id = int(raw_id)
        if other_id == track.id:
            continue
        rows = r.lrange(_emb_key(camera_id, other_id), 0, -1)
        if not rows:
            continue
        other = np.stack([np.frombuffer(x, dtype=np.float16).astype(np.float32) for x in rows])
        if float((own @ other.T).max()) >= similarity:
            return True
    return False


def apply_memory(camera_id: int, assignments: list[Assignment], ts: float,
                 memory_s: float = TRACK_MEMORY_S,
                 similarity: float = TRACK_MEMORY_SIMILARITY,
                 keep: int = TRACK_MEMORY_EMBEDDINGS) -> None:
    """Отмечает repeat у подтверждённых треков, похожих на недавние, и
    запоминает лица подтверждённых треков. Вызывать под camera_tracks().

    Хранится только в Redis: список векторов (float16) на трек и zset
    "трек -> когда видели последний раз"; всё старше memory_s удаляется.
    """
    if memory_s <= 0:
        return
    r = redis_conn.r
    recent = _recent_key(camera_id)
    r.zremrangebyscore(recent, "-inf", f"({ts - memory_s}")

    with r.pipeline(transaction=False) as pipe:
        for a in assignments:
            track = a.track
            if a.confirmed:
                if _is_repeat(camera_id, track, ts, memory_s, similarity):
                    a.confirmed, a.repeat = False, True
                new = track.embs          # все накопленные лица трека
            elif track.counted:
                new = track.embs[-1:]     # трек уже в памяти — добавляем свежее лицо
            else:
                continue                  # ещё не подтверждён (возможно, ложное срабатывание)
            key = _emb_key(camera_id, track.id)
            pipe.rpush(key, *[np.asarray(e, dtype=np.float16).tobytes() for e in new])
            pipe.ltrim(key, -keep, -1)
            pipe.expire(key, int(memory_s + TRACK_MAX_GAP_S) + 10)
            pipe.zadd(recent, {str(track.id): track.last_ts})
        pipe.expire(recent, int(memory_s + TRACK_MAX_GAP_S) + 10)
        pipe.execute()


def _release(key: str, token: str) -> None:
    """Снимает блокировку, только если она всё ещё наша (WATCH/MULTI —
    без Lua, работает и в fakeredis)."""
    try:
        with redis_conn.r.pipeline() as pipe:
            pipe.watch(key)
            current = pipe.get(key)
            if current is not None and current.decode() == token:
                pipe.multi()
                pipe.delete(key)
                pipe.execute()
            else:
                pipe.unwatch()
    except redis.exceptions.WatchError:
        pass
    except redis.exceptions.RedisError:
        log.warning("Не удалось снять блокировку треков %s", key)


@contextmanager
def camera_tracks(camera_id: int):
    """Треки камеры под блокировкой: читаем, меняем, сохраняем.

        with camera_tracks(cam_id) as state:
            update_tracks(state, detections, ts)
    """
    key, token = _lock_key(camera_id), uuid.uuid4().hex
    deadline = time.monotonic() + LOCK_WAIT_S
    while not redis_conn.r.set(key, token, nx=True, px=LOCK_TTL_MS):
        if time.monotonic() > deadline:
            raise TrackLockTimeout(f"треки камеры {camera_id} заняты дольше {LOCK_WAIT_S} с")
        time.sleep(LOCK_RETRY_S)
    try:
        state = load_state(camera_id)
        yield state
        save_state(camera_id, state)
    finally:
        _release(key, token)


def unmark_counted(camera_id: int, track_id: int) -> None:
    """Вход по треку не записался в БД — разрешаем засчитать его на
    следующем кадре этого трека."""
    try:
        with camera_tracks(camera_id) as state:
            for t in state.tracks:
                if t.id == track_id:
                    t.counted = False
    except (TrackLockTimeout, redis.exceptions.RedisError):
        log.warning("Не удалось вернуть трек %s камеры %s к подсчёту", track_id, camera_id)
