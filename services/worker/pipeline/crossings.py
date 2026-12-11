"""Обработка одного кадра: лица -> трек -> идентификация -> событие пересечения.

Лица кадра сначала связываются с треками (pipeline/tracking.py): один проход
человека мимо камеры — один трек, и вход по треку засчитывается один раз.
Если подтверждённый трек похож на недавний трек этой камеры (человек стоит у
ворот и то отворачивается, то поворачивается), вход не считается — память
треков. Галерея persons и cooldown дальше отсекают повторный вход того же
человека позже.

Несколько реплик воркера читают общий стрим, поэтому треки и cooldown-метки
("этого человека на этой камере уже посчитали") хранятся в Redis.
"""

import logging
import time
import uuid
from collections import Counter

import cv2
import numpy as np
import redis

from pipeline import camera_cache
from pipeline import tracking
import redis_conn
from core import perf
from core.redis_keys import CROSSING_COOLDOWN_PREFIX
from db.stats_service import log_crossing
from recognition.face_engine import extract_faces
from recognition.face_storage import FaceStoragePG
from config import CROSSING_COOLDOWN_SECONDS

log = logging.getLogger("worker")

# FaceStoragePG ничего не подключает в конструкторе (сессии открываются
# лениво внутри identify()), поэтому безопасно создавать на уровне модуля.
storage = FaceStoragePG()

stats = perf.get("worker")

_RELEASE_IF_OWNER = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('del', KEYS[1])
end
return 0
"""


# ── cooldown ─────────────────────────────────────────────────────────────────

def cooldown_key(camera_id: int, person_id: int) -> str:
    return f"{CROSSING_COOLDOWN_PREFIX}:{camera_id}:{person_id}"


def already_counted_recently(camera_id: int, person_id: int, reserve: bool = True) -> bool:
    """Проверяет cooldown.

    reserve=True — заодно ставит метку (удобно для прямых вызовов).
    process_frame использует reserve=False и резервирует метку отдельно,
    чтобы снять её, если запись в БД не удалась.
    """
    if redis_conn.r.exists(cooldown_key(camera_id, person_id)):
        return True
    if reserve:
        return reserve_cooldown(camera_id, person_id) is None
    return False


def reserve_cooldown(camera_id: int, person_id: int) -> str | None:
    """Атомарно (SET NX) резервирует cooldown и возвращает token владельца,
    либо None, если метку уже поставил кто-то другой."""
    token = uuid.uuid4().hex
    if redis_conn.r.set(cooldown_key(camera_id, person_id), token,
                        ex=CROSSING_COOLDOWN_SECONDS, nx=True):
        return token
    return None


def release_cooldown(camera_id: int, person_id: int, token: str) -> None:
    """Удаляет cooldown, только если ключ всё ещё принадлежит этой попытке."""
    key = cooldown_key(camera_id, person_id)
    try:
        redis_conn.r.eval(_RELEASE_IF_OWNER, 1, key, token)
    except redis.exceptions.RedisError:
        log.warning("Не удалось освободить cooldown %s", key)


# ── кадр ─────────────────────────────────────────────────────────────────────

def _decode_frame(data: dict) -> np.ndarray | None:
    return cv2.imdecode(np.frombuffer(data[b"frame"], np.uint8), cv2.IMREAD_COLOR)


COUNTED, SKIPPED, FAILED = "counted", "skipped", "failed"


def _count_face(camera: camera_cache.CameraInfo, face, embedding=None) -> str:
    """Пытается засчитать одно лицо (вход по треку).

    embedding — вектор для поиска в галерее; по умолчанию вектор лица этого
    кадра, при трекинге — лучшее (самое крупное и чёткое) лицо трека.

    COUNTED — событие записано; SKIPPED — сотрудник или сработал cooldown;
    FAILED — БД не приняла событие (cooldown снят для повторной попытки).
    """
    if embedding is None:
        embedding = face.embedding
    res = storage.identify(embedding, face)
    if res is None:  # сотрудник
        log.debug("Лицо сотрудника — пропускаем")
        stats.count("employees_seen")
        return SKIPPED
    if res["new"]:
        stats.count("new_persons")

    person_id = res["id"]
    with stats.measure("redis_cooldown"):
        if already_counted_recently(camera.id, person_id, reserve=False):
            return SKIPPED
        token = reserve_cooldown(camera.id, person_id)
    if token is None:
        return SKIPPED

    # Возраст/пол фиксируем по ТЕКУЩЕМУ кадру (в момент пересечения),
    # а не по значению, сохранённому в Person.
    age = int(face.age) if face.age is not None else None
    gender = int(face.gender) if face.gender is not None else None

    with stats.measure("db_event"):
        recorded = log_crossing(camera, person_id, age, gender)
    if recorded:
        stats.count("crossings")
        return COUNTED
    # БД не приняла событие: снимаем cooldown, чтобы следующий кадр мог
    # повторить запись.
    release_cooldown(camera.id, person_id, token)
    return FAILED


def _added_at(message_id: bytes) -> float | None:
    """Когда producer отправил кадр (unix-время, с): ID сообщения Redis
    Stream начинается с времени добавления в миллисекундах
    ("1791804601170-0")."""
    try:
        return int(message_id.split(b"-", 1)[0]) / 1000
    except (ValueError, AttributeError):
        return None


def _queue_wait_s(message_id: bytes) -> float | None:
    """Сколько кадр ждал в очереди."""
    added = _added_at(message_id)
    return None if added is None else max(time.time() - added, 0.0)


def _detection(face) -> tracking.Detection:
    score = getattr(face, "det_score", None)
    return tracking.Detection(
        bbox=tuple(float(x) for x in face.bbox),
        embedding=face.embedding,
        score=1.0 if score is None else float(score),
    )


def process_frame(message_id: bytes, data: dict) -> None:
    """Обрабатывает одно сообщение из стрима кадров."""
    started = time.monotonic()
    wait = _queue_wait_s(message_id)
    if wait is not None:
        stats.observe("queue_wait", wait)

    camera_id_raw = data.get(b"camera_id")
    if camera_id_raw is None:
        log.warning("Frame without camera_id, skipping")
        return
    camera_id = int(camera_id_raw.decode())

    camera = camera_cache.get_or_reload(camera_id)
    if camera is None:
        log.warning(f"Unknown camera_id={camera_id}, skipping frame")
        return

    with stats.measure("decode"):
        frame = _decode_frame(data)
    with stats.measure("model"):
        faces = [f for f in extract_faces(frame) if f.embedding is not None]

    stats.count("frames")
    stats.count("faces", len(faces))
    if not faces:
        # Пустые кадры не пишем в лог: при 5 кадрах/с с камеры это сотни
        # строк в минуту. Сводка по кадрам — в отчёте [perf worker ...].
        stats.observe("frame_total", time.monotonic() - started)
        return

    ts = _added_at(message_id) or time.time()
    try:
        with stats.measure("tracking"):
            with tracking.camera_tracks(camera.id) as state:
                assignments = tracking.update_tracks(state, [_detection(f) for f in faces], ts)
                tracking.apply_memory(camera.id, assignments, ts)
    except tracking.TrackLockTimeout as e:
        log.warning(f"Cam {camera_id}: {e}, кадр пропущен")
        return

    outcomes = Counter()
    new_tracks = sum(1 for a in assignments if a.track.hits == 1)
    repeats = sum(1 for a in assignments if a.repeat)
    stats.count("tracks_new", new_tracks)
    stats.count("tracks_repeat", repeats)
    for face, a in zip(faces, assignments):
        if not a.confirmed:
            continue
        outcome = _count_face(camera, face, a.track.best_emb)
        if outcome == FAILED:
            tracking.unmark_counted(camera.id, a.track.id)
        outcomes[outcome] += 1

    stats.observe("frame_total", time.monotonic() - started)
    log.info(
        f"Cam {camera_id} ({camera.direction}) | faces={len(faces)} "
        f"| tracks={','.join(str(a.track.id) for a in assignments)} (new {new_tracks}) "
        f"| counted={outcomes[COUNTED]} | repeat={repeats} | skipped={outcomes[SKIPPED]}"
    )
