"""
Тесты для модулей worker-сервиса (services/worker): crossings, camera_cache,
persons_reset.

Вся side-effecting инициализация (подключение к БД/Redis, синхронизация
сотрудников, запуск потоков, бесконечный цикл) находится в worker.main(),
которая здесь не вызывается — тестируем только логику модулей.

Redis подменяется на fakeredis (in-memory реализация протокола Redis) —
не нужен реальный Redis-сервер и не нужен docker-compose.
"""

from datetime import datetime

import fakeredis
import numpy as np
import pytest

from pipeline import camera_cache
from pipeline import crossings
from maintenance import persons_reset
import redis_conn
import config as worker_config
from db.models import Camera, Person
from db import stats_service as svc


@pytest.fixture(autouse=True)
def fake_redis(monkeypatch):
    """Подменяем redis-клиент воркера на fakeredis для каждого теста —
    чтобы cooldown-ключи из одного теста не утекали в другой."""
    fr = fakeredis.FakeRedis(decode_responses=False)
    monkeypatch.setattr(redis_conn, "r", fr)
    return fr


@pytest.fixture(autouse=True)
def no_growth_check(monkeypatch):
    """Большинство тестов про трекинг/подсчёт, а не про рост лица: проверку
    роста (TRACK_MIN_GROWTH) выключаем; тесты роста включают её явно."""
    from pipeline import tracking
    monkeypatch.setattr(tracking, "TRACK_MIN_GROWTH", 1.0)


# ── cooldown dedup (already_counted_recently) ──────────────────────────────

def test_first_sighting_is_not_deduped():
    assert crossings.already_counted_recently(camera_id=1, person_id=42) is False


def test_second_sighting_within_cooldown_is_deduped():
    crossings.already_counted_recently(camera_id=1, person_id=42)
    assert crossings.already_counted_recently(camera_id=1, person_id=42) is True


def test_cooldown_is_scoped_per_camera_not_global():
    """Один и тот же человек на РАЗНЫХ камерах не должен считаться
    дублем — cooldown-ключ включает camera_id."""
    crossings.already_counted_recently(camera_id=1, person_id=42)
    assert crossings.already_counted_recently(camera_id=2, person_id=42) is False


def test_cooldown_is_scoped_per_person():
    crossings.already_counted_recently(camera_id=1, person_id=42)
    assert crossings.already_counted_recently(camera_id=1, person_id=43) is False


def test_cooldown_key_ttl_matches_configured_window(fake_redis):
    crossings.already_counted_recently(camera_id=1, person_id=42)
    ttl = fake_redis.ttl(b"crossing_cooldown:1:42")
    assert 0 < ttl <= worker_config.CROSSING_COOLDOWN_SECONDS


# ── camera cache (reload_cameras / get_camera) ─────────────────────────────

def test_reload_cameras_populates_cache_from_db(db_session):
    db_session.add(Camera(name="A", url="rtsp://a", direction="in", gate="G1"))
    db_session.add(Camera(name="B", url="rtsp://b", direction="out", gate="G1"))
    db_session.commit()

    camera_cache.reload_cameras()

    a = camera_cache.get_camera(1)
    assert a is not None
    assert a.direction == "in"
    assert a.gate == "G1"


def test_get_camera_returns_none_for_unknown_id(db_session):
    camera_cache.reload_cameras()
    assert camera_cache.get_camera(9999) is None


def test_reload_cameras_removes_deleted_cameras_from_cache(db_session):
    cam = Camera(name="A", url="rtsp://a", direction="in")
    db_session.add(cam)
    db_session.commit()
    camera_cache.reload_cameras()
    assert camera_cache.get_camera(cam.id) is not None

    db_session.delete(cam)
    db_session.commit()
    camera_cache.reload_cameras()
    assert camera_cache.get_camera(cam.id) is None


# ── process_frame: сквозной путь "кадр из Redis -> событие в БД" ──────────

class _FakeFace:
    def __init__(self, embedding, age=30, gender=1, bbox=(100, 100, 180, 180), det_score=0.9):
        self.embedding = embedding
        self.age = age
        self.gender = gender
        self.bbox = np.array(bbox, dtype=np.float32)
        self.det_score = det_score


def _jpeg_bytes():
    """Минимальный валидный JPEG (1x1 белый пиксель), чтобы cv2.imdecode
    отработал по-настоящему, как и в проде."""
    import cv2
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    return buf.tobytes()


def test_process_entry_skips_unknown_camera(monkeypatch, caplog):
    monkeypatch.setattr(camera_cache, "get_camera", lambda cid: None)
    calls = []
    monkeypatch.setattr(crossings, "extract_faces", lambda frame: calls.append(1))

    crossings.process_frame(b"1-1", {b"camera_id": b"999", b"frame": _jpeg_bytes()})

    assert calls == []  # до детекции лиц дело не дошло


def test_process_entry_skips_frame_without_camera_id():
    # Не должно падать с KeyError — camera_id просто отсутствует в data
    crossings.process_frame(b"1-1", {b"frame": _jpeg_bytes()})


def test_process_entry_records_crossing_for_new_visitor(db_session, monkeypatch):
    cam = Camera(name="A", url="rtsp://a", direction="in", gate="G1")
    db_session.add(cam)
    db_session.commit()
    camera_cache.reload_cameras()

    embedding = np.random.rand(512).astype(np.float32)
    fake_face = _FakeFace(embedding, age=25, gender=1)
    monkeypatch.setattr(crossings, "extract_faces", lambda frame: [fake_face])
    monkeypatch.setattr(
        crossings.storage, "identify",
        lambda emb, face: {"id": 1, "new": True, "age": 25, "gender": 1},
    )

    entry = {b"camera_id": str(cam.id).encode(), b"frame": _jpeg_bytes()}
    from db.models import CrossingEvent

    # Одно лицо в одном кадре ещё не вход: трек должен подтвердиться
    # (TRACK_MIN_HITS = 2), иначе считались бы ложные срабатывания детектора.
    crossings.process_frame(b"1000-0", entry)
    assert db_session.query(CrossingEvent).count() == 0

    crossings.process_frame(b"1200-0", entry)
    events = db_session.query(CrossingEvent).all()
    assert len(events) == 1
    assert events[0].camera_id == cam.id
    assert events[0].person_id == 1
    assert events[0].direction == "in"


def test_process_entry_skips_faces_identified_as_employee(db_session, monkeypatch):
    """identify() возвращает None для лиц сотрудников — событие не должно
    записываться (см. recognition/face_storage.py: 'None означает сотрудник')."""
    cam = Camera(name="A", url="rtsp://a", direction="in")
    db_session.add(cam)
    db_session.commit()
    camera_cache.reload_cameras()

    fake_face = _FakeFace(np.random.rand(512).astype(np.float32))
    monkeypatch.setattr(crossings, "extract_faces", lambda frame: [fake_face])
    monkeypatch.setattr(crossings.storage, "identify", lambda emb, face: None)

    entry = {b"camera_id": str(cam.id).encode(), b"frame": _jpeg_bytes()}
    for message_id in (b"1000-0", b"1200-0", b"1400-0"):
        crossings.process_frame(message_id, entry)

    from db.models import CrossingEvent
    assert db_session.query(CrossingEvent).count() == 0


def test_process_entry_respects_cooldown_for_repeated_face(db_session, monkeypatch):
    cam = Camera(name="A", url="rtsp://a", direction="in")
    db_session.add(cam)
    db_session.commit()
    camera_cache.reload_cameras()

    fake_face = _FakeFace(np.random.rand(512).astype(np.float32))
    monkeypatch.setattr(crossings, "extract_faces", lambda frame: [fake_face])
    monkeypatch.setattr(
        crossings.storage, "identify",
        lambda emb, face: {"id": 7, "new": False, "age": 25, "gender": 1},
    )

    entry = {b"camera_id": str(cam.id).encode(), b"frame": _jpeg_bytes()}
    # Первый проход: трек подтверждён -> вход.
    crossings.process_frame(b"1000-0", entry)
    crossings.process_frame(b"1200-0", entry)
    # Через 10 с (трек уже закрыт) тот же человек снова в кадре: новый трек,
    # но его узнаёт память треков (или галерея: id 7 + cooldown 60 с) —
    # второй вход не считаем.
    crossings.process_frame(b"11000-0", entry)
    crossings.process_frame(b"11200-0", entry)

    from db.models import CrossingEvent
    assert db_session.query(CrossingEvent).count() == 1  # второй раз — cooldown


def test_one_pass_through_many_frames_is_one_entry(db_session, monkeypatch):
    """Главный сценарий трекинга: человек идёт мимо камеры, лицо в каждом
    кадре выглядит по-разному (похожесть ниже порога галереи), но двигается
    плавно — это один трек и один вход, а не вход на каждый кадр."""
    cam = Camera(name="A", url="rtsp://a", direction="in")
    db_session.add(cam)
    db_session.commit()
    camera_cache.reload_cameras()

    rng = np.random.default_rng(0)
    frames = [_FakeFace(rng.normal(size=512).astype(np.float32),
                        bbox=(100 + 30 * i, 100, 180 + 30 * i, 180)) for i in range(10)]
    current = {}
    monkeypatch.setattr(crossings, "extract_faces", lambda frame: [current["face"]])
    identified = []

    def identify(emb, face):
        identified.append(emb)
        return {"id": len(identified), "new": True, "age": 25, "gender": 1}  # каждый раз "новый"
    monkeypatch.setattr(crossings.storage, "identify", identify)

    entry = {b"camera_id": str(cam.id).encode(), b"frame": _jpeg_bytes()}
    for i, face in enumerate(frames):
        current["face"] = face
        crossings.process_frame(f"{1000 + 200 * i}-0".encode(), entry)

    from db.models import CrossingEvent
    assert db_session.query(CrossingEvent).count() == 1
    assert len(identified) == 1  # в галерею ходили один раз на трек


# ── ежедневный сброс persons (seconds_until_next_reset / run_once) ────────────────────────────────────────────────

def test_seconds_until_next_reset_is_within_24h_and_positive(db_session):
    svc.get_settings(db_session)  # park_settings.timezone по умолчанию UTC
    seconds = persons_reset.seconds_until_next_reset()
    assert 0 < seconds <= 24 * 3600


def _person(db_session, first_seen, value=0):
    p = Person(embedding=np.full(512, value, np.float32), age=30, gender=1, first_seen=first_seen)
    db_session.add(p)
    db_session.commit()
    return p


def _yesterday():
    from datetime import timedelta
    from core.timeutil import utcnow
    return utcnow() - timedelta(days=1, hours=1)


def test_run_persons_reset_once_clears_persons_table(db_session):
    svc.get_settings(db_session)
    _person(db_session, _yesterday(), 0)
    _person(db_session, _yesterday(), 1)
    assert db_session.query(Person).count() == 2

    persons_reset.run_once()

    assert db_session.query(Person).count() == 0


def test_reset_keeps_faces_seen_after_last_reset(db_session):
    """Сброс удаляет только лица, впервые замеченные до последней полуночи:
    кого воркер видел сегодня, остаются в галерее."""
    from core.timeutil import utcnow
    svc.get_settings(db_session)
    _person(db_session, _yesterday(), 0)
    today = _person(db_session, utcnow(), 1)

    persons_reset.run_once()

    assert [p.id for p in db_session.query(Person).all()] == [today.id]


def test_worker_start_catches_up_missed_reset(db_session, monkeypatch):
    """Воркер был выключен в полночь: при запуске вчерашние лица удаляются
    сразу, не дожидаясь следующей ночи."""
    from core.timeutil import utcnow
    svc.get_settings(db_session)
    _person(db_session, _yesterday(), 0)
    today = _person(db_session, utcnow(), 1)

    class _Stop(Exception):
        pass

    def no_sleep(seconds):
        raise _Stop  # дальше цикл ждал бы следующую полночь — выходим

    monkeypatch.setattr(persons_reset.time, "sleep", no_sleep)
    with pytest.raises(_Stop):
        persons_reset.reset_loop()

    assert [p.id for p in db_session.query(Person).all()] == [today.id]


@pytest.mark.parametrize("hour,now,expected", [
    (0, datetime(2026, 12, 11, 9, 0), datetime(2026, 12, 11, 0, 0)),
    (0, datetime(2026, 12, 11, 0, 0), datetime(2026, 12, 11, 0, 0)),
    (12, datetime(2026, 12, 11, 9, 0), datetime(2026, 12, 10, 12, 0)),
    (12, datetime(2026, 12, 11, 15, 0), datetime(2026, 12, 11, 12, 0)),
])
def test_last_reset_moment(monkeypatch, hour, now, expected):
    monkeypatch.setattr(persons_reset, "PERSONS_RESET_HOUR", hour)
    monkeypatch.setattr(persons_reset, "PERSONS_RESET_MINUTE", 0)
    assert persons_reset.last_reset_moment(now) == expected


def test_run_persons_reset_once_is_a_noop_for_second_replica_same_day(db_session, fake_redis):
    """Вторая реплика воркера, проснувшаяся в ту же минуту, не должна ничего
    удалять повторно — лок в Redis уже занят первой репликой."""
    svc.get_settings(db_session)
    _person(db_session, _yesterday(), 0)

    persons_reset.run_once()  # "первая реплика" — реально чистит
    _person(db_session, _yesterday(), 2)  # будь лок свободен, это лицо удалилось бы

    persons_reset.run_once()  # "вторая реплика" — лок уже занят

    # Лицо, добавленное ПОСЛЕ первого сброса, должно остаться нетронутым.
    assert db_session.query(Person).count() == 1


def test_run_persons_reset_once_releases_lock_on_error(db_session, monkeypatch):
    """Если DELETE упал (например, обрыв соединения), лок на сегодня нужно
    снять — иначе таблица останется незачищенной до следующих суток."""
    svc.get_settings(db_session)

    def _boom(session, before=None):
        raise RuntimeError("db is down")

    monkeypatch.setattr(persons_reset.stats_service, "reset_persons", _boom)

    persons_reset.run_once()

    tz = persons_reset.park_timezone()
    today = datetime.now(tz).date().isoformat()
    lock_key = persons_reset.lock_key_for(today)
    assert redis_conn.r.exists(lock_key) == 0


def test_visitor_approaching_counted_guard_standing_not(db_session, monkeypatch):
    """Сквозной сценарий с включённой проверкой роста: посетитель идёт к
    камере (лицо растёт) — вход; охранник стоит у ворот — не вход."""
    from pipeline import tracking
    monkeypatch.setattr(tracking, "TRACK_MIN_GROWTH", 1.3)
    cam = Camera(name="A", url="rtsp://a", direction="out")
    db_session.add(cam)
    db_session.commit()
    camera_cache.reload_cameras()

    rng = np.random.default_rng(1)
    guard_emb = rng.normal(size=512).astype(np.float32)
    current = {}
    monkeypatch.setattr(crossings, "extract_faces", lambda frame: current["faces"])
    ids = iter(range(1, 100))
    monkeypatch.setattr(crossings.storage, "identify",
                        lambda emb, face: {"id": next(ids), "new": True, "age": 25, "gender": 1})

    entry = {b"camera_id": str(cam.id).encode(), b"frame": _jpeg_bytes()}
    for i in range(8):
        w = 40 + 10 * i  # посетитель приближается: 40 -> 110 px
        visitor = _FakeFace(rng.normal(size=512).astype(np.float32), bbox=(1500, 300, 1500 + w, 300 + w))
        guard = _FakeFace(guard_emb + 0.1 * rng.normal(size=512).astype(np.float32), bbox=(100, 100, 190, 190))
        current["faces"] = [guard, visitor]
        crossings.process_frame(f"{1000 + 200 * i}-0".encode(), entry)

    from db.models import CrossingEvent
    assert db_session.query(CrossingEvent).count() == 1  # только посетитель
