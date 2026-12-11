"""Трекинг лиц (services/worker/pipeline/tracking.py): один проход = один трек."""

import threading

import fakeredis
import numpy as np
import pytest

import redis_conn
from pipeline import tracking
from pipeline.tracking import Detection, TrackState, update_tracks

RNG = np.random.default_rng(42)


def _emb():
    return RNG.normal(size=512).astype(np.float32)


def _box(x, y=100, w=80):
    return (x, y, x + w, y + w)


def _close(emb, noise=0.5):
    """Тот же человек в другом кадре: вектор похож, но не совпадает."""
    return emb / np.linalg.norm(emb) + noise * RNG.normal(size=512).astype(np.float32) / np.sqrt(512)


@pytest.fixture(autouse=True)
def fake_redis(monkeypatch):
    fr = fakeredis.FakeRedis(decode_responses=False)
    monkeypatch.setattr(redis_conn, "r", fr)
    return fr


@pytest.fixture(autouse=True)
def no_growth_check(monkeypatch):
    """Большинство тестов про трекинг/подсчёт, а не про рост лица: проверку
    роста (TRACK_MIN_GROWTH) выключаем; тесты роста включают её явно."""
    from pipeline import tracking
    monkeypatch.setattr(tracking, "TRACK_MIN_GROWTH", 1.0)


# ── update_tracks ────────────────────────────────────────────────────────────

def test_track_confirmed_once_after_min_hits():
    state = TrackState()
    confirmed = []
    for i in range(6):  # человек идёт: лицо каждый раз новое, но рядом с прошлым
        (a,) = update_tracks(state, [Detection(_box(100 + 40 * i), _emb())], ts=i * 0.2, min_hits=2)
        confirmed.append(a.confirmed)
    assert confirmed == [False, True, False, False, False, False]
    assert len(state.tracks) == 1 and state.tracks[0].hits == 6


def test_single_detection_is_not_counted():
    state = TrackState()
    (a,) = update_tracks(state, [Detection(_box(100), _emb())], ts=0.0, min_hits=2)
    assert not a.confirmed


def test_similar_face_continues_track_even_far_away():
    """Лицо пропало и появилось в другом месте кадра, но похоже — тот же трек."""
    state, person = TrackState(), _emb()
    update_tracks(state, [Detection(_box(100), person)], ts=0.0)
    (a,) = update_tracks(state, [Detection(_box(1500), _close(person))], ts=1.0, similarity=0.4)
    assert a.track.id == 1


def test_far_and_different_face_starts_new_track():
    state = TrackState()
    update_tracks(state, [Detection(_box(100), _emb())], ts=0.0)
    (a,) = update_tracks(state, [Detection(_box(1500), _emb())], ts=0.2)
    assert a.track.id == 2


def test_two_people_side_by_side_get_two_tracks():
    state = TrackState()
    left, right = _emb(), _emb()
    ids = set()
    for i in range(4):
        dets = [Detection(_box(100 + 20 * i), _close(left)), Detection(_box(400 + 20 * i), _close(right))]
        for a in update_tracks(state, dets, ts=i * 0.2):
            ids.add(a.track.id)
    assert ids == {1, 2}
    assert all(t.hits == 4 for t in state.tracks)


def test_two_faces_in_frame_never_share_a_track():
    state = TrackState()
    update_tracks(state, [Detection(_box(100), _emb())], ts=0.0)
    a, b = update_tracks(state, [Detection(_box(110), _emb()), Detection(_box(130), _emb())], ts=0.2)
    assert a.track.id != b.track.id


def test_track_expires_after_gap():
    state, person = TrackState(), _emb()
    update_tracks(state, [Detection(_box(100), person)], ts=0.0, max_gap_s=5.0)
    (a,) = update_tracks(state, [Detection(_box(100), person)], ts=6.0, max_gap_s=5.0)
    assert a.track.id == 2
    assert [t.id for t in state.tracks] == [2]  # старый трек удалён


def test_out_of_order_frame_does_not_move_track_time_back():
    state = TrackState()
    update_tracks(state, [Detection(_box(100), _emb())], ts=2.0)
    (a,) = update_tracks(state, [Detection(_box(110), _emb())], ts=1.8)
    assert a.track.id == 1 and a.track.last_ts == 2.0


def test_best_embedding_is_the_largest_clearest_face():
    state = TrackState()
    small, big = _emb(), _emb()
    update_tracks(state, [Detection(_box(100, w=40), small, score=0.9)], ts=0.0)
    update_tracks(state, [Detection(_box(110, w=120), big, score=0.9)], ts=0.2)
    update_tracks(state, [Detection(_box(150, w=60), _emb(), score=0.9)], ts=0.4)
    assert np.array_equal(state.tracks[0].best_emb, big)


# ── хранение в Redis ─────────────────────────────────────────────────────────

def test_state_roundtrip_through_redis():
    with tracking.camera_tracks(7) as state:
        update_tracks(state, [Detection(_box(100), _emb())], ts=0.0)
        update_tracks(state, [Detection(_box(120), _emb())], ts=0.2)
    loaded = tracking.load_state(7)
    assert loaded.next_id == 2
    (t,) = loaded.tracks
    assert t.hits == 2 and t.counted is True and len(t.embs) == 2
    assert tracking.load_state(8).tracks == []  # у каждой камеры свои треки


def test_state_not_saved_when_block_fails():
    with pytest.raises(RuntimeError):
        with tracking.camera_tracks(7) as state:
            update_tracks(state, [Detection(_box(100), _emb())], ts=0.0)
            raise RuntimeError("boom")
    assert tracking.load_state(7).tracks == []
    # блокировка снята — следующий кадр проходит
    with tracking.camera_tracks(7):
        pass


def test_lock_serializes_replicas(monkeypatch):
    """Две реплики с кадрами одной камеры по очереди меняют общий набор треков."""
    monkeypatch.setattr(tracking, "LOCK_WAIT_S", 5.0)
    person = _emb()

    def replica(ts):
        with tracking.camera_tracks(1) as state:
            update_tracks(state, [Detection(_box(100), _close(person))], ts=ts)

    threads = [threading.Thread(target=replica, args=(i * 0.1,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    (t,) = tracking.load_state(1).tracks
    assert t.hits == 8  # ни одно обновление не потерялось


def test_lock_timeout(monkeypatch, fake_redis):
    monkeypatch.setattr(tracking, "LOCK_WAIT_S", 0.05)
    fake_redis.set(tracking._lock_key(3), "someone-else")
    with pytest.raises(tracking.TrackLockTimeout):
        with tracking.camera_tracks(3):
            pass


def test_unmark_counted_allows_retry():
    with tracking.camera_tracks(5) as state:
        update_tracks(state, [Detection(_box(100), _emb())], ts=0.0, min_hits=1)
    tracking.unmark_counted(5, 1)
    with tracking.camera_tracks(5) as state:
        (a,) = update_tracks(state, [Detection(_box(110), _emb())], ts=0.2, min_hits=1)
    assert a.confirmed


# ── память недавних треков ───────────────────────────────────────────────────

def _pass(camera_id, emb_of_frame, t0, frames=3, x=100, **memory):
    """Человек в кадре frames кадров подряд; возвращает Assignment последнего кадра,
    на котором трек подтвердился (или None)."""
    confirmed = None
    for i in range(frames):
        with tracking.camera_tracks(camera_id) as state:
            (a,) = update_tracks(state, [Detection(_box(x + 10 * i), emb_of_frame())], ts=t0 + 0.2 * i)
            tracking.apply_memory(camera_id, [a], t0 + 0.2 * i, **memory)
        if a.confirmed or a.repeat:
            confirmed = a
    return confirmed


def test_person_returning_soon_is_a_repeat_not_a_new_entry():
    guard = _emb()
    first = _pass(1, lambda: _close(guard), t0=0.0, memory_s=120, similarity=0.55)
    assert first.confirmed and not first.repeat
    # отвернулся на 30 с (трек закрылся) и снова лицом к камере — новый трек, но не вход
    again = _pass(1, lambda: _close(guard), t0=30.0, memory_s=120, similarity=0.55)
    assert again.track.id != first.track.id
    assert again.repeat and not again.confirmed


def test_other_person_is_not_a_repeat():
    guard, visitor = _emb(), _emb()
    _pass(1, lambda: _close(guard), t0=0.0, memory_s=120, similarity=0.55)
    visit = _pass(1, lambda: _close(visitor), t0=30.0, x=900, memory_s=120, similarity=0.55)
    assert visit.confirmed and not visit.repeat


def test_memory_forgets_after_window():
    guard = _emb()
    _pass(1, lambda: _close(guard), t0=0.0, memory_s=60, similarity=0.55)
    later = _pass(1, lambda: _close(guard), t0=200.0, memory_s=60, similarity=0.55)
    assert later.confirmed and not later.repeat


def test_memory_is_per_camera():
    guard = _emb()
    _pass(1, lambda: _close(guard), t0=0.0, memory_s=120, similarity=0.55)
    other_cam = _pass(2, lambda: _close(guard), t0=30.0, memory_s=120, similarity=0.55)
    assert other_cam.confirmed  # вход и выход — разные события


def test_memory_disabled():
    guard = _emb()
    _pass(1, lambda: _close(guard), t0=0.0, memory_s=0)
    again = _pass(1, lambda: _close(guard), t0=30.0, memory_s=0)
    assert again.confirmed


def test_memory_keeps_limited_embeddings(fake_redis):
    guard = _emb()
    _pass(1, lambda: _close(guard), t0=0.0, frames=40, memory_s=120, similarity=0.55, keep=10)
    assert fake_redis.llen(tracking._emb_key(1, 1)) == 10


def test_track_ids_continue_after_state_expired(fake_redis):
    _pass(1, _emb, t0=0.0)
    fake_redis.delete(tracking._state_key(1))  # камера долго без людей — треки истекли
    with tracking.camera_tracks(1) as state:
        (a,) = update_tracks(state, [Detection(_box(100), _emb())], ts=100.0)
    assert a.track.id == 2  # не 1: иначе новый трек получил бы чужую память


# ── рост лица: человек подошёл к камере ──────────────────────────────────────

def test_track_counted_only_after_face_grew():
    """Человек идёт к камере: лицо 40 -> 48 -> 56 px. Засчитываем, когда
    выросло в 1.3 раза (на третьем кадре), а не просто на втором."""
    state, person = TrackState(), _emb()
    confirmed = []
    for i, w in enumerate((40, 48, 56, 64)):
        (a,) = update_tracks(state, [Detection(_box(100, w=w), _close(person))], ts=i * 0.2,
                             min_hits=2, min_growth=1.3)
        confirmed.append(a.confirmed)
    assert confirmed == [False, False, True, False]


def test_person_standing_still_is_not_counted():
    """Охрана у ворот: лицо в кадре долго, но его размер не меняется."""
    state, guard = TrackState(), _emb()
    for i in range(50):
        (a,) = update_tracks(state, [Detection(_box(100 + (i % 3), w=90 + (i % 5)), _close(guard))],
                             ts=i * 0.2, min_growth=1.3)
        assert not a.confirmed


def test_person_walking_away_is_not_counted():
    """Уходит спиной: "лицо" (затылок) только уменьшается."""
    state = TrackState()
    for i, w in enumerate((90, 80, 70, 60, 50)):
        (a,) = update_tracks(state, [Detection(_box(100, w=w), _emb())], ts=i * 0.2, min_growth=1.3)
        assert not a.confirmed


def test_growth_1_disables_check():
    state, person = TrackState(), _emb()
    update_tracks(state, [Detection(_box(100, w=80), _close(person))], ts=0.0, min_growth=1.0)
    (a,) = update_tracks(state, [Detection(_box(110, w=80), _close(person))], ts=0.2, min_growth=1.0)
    assert a.confirmed


def test_growth_survives_redis_roundtrip():
    with tracking.camera_tracks(9) as state:
        update_tracks(state, [Detection(_box(100, w=40), _emb())], ts=0.0)
        update_tracks(state, [Detection(_box(110, w=60), _emb())], ts=0.2)
    (t,) = tracking.load_state(9).tracks
    assert t.first_width == 40 and t.max_width == 60 and t.growth == 1.5


def test_default_growth_comes_from_config(monkeypatch):
    monkeypatch.setattr(tracking, "TRACK_MIN_GROWTH", 1.3)
    state, person = TrackState(), _emb()
    update_tracks(state, [Detection(_box(100, w=80), _close(person))], ts=0.0)
    (a,) = update_tracks(state, [Detection(_box(110, w=80), _close(person))], ts=0.2)
    assert not a.confirmed  # не вырос — по умолчанию из настроек не считаем
