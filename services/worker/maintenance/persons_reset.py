"""Ежедневный сброс галереи persons.

Продуктовое требование: галерея векторов уникальных лиц должна каждый день
начинаться "с нуля" — сбрасываем её раз в сутки в PERSONS_RESET_HOUR:MINUTE
по таймзоне парка (park_settings.timezone).

Удаляются лица, впервые замеченные раньше последнего момента сброса
(сегодня 00:00 по таймзоне парка, если сброс в полночь), а не вся таблица.
Поэтому сброс можно безопасно повторять, и воркер выполняет его ещё и при
каждом запуске: если в полночь воркер был выключен (перезапуск, обновление,
нет света), вчерашние лица удалятся сразу после старта, а лица, замеченные
сегодня до перезапуска, останутся.

Реплик воркера несколько, и все просыпаются в одну минуту. Redis-лок
(SET NX + TTL) на дату гарантирует, что реально удалит записи только одна.
"""

import logging
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import redis

import redis_conn
from core.redis_keys import PERSONS_RESET_LOCK
from core.timeutil import DEFAULT_PARK_TIMEZONE
from db import stats_service
from db.database import SessionLocal
from config import (
    CONSUMER_NAME, PERSONS_RESET_HOUR, PERSONS_RESET_LOCK_TTL, PERSONS_RESET_MINUTE,
)

log = logging.getLogger("worker")

RETRY_DELAY_S = 60


def park_timezone() -> ZoneInfo:
    """Таймзона парка. При любой ошибке — таймзона по умолчанию, чтобы поток
    сброса не падал."""
    session = SessionLocal()
    try:
        return ZoneInfo(stats_service.get_settings(session).timezone)
    except Exception as e:
        log.warning(f"[persons_reset] Не удалось прочитать таймзону парка, "
                    f"использую {DEFAULT_PARK_TIMEZONE}: {e}")
        return ZoneInfo(DEFAULT_PARK_TIMEZONE)
    finally:
        session.close()


def lock_key_for(day_iso: str) -> str:
    return f"{PERSONS_RESET_LOCK}:{day_iso}"


def last_reset_moment(now: datetime | None = None) -> datetime:
    """Последний момент сброса, который уже наступил (по таймзоне парка).

    Сброс в 00:00: в 09:00 это сегодня 00:00. Сброс в 12:00: в 09:00 это
    вчера 12:00.
    """
    if now is None:
        now = datetime.now(park_timezone())
    moment = now.replace(hour=PERSONS_RESET_HOUR, minute=PERSONS_RESET_MINUTE,
                         second=0, microsecond=0)
    if moment > now:
        moment -= timedelta(days=1)
    return moment


def seconds_until_next_reset() -> float:
    now = datetime.now(park_timezone())
    target = now.replace(hour=PERSONS_RESET_HOUR, minute=PERSONS_RESET_MINUTE,
                         second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return (target - now).total_seconds()


def run_once(on_startup: bool = False) -> None:
    """Удаляет лица, впервые замеченные до последнего момента сброса.

    on_startup=True — проверка при запуске воркера (догоняем сброс, который
    мог быть пропущен, пока воркер не работал).
    """
    moment = last_reset_moment()
    lock_key = lock_key_for(moment.date().isoformat())

    if not redis_conn.r.set(lock_key, CONSUMER_NAME, ex=PERSONS_RESET_LOCK_TTL, nx=True):
        log.info("[persons_reset] Сброс persons уже выполняется другой репликой")
        return

    before = moment.astimezone(timezone.utc).replace(tzinfo=None)  # first_seen — наивное UTC
    session = SessionLocal()
    try:
        deleted = stats_service.reset_persons(session, before=before)
        if on_startup and deleted == 0:
            log.info(f"[persons_reset] При запуске: лиц старше {moment:%Y-%m-%d %H:%M} нет, сброс не нужен")
        elif on_startup:
            log.warning(
                f"[persons_reset] При запуске: удалено {deleted} лиц старше "
                f"{moment:%Y-%m-%d %H:%M} — сброс был пропущен, пока воркер не работал"
            )
        else:
            log.info(
                f"[persons_reset] Галерея persons очищена: удалено {deleted} записей "
                f"(плановый сброс {PERSONS_RESET_HOUR:02d}:{PERSONS_RESET_MINUTE:02d} "
                f"по таймзоне парка)"
            )
    except Exception:
        log.exception("[persons_reset] Ошибка сброса таблицы persons")
        # Снимаем лок, чтобы попытку можно было повторить (иначе до конца
        # дня persons так и останется незачищенной).
        try:
            redis_conn.r.delete(lock_key)
        except redis.exceptions.RedisError:
            log.warning("[persons_reset] Не удалось снять лок после ошибки")
    finally:
        session.close()


def reset_loop() -> None:
    # Сначала догоняем сброс, который мог быть пропущен, пока воркер не работал.
    try:
        run_once(on_startup=True)
    except Exception:
        log.exception("[persons_reset] Ошибка проверки при запуске")
    while True:
        try:
            # +1 с: проснуться точно после момента сброса, а не за миг до
            # него (иначе last_reset_moment() вернул бы вчерашний момент).
            time.sleep(seconds_until_next_reset() + 1)
            run_once()
        except Exception:
            log.exception(f"[persons_reset] Ошибка в цикле сброса; повтор через {RETRY_DELAY_S}с")
            time.sleep(RETRY_DELAY_S)
