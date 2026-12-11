"""Имена Redis-ключей/стримов, общие для нескольких сервисов.

Значения менять нельзя без одновременного деплоя всех сервисов: producer
пишет в FRAMES_STREAM, api кладёт задачи в очереди employee_*, worker их
читает и отвечает в *_RESULT_PREFIX:{job_id}.
"""

# producer -> worker
FRAMES_STREAM = "frames"
FRAMES_CONSUMER_GROUP = "workers"

# api -> worker: задачи по сотрудникам (RPC поверх списков Redis)
EMPLOYEE_SYNC_JOBS = "employee_sync_jobs"
EMPLOYEE_ADD_JOBS = "employee_add_jobs"
EMPLOYEE_SYNC_RESULT_PREFIX = "employee_sync_result"
EMPLOYEE_ADD_RESULT_PREFIX = "employee_add_result"

# worker: служебные ключи
CROSSING_COOLDOWN_PREFIX = "crossing_cooldown"
FACE_TRACKS_PREFIX = "face_tracks"            # треки лиц камеры (pipeline/tracking.py)
FACE_TRACKS_LOCK_PREFIX = "face_tracks_lock"
FACE_TRACKS_SEQ_PREFIX = "face_tracks_seq"        # последний номер трека камеры (без TTL)
FACE_TRACK_RECENT_PREFIX = "face_track_recent"    # недавние треки камеры: zset id -> время
FACE_TRACK_EMB_PREFIX = "face_track_emb"          # векторы лиц трека для памяти
PERSONS_RESET_LOCK = "persons_reset_lock"


def result_key(prefix: str, job_id: str) -> str:
    return f"{prefix}:{job_id}"
