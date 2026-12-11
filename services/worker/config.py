"""Настройки worker-сервиса (все берутся из окружения один раз при импорте)."""

import socket
import uuid

from core.env import env_bool, env_float, env_int, env_str

# ── Чтение стрима кадров ─────────────────────────────────────────────────────
BLOCK_MS = 2000      # сколько ждём новых сообщений в XREADGROUP
SOCK_TIMEOUT = 5     # таймаут сокета Redis — всегда больше BLOCK_MS/1000

# Сообщение, которое реплика-держатель не подтвердила (XACK) дольше
# CLAIM_IDLE_MS, считается "потерянным" (реплика упала посреди обработки)
# и забирается другой репликой через XAUTOCLAIM.
CLAIM_IDLE_MS = 30_000
CLAIM_INTERVAL_S = 15

# Уникальное имя консьюмера на реплику: hostname (в Docker это id
# контейнера) + короткий uuid — на случай гонки при одновременном рестарте
# нескольких реплик с одинаковым hostname.
CONSUMER_NAME = f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}"

# ── Подсчёт пересечений ──────────────────────────────────────────────────────
# Один проход человека мимо камеры = один трек = один вход (см.
# pipeline/tracking.py). Трек продолжается, если лицо в новом кадре:
#   - появилось не позже TRACK_MAX_GAP_S секунд после прошлого кадра трека,
#   - и находится в пределах TRACK_MAX_DISTANCE ширин лица от прошлого
#     положения ИЛИ похоже на лица трека (сходство >= TRACK_SIMILARITY).
# Вход засчитывается, когда лицо трека замечено в TRACK_MIN_HITS кадрах.
TRACK_MAX_GAP_S = env_float("TRACK_MAX_GAP_S", 5.0)
TRACK_MAX_DISTANCE = env_float("TRACK_MAX_DISTANCE", 2.5)
TRACK_SIMILARITY = env_float("TRACK_SIMILARITY", 0.4)
TRACK_MIN_HITS = env_int("TRACK_MIN_HITS", 2)

# Вход засчитывается, только когда лицо трека выросло хотя бы в
# TRACK_MIN_GROWTH раз (самое крупное лицо трека / первое): посетитель идёт к
# камере, и его лицо растёт. Охрана, которая стоит у ворот, и люди, уходящие
# спиной (детектор иногда принимает затылок за лицо), не растут — и не
# считаются. 1.0 — проверка выключена.
TRACK_MIN_GROWTH = env_float("TRACK_MIN_GROWTH", 1.3)

# Память недавних треков: человек, который долго стоит у камеры (охрана у
# ворот), отворачивается и снова поворачивается — каждый раз новый трек.
# Новый трек не считается, если его лица похожи (>= TRACK_MEMORY_SIMILARITY)
# хотя бы на одно лицо трека, который камера видела за последние
# TRACK_MEMORY_S секунд. Сравнение идёт с десятками ракурсов (до
# TRACK_MEMORY_EMBEDDINGS векторов на трек), поэтому надёжнее одиночного
# сравнения в галерее persons. TRACK_MEMORY_S=0 — память выключена.
TRACK_MEMORY_S = env_float("TRACK_MEMORY_S", 120.0)
TRACK_MEMORY_SIMILARITY = env_float("TRACK_MEMORY_SIMILARITY", 0.55)
TRACK_MEMORY_EMBEDDINGS = env_int("TRACK_MEMORY_EMBEDDINGS", 30)

# Сколько секунд не считаем повторно одного и того же человека на одной
# и той же камере, если галерея persons узнала его в новом треке (например,
# отошёл и вернулся в кадр).
CROSSING_COOLDOWN_SECONDS = env_int("CROSSING_COOLDOWN_SECONDS", 60)

CAMERA_RELOAD_INTERVAL = 30  # сек, как у producer

# ── Устройство и роль воркера (разделение GPU / CPU) ────────────────────────
# FACE_DEVICE: cpu | gpu — на чём считать модель InsightFace (см. recognition/device.py).
FACE_DEVICE = env_str("FACE_DEVICE", "cpu").strip().lower()

# WORKER_ROLE:
#   primary  — берёт кадры из очереди всегда (поведение по умолчанию);
#   overflow — подстраховка: берёт новые кадры, только когда в очереди
#              накопилось не меньше OVERFLOW_MIN_BACKLOG невыданных кадров
#              (основные воркеры не успевают или GPU-воркер упал). Зависшие
#              у упавших реплик сообщения (XAUTOCLAIM) забирает всегда.
WORKER_ROLE = env_str("WORKER_ROLE", "primary").strip().lower()
OVERFLOW_MIN_BACKLOG = env_int("OVERFLOW_MIN_BACKLOG", 10)
OVERFLOW_IDLE_SLEEP_S = 0.5

# FACE_CPU_THREADS: сколько потоков процессора onnxruntime даёт одной модели
# (intra-op). 0 — сколько решит onnxruntime (по числу ядер), как раньше.
# Потоки в любом случае засыпают между кадрами (см. device.session_options).
FACE_CPU_THREADS = env_int("FACE_CPU_THREADS", 0)

# FACE_DET_SIZE: на картинке какого размера (N x N) детектор ищет лица.
# Больше — находит мелкие лица, но модель считает дольше (1280 — примерно в
# 4 раза дольше 640). Кратно 32.
FACE_DET_SIZE = env_int("FACE_DET_SIZE", 640)

if FACE_DEVICE not in ("cpu", "gpu"):
    raise ValueError(f"FACE_DEVICE должен быть cpu или gpu, получено: {FACE_DEVICE!r}")
if WORKER_ROLE not in ("primary", "overflow"):
    raise ValueError(f"WORKER_ROLE должен быть primary или overflow, получено: {WORKER_ROLE!r}")
if TRACK_MIN_GROWTH < 1.0:
    raise ValueError(f"TRACK_MIN_GROWTH должен быть >= 1.0, получено: {TRACK_MIN_GROWTH}")
if TRACK_MIN_HITS < 1:
    raise ValueError(f"TRACK_MIN_HITS должен быть >= 1, получено: {TRACK_MIN_HITS}")
if FACE_DET_SIZE < 160 or FACE_DET_SIZE % 32:
    raise ValueError(f"FACE_DET_SIZE должен быть кратен 32 и не меньше 160, получено: {FACE_DET_SIZE}")
if FACE_CPU_THREADS < 0:
    raise ValueError(f"FACE_CPU_THREADS должен быть >= 0, получено: {FACE_CPU_THREADS}")

# ── Ежедневный сброс галереи persons ─────────────────────────────────────────
PERSONS_RESET_HOUR = env_int("PERSONS_RESET_HOUR", 0)  # полночь: парк закрыт
PERSONS_RESET_MINUTE = env_int("PERSONS_RESET_MINUTE", 0)
PERSONS_RESET_LOCK_TTL = 300  # сек — с запасом на выполнение DELETE

# ── Сотрудники / HR API ──────────────────────────────────────────────────────
HR_API_BASE = env_str("HR_API_BASE", "https://192.168.0.146:4050").rstrip("/")
HR_SSL_VERIFY = env_bool("HR_SSL_VERIFY", True)
HR_EMPLOYEES_PAGE_LIMIT = env_int("HR_EMPLOYEES_PAGE_LIMIT", 100)
EMPLOYEE_JOB_RESULT_TTL = 300  # сколько живёт ответ на задачу от api
