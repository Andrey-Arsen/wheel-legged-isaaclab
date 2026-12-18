# Все скрипты: что делают и как запускать

Перед любым скриптом в новом терминале:
```bash
source ~/env_isaaclab/bin/activate      # окружение с Isaac Sim + Isaac Lab
cd ~/wheel-legged-isaaclab              # корень репозитория: все пути ниже от него
```

Обычный порядок работы:

```
inspect_urdf.py ──► make_isaac_urdf.py ──► check_robot.py ──► train.py (Flat) ──► play.py / play_keyboard.py
  (осмотреть)        (URDF для Isaac)      (робот грузится?)        │
                                                                    └──► train.py (Rough, --init_from) ──► play…
```

| Скрипт | Нужен Isaac? | Зачем |
|---|---|---|
| [`scripts/tools/inspect_urdf.py`](#inspect_urdfpy) | нет | посмотреть, что внутри URDF: суставы, оси, массы, радиус колёс |
| [`scripts/tools/make_isaac_urdf.py`](#make_isaac_urdfpy) | нет | сделать из CAD-URDF URDF для Isaac (+ реальные массы) |
| [`scripts/tools/check_robot.py`](#check_robotpy) | да | загрузить робота, проверить суставы, массы, позу |
| [`scripts/list_envs.py`](#list_envspy) | да | список задач `WheelLegged-*` |
| [`scripts/rsl_rl/train.py`](#trainpy) | да | обучение |
| [`scripts/rsl_rl/play.py`](#playpy) | да | посмотреть обученную модель + экспорт для реального робота |
| [`scripts/rsl_rl/play_keyboard.py`](#play_keyboardpy) | да | один робот, управление с клавиатуры |
| `scripts/rsl_rl/partial_load.py` | — | вспомогательный модуль: перенос модели между задачами (используется в train/play) |
| `scripts/rsl_rl/cli_args.py` | — | вспомогательный модуль: общие аргументы rsl_rl (копия из Isaac Lab) |

---

## inspect_urdf.py

**Что делает.** Читает любой URDF/xacro и печатает:
* все звенья с массами и габаритами мешей;
* все суставы: тип, родитель → потомок, **ось** (+X, −Y, …), положение, пределы;
* какие суставы похожи на колёса, их **радиус** и **центр**, и куда робот едет (нужен ли поворот `FORWARD_YAW`);
* предупреждение, если масса подозрительно большая (CAD посчитал детали сплошной сталью).

```bash
python3 scripts/tools/inspect_urdf.py robot_description/wheel_legged_description/urdf/wheel_legged.xacro
python3 scripts/tools/inspect_urdf.py путь/к/my_robot.urdf --meshes путь/к/meshes
```

**Когда нужен.** Когда подключаешь своего робота: все числа для `make_isaac_urdf.py` берутся отсюда.

---

## make_isaac_urdf.py

**Что делает.** Превращает «сырой» URDF из CAD в URDF, с которым хорошо работает Isaac Lab:

| Проблема CAD-URDF | Что делает скрипт | Настройка в начале файла |
|---|---|---|
| суставы `continuous` без пределов | бедру и колену ставит `revolute` с пределами | `JOINT_MAP` |
| непонятные имена (`Revolute 1`) | переименовывает | `JOINT_MAP`, `LINK_MAP` |
| робот смотрит не по +X | добавляет повёрнутый корень `base` | `FORWARD_YAW` |
| колесо-меш катится угловато | коллизия колеса заменяется сферой | `WHEEL_RADIUS`, `WHEEL_CENTER` |
| **массы неправильные** | ставит реальные массы и пересчитывает инерцию | `REAL_MASS` |
| пути `package://` | делает относительные пути, копирует меши | — |

```bash
python3 scripts/tools/make_isaac_urdf.py                       # по умолчанию: robot_description/... -> source/.../assets/urdf/
python3 scripts/tools/make_isaac_urdf.py --input my.urdf --meshes my_meshes/
```

**Результат:** `source/wheel_legged/wheel_legged/assets/urdf/wheel_legged.urdf` (+ меши рядом).
Isaac Lab при следующем запуске сам заметит изменение и пересоберёт USD.

### Как задать массу робота

Открой `scripts/tools/make_isaac_urdf.py`, найди `REAL_MASS`:
```python
REAL_MASS = {
    "base_link": 8.0,     # корпус: рама + аккумулятор + электроника
    "left_up_1": 1.2,     # бедро
    "right_up_1": 1.2,
    "left_low_1": 0.6,    # голень
    "right_low_1": 0.6,
    "left_wheel_1": 1.5,  # колесо + мотор
    "right_wheel_1": 1.5,
}
```
* ключ — имя звена **как в исходном URDF** (см. `inspect_urdf.py`);
* значение — масса в кг. Мотор считай частью того звена, на котором он **закреплён**
  (мотор бедра в корпусе → к `base_link`, мотор колена на бедре → к бедру);
* `None` — оставить массу из CAD (если в CAD правильно заданы материалы);
* инерция пересчитывается пропорционально, центр масс берётся из CAD.

После изменения: `python3 scripts/tools/make_isaac_urdf.py`, потом `check_robot.py` (покажет `TOTAL MASS`).
Модель, обученную на старой массе, лучше переобучить. Если масса изменилась на 10–20%, хватит
дообучения через `--resume`.

Если точные массы неизвестны, это не страшно: в обучении включена рандомизация массы корпуса
(`add_base_mass` в `flat_env_cfg.py`, −1…+2 кг). Если не уверен, расширь этот диапазон.

---

## check_robot.py

**Что делает.** Загружает одного робота в Isaac Sim без обучения и печатает:
имена суставов и звеньев (в том порядке, в котором их видит нейросеть), позу стойки, пределы,
**массу каждого звена и общую массу**, размеры наблюдений и действий; затем раз в 0.2 с высоту корпуса,
наклон и моменты в суставах.

```bash
python scripts/tools/check_robot.py               # с окном
python scripts/tools/check_robot.py --headless    # только текст
python scripts/tools/check_robot.py --hang        # корпус закреплён в воздухе, ноги в позе стойки
```

* Без `--hang` робот без нейросети **падает примерно за 1 с**. Это нормально: он перевёрнутый маятник.
  Проверяем загрузку, массы, что ноги держат вес (моменты не упираются в предел).
* `--hang` — главная проверка **позы стойки** для нового робота: колесо должно быть под бедром,
  колени смотреть в одну сторону, а «вперёд» робота совпадать с красной осью X.

---

## list_envs.py

```bash
python scripts/list_envs.py
```
Печатает зарегистрированные задачи:

| Задача | Что |
|---|---|
| `WheelLegged-Flat-v0` | обучение на ровном полу (4096 роботов) |
| `WheelLegged-Flat-Play-v0` | просмотр: 16 роботов, без шума и толчков |
| `WheelLegged-Rough-v0` | обучение на неровной местности + curriculum |
| `WheelLegged-Rough-Play-v0` | просмотр на неровной местности: 50 роботов, все уровни сложности |

---

## train.py

**Что делает.** Обучение PPO (rsl_rl). Каждые 100 итераций сохраняет `model_XXX.pt`.

```bash
python scripts/rsl_rl/train.py --task WheelLegged-Flat-v0 --headless
```

| Аргумент | Что значит |
|---|---|
| `--task` | какая задача (см. `list_envs.py`) |
| `--headless` | без окна: в разы быстрее. Без него видно роботов в Isaac Sim |
| `--num_envs N` | сколько роботов учится параллельно (по умолчанию 4096; с окном бери 256) |
| `--max_iterations N` | сколько итераций (Flat по умолчанию 3000, Rough 6000) |
| `--resume --load_run <папка>` | **продолжить** обучение из папки (той же задачи) |
| `--checkpoint model_XXX.pt` | с какой модели продолжить (по умолчанию последняя) |
| `--init_from <путь к .pt>` | начать с модели **другой** задачи (Flat → Rough); переносит совпадающие веса |
| `--run_name имя` | добавить имя к папке запуска |
| `--seed N` | зерно случайности |
| `--video` | записывать видео во время обучения (в `logs/.../videos`) |

**Куда сохраняется:** `logs/rsl_rl/<эксперимент>/<дата-время>[_run_name]/`
(`wheel_legged_flat` или `wheel_legged_rough`). Каждый запуск создаёт новую папку, старые не перезаписываются.

**Прервать** можно через `Ctrl+C`: всё сохранённое до этого (`model_*.pt`) останется.

**Графики** во втором терминале: `tensorboard --logdir logs/rsl_rl`, затем http://localhost:6006.

| График | Хорошо, когда |
|---|---|
| `Train/mean_episode_length` | → 1000 (робот не падает 20 с) |
| `Train/mean_reward` | растёт |
| `Episode_Reward/track_lin_vel_xy_exp` | растёт к 2.0 (едет с нужной скоростью) |
| `Episode_Termination/base_contact` | → 0 (не падает на корпус) |
| `Curriculum/terrain_levels` (Rough) | растёт к 9 (осваивает сложную местность) |

---

## play.py

**Что делает.** Загружает обученную модель, показывает роботов в окне и **экспортирует** политику
для реального робота: `exported/policy.pt` (TorchScript) и `exported/policy.onnx` в папке модели.

```bash
python scripts/rsl_rl/play.py --task WheelLegged-Flat-Play-v0                          # последняя модель
python scripts/rsl_rl/play.py --task WheelLegged-Flat-Play-v0 --checkpoint logs/rsl_rl/wheel_legged_flat/2026-12-10_18-51-32/model_1500.pt
python scripts/rsl_rl/play.py --task WheelLegged-Rough-Play-v0 --checkpoint logs/rsl_rl/wheel_legged_flat/<папка>/model_2999.pt
```
* По умолчанию модель ищется в эксперименте этой задачи (`wheel_legged_flat` для Flat-Play и т.д.).
* `--load_run <папка>` — последняя модель из этой папки запуска.
* `--checkpoint <путь к .pt>` — конкретный файл, в `play.py` всегда путь целиком. Подходит любая модель в любом мире (например, Flat-модель на неровной местности).
* `--num_envs N` — сколько роботов показать. `--video --video_length 300` — записать видео в `videos/`.
* `--video_name имя` — имя файла видео (иначе каждый раз `rl-video-step-0.mp4`, и старое перезапишется).
* `--follow` — камера едет за роботом №0, крупный план (для красивого видео).

---

## play_keyboard.py

**Что делает.** Один робот, камера едет за ним, скорость задаёшь с клавиатуры.

```bash
python scripts/rsl_rl/play_keyboard.py
python scripts/rsl_rl/play_keyboard.py --task WheelLegged-Rough-Play-v0
python scripts/rsl_rl/play_keyboard.py --load_run <папка> --max_speed 0.8
```

Клавиши нажимать **в окне Isaac Sim**: сначала кликни мышкой по картинке. Если буквы появляются в терминале, фокус не там.

| Клавиша | Действие |
|---|---|
| W / ↑ , S / ↓ | вперёд / назад |
| A / ← , D / → | поворот влево / вправо |
| + / − | макс. скорость ±0.1 м/с |
| ПРОБЕЛ | стоп |
| R | сбросить робота |
| C | камера за роботом / свободная |

| Аргумент | Что значит |
|---|---|
| `--max_speed` | макс. скорость, м/с (обучено до 1.0) |
| `--max_turn` | макс. скорость поворота, рад/с (обучено до 1.5) |
| `--demo` | без клавиатуры: автоматическая программа (стоять → вперёд → поворот → назад) |

**Как работает.** Нейросеть обучена выполнять команду скорости (vx, ωz). При обучении команда случайная,
а здесь каждый шаг её подменяет клавиатура. В терминале раз в 0.5 с печатаются команда, реальная скорость,
высота над землёй и нажатые клавиши.

---

## Файлы, которые меняют чаще всего

| Хочу… | Файл | Что менять |
|---|---|---|
| поменять массы | `scripts/tools/make_isaac_urdf.py` | `REAL_MASS` |
| поменять моторы | `source/.../robots/wheel_legged_robot.py` | `LEG_*`, `WHEEL_*` |
| поменять стойку / высоту | `source/.../robots/wheel_legged_robot.py` | `STAND_LEG_LEN`, `THIGH_LEN`, `SHANK_LEN` |
| поменять награды | `source/.../tasks/locomotion/flat_env_cfg.py` | `RewardsCfg` (веса `weight=`) |
| скорость команд | `flat_env_cfg.py` | `CommandsCfg.ranges` |
| местность | `source/.../tasks/locomotion/rough_env_cfg.py` | `WHEEL_LEGGED_TERRAINS_CFG` |
| дать роботу «зрение» | `rough_env_cfg.py` | `POLICY_SEES_TERRAIN = True` |
| размер сети, итерации | `source/.../tasks/locomotion/agents/rsl_rl_ppo_cfg.py` | `max_iterations`, `*_hidden_dims` |
