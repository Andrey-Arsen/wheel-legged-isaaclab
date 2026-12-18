# wheel-legged-isaaclab

Обучение двуногого колёсного робота (wheel-legged, как Ascento / Diablo) с помощью
reinforcement learning в **NVIDIA Isaac Lab**: баланс, езда по команде скорости (vx, ωz),
неровная местность (горки, кочки, ступеньки) и управление обученным роботом с клавиатуры.

* Isaac Sim **5.1** + Isaac Lab **2.3.2**, Python 3.11
* PPO из **rsl_rl** (ETH Zürich)
* Manager-based среда Isaac Lab, структура официального шаблона внешнего проекта

| Обучение на ровном полу (4096 роботов) | Неровная местность: горки, кочки, ступеньки |
|---|---|
| ![flat](media/flat_training.gif) | ![rough](media/rough_terrain.gif) |

Видео в хорошем качестве: [`media/flat_training.mp4`](media/flat_training.mp4), [`media/rough_terrain.mp4`](media/rough_terrain.mp4).

## Документация

| Файл | Что внутри |
|---|---|
| [docs/Wheel_Legged_Guide.pdf](docs/Wheel_Legged_Guide.pdf) | полное руководство в PDF (15 страниц): как устроен проект, установка, обучение, результаты, ошибки |
| [docs/SETUP.md](docs/SETUP.md) | установка Isaac Sim и Isaac Lab с нуля, обучение, просмотр, экспорт, частые ошибки, другие версии Isaac Sim |
| [docs/SCRIPTS.md](docs/SCRIPTS.md) | каждый скрипт: что делает, аргументы, примеры; как задать массу робота |
| [docs/YOUR_ROBOT.md](docs/YOUR_ROBOT.md) | как подключить своего двуногого колёсного робота |
| [docs/create_custom_robot.md](docs/create_custom_robot.md) | робот с нуля в Fusion 360: модель, суставы, URDF, Isaac Lab |
| этот README | структура репозитория, команды, как устроены среда и обучение |

---|---|
| 📘 [**docs/SCRIPTS.md**](docs/SCRIPTS.md) | каждый скрипт подробно: что делает, аргументы, примеры; **как задать массу** |
| 🤖 [**docs/YOUR_ROBOT.md**](docs/YOUR_ROBOT.md) | **как подключить своего** двуногого колёсного робота, шаг за шагом |
| 🛠 [**docs/create_custom_robot.md**](docs/create_custom_robot.md) | **с нуля в Fusion 360**: модель → суставы → URDF → Isaac Lab, со скриншотами |
| 📄 этот README | установка, быстрый старт, как устроено обучение |

---

## Структура репозитория

```
wheel-legged-isaaclab/
├── robot_description/
│   └── wheel_legged_description/        # ROS-пакет робота (экспорт Fusion 360): ИСХОДНИК
│       ├── urdf/wheel_legged.xacro      #   звенья, суставы, массы
│       ├── meshes/*.stl                 #   3D-модели звеньев
│       └── launch/                      #   rviz / gazebo / контроллеры (ROS1)
│
├── source/wheel_legged/                 # python-пакет для Isaac Lab (pip install -e)
│   └── wheel_legged/
│       ├── assets/urdf/wheel_legged.urdf   # СГЕНЕРИРОВАН из robot_description, руками не править
│       ├── robots/wheel_legged_robot.py    #   робот: моторы (PD), поза стойки, пределы
│       └── tasks/locomotion/
│           ├── __init__.py                 #   регистрация задач WheelLegged-*
│           ├── flat_env_cfg.py             #   среда: сцена, действия, наблюдения, награды…
│           ├── rough_env_cfg.py            #   неровная местность + curriculum
│           ├── mdp/rewards.py              #   свои функции наград
│           └── agents/rsl_rl_ppo_cfg.py    #   гиперпараметры PPO
│
├── docs/                                # SCRIPTS.md, YOUR_ROBOT.md, create_custom_robot.md
│   └── images/custom_robot/             #   скриншоты Fusion 360 и схемы
├── media/                               # видео и картинки для README
├── scripts/
│   ├── rsl_rl/
│   │   ├── train.py           # обучение
│   │   ├── play.py            # просмотр + экспорт policy.pt / policy.onnx
│   │   ├── play_keyboard.py   # один робот, управление с клавиатуры
│   │   ├── partial_load.py    # перенос модели между задачами (Flat -> Rough)
│   │   └── cli_args.py
│   ├── tools/
│   │   ├── inspect_urdf.py    # осмотр любого URDF: суставы, оси, массы, радиус колёс
│   │   ├── make_isaac_urdf.py # robot_description -> URDF для Isaac (+ реальные массы)
│   │   └── check_robot.py     # загрузить робота, проверить массы и позу (--hang)
│   └── list_envs.py           # список задач
│
├── logs/      (создаётся при обучении, не в git)  # модели, графики, экспорт политик
└── outputs/   (создаётся при обучении, не в git)  # служебные логи Hydra
```

### Что где лежит после обучения

```
logs/rsl_rl/<эксперимент>/<дата-время>/      эксперимент: wheel_legged_flat / wheel_legged_rough
├── model_0.pt, model_100.pt, …              нейросеть, сохраняется каждые 100 итераций
├── params/env.yaml, agent.yaml              полный снимок настроек этого запуска
├── events.out.tfevents…                     графики для tensorboard
└── exported/policy.pt, policy.onnx          появится после play.py -> для реального робота
```

---

## Установка

Подробно, с проверками на каждом шаге и вариантами для других версий: [docs/SETUP.md](docs/SETUP.md).
Кратко (Ubuntu 22.04, NVIDIA RTX, драйвер 580+, около 40 ГБ на диске):

```bash
# 1. окружение, Isaac Sim 5.1, PyTorch
uv venv --python 3.11 --seed ~/env_isaaclab        # или: conda create -n env_isaaclab python=3.11
source ~/env_isaaclab/bin/activate
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128

# 2. Isaac Lab 2.3.2
git clone --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab
cd ~/IsaacLab && ./isaaclab.sh --install rsl_rl

# 3. этот проект
git clone https://github.com/Andrey-Arsen/wheel-legged-isaaclab.git ~/wheel-legged-isaaclab
cd ~/wheel-legged-isaaclab
pip install -e source/wheel_legged
python scripts/list_envs.py            # должны появиться задачи WheelLegged-*
```

---

## Команды

Перед работой в каждом новом терминале:
```bash
source ~/env_isaaclab/bin/activate
cd ~/wheel-legged-isaaclab
```

| Что сделать | Команда |
|---|---|
| осмотреть URDF (без Isaac) | `python3 scripts/tools/inspect_urdf.py robot_description/wheel_legged_description/urdf/wheel_legged.xacro` |
| проверить робота | `python scripts/tools/check_robot.py` (`--hang` — повесить в воздухе, проверить позу) |
| обучить на ровном полу (быстро, без окна) | `python scripts/rsl_rl/train.py --task WheelLegged-Flat-v0 --headless` |
| обучать и смотреть в Isaac Sim | `python scripts/rsl_rl/train.py --task WheelLegged-Flat-v0 --num_envs 256` |
| графики обучения | `tensorboard --logdir logs/rsl_rl` → http://localhost:6006 |
| посмотреть обученного робота | `python scripts/rsl_rl/play.py --task WheelLegged-Flat-Play-v0` |
| управлять с клавиатуры | `python scripts/rsl_rl/play_keyboard.py` |
| продолжить обучение | `python scripts/rsl_rl/train.py --task WheelLegged-Flat-v0 --headless --resume --load_run <папка>` |
| Flat-модель → дальше учить на неровной местности | `python scripts/rsl_rl/train.py --task WheelLegged-Rough-v0 --headless --init_from logs/rsl_rl/wheel_legged_flat/<папка>/model_XXX.pt` |
| неровная местность | `python scripts/rsl_rl/play.py --task WheelLegged-Rough-Play-v0` |

Полезные параметры:
* `--load_run <папка>` — какой запуск брать (по умолчанию самый новый); в нём берётся последняя модель;
* `--checkpoint <путь к .pt>` в `play.py` / `play_keyboard.py` — конкретный файл, любая модель в любом мире;
* `--max_iterations N` — сколько итераций учить.

### Клавиатура (`play_keyboard.py`)

Нажимать **в окне Isaac Sim** (сначала кликни мышкой по картинке), а не в терминале.

| Клавиша | Действие |
|---|---|
| W / ↑ , S / ↓ | вперёд / назад |
| A / ← , D / → | поворот влево / вправо |
| + / − | макс. скорость больше / меньше |
| ПРОБЕЛ | стоп |
| R | сбросить робота |
| C | камера за роботом / свободная |

---

## Как это устроено

```
┌──────────────────────────────────────────────────────────────────────┐
│ этот проект  (робот + задача + награды)                              │
├──────────────────────────────────────────────────────────────────────┤
│ rsl_rl       — алгоритм PPO (нейросеть, обучение)                    │
├──────────────────────────────────────────────────────────────────────┤
│ Isaac Lab    — фреймворк для RL: "менеджеры" наград, наблюдений,     │
│                команд, рандомизации; 4096 копий робота на GPU        │
├──────────────────────────────────────────────────────────────────────┤
│ Isaac Sim    — симулятор (физика PhysX на GPU + рендер + USD-сцена)  │
└──────────────────────────────────────────────────────────────────────┘
```

Что происходит при `train.py --task WheelLegged-Flat-v0`:
```
train.py
  └─ import wheel_legged.tasks        -> gym.register("WheelLegged-Flat-v0", ...)
  └─ по ID находит:
       env_cfg_entry_point     -> flat_env_cfg.WheelLeggedFlatEnvCfg
       rsl_rl_cfg_entry_point  -> rsl_rl_ppo_cfg.WheelLeggedFlatPPORunnerCfg
  └─ ManagerBasedRLEnv(cfg)    -> Isaac Sim создаёт 4096 роботов (robots/wheel_legged_robot.py)
  └─ OnPolicyRunner (rsl_rl)   -> цикл: 24 шага × 4096 сред -> обновление PPO -> повтор
```

### Среда (`flat_env_cfg.py`)

| Блок | Что там |
|---|---|
| **Actions** (6) | ноги: `угол = стойка + 0.5·a` (PD-мотор); колёса: `скорость = 10·a` рад/с |
| **Observations / policy** (25) | гироскоп, вектор гравитации (наклон), команда, углы ног, скорости суставов, прошлое действие; с шумом |
| **Observations / critic** | то же без шума + линейная скорость + высота (+ карта высот в Rough) |
| **Commands** | каждые 10 с случайная цель: vx ∈ [−1, 1] м/с, ωz ∈ [−1.5, 1.5] рад/с; 10% сред стоят |
| **Rewards** | + следование скорости; − наклон корпуса, высота ≠ 0.458 м, несимметричные ноги, рывки, моменты, падение |
| **Terminations** | корпус коснулся земли, наклон > 57°, 20 с |
| **Events** | трение 0.5–1.2, масса корпуса −1…+2 кг, смещение центра масс, толчки каждые 8–12 с |

Физика 200 Гц, политика 50 Гц.

### Неровная местность (`rough_env_cfg.py`)

10 уровней сложности × 20 участков 8×8 м:

| Участок | Доля | Лёгкий → трудный |
|---|---|---|
| ровно | 10% | — |
| горка вверх / вниз | 15% + 15% | 0° → 19° |
| кочки | 15% | 1 → 6 см |
| волны | 10% | 0 → 12 см |
| камни / ящики | 10% | 1 → 8 см |
| лестница вверх / вниз | 12.5% + 12.5% | ступень 2 → 12 см |

**Curriculum:** проехал больше половины участка — переходит на уровень сложнее; проехал мало — на уровень проще
(`Curriculum/terrain_levels` в tensorboard, максимум 9).

**Команда в Rough — направление (heading), а не скорость поворота.** Робот разворачивается к случайному направлению
и едет прямо. Со случайной скоростью поворота робот ездит по кругу, никогда не уезжает на 4 м от старта,
и curriculum застревает на нулевом уровне. Так и было в первой версии (`terrain_levels` 2.5 → 0.55).

**`POLICY_SEES_TERRAIN`** (в начале файла): `False` — робот «слепой» (только IMU + энкодеры), такую политику проще
перенести на реальное железо. `True` — робот видит карту высот 1.6×1.0 м, лестницы получаются лучше, но на реальном
роботе нужна камера глубины или лидар. При `True` перенос `--init_from` с Flat-модели не работает
(другой вход нейросети), Rough нужно учить с нуля.

### Как понять, что обучение идёт (tensorboard)

* `Train/mean_episode_length` → 1000 (= 20 с): робот перестал падать (обычно за ~75 итераций);
* `Train/mean_reward` растёт;
* `Episode_Reward/track_lin_vel_xy_exp` растёт: едет по команде;
* RTX 5080, 4096 сред: Flat ≈ 0.35 с/итерация (3000 итераций ≈ 20 мин), Rough ≈ 0.6 с (6000 ≈ 1 ч).

### Что подкрутить

| Проблема | Где |
|---|---|
| сразу падает | `check_robot.py`; `WHEEL_EFFORT_LIMIT`; ослабить `push_robot` |
| стоит, но не едет | ↑ `track_lin_vel_xy_exp` |
| корпус наклоняется | ↑ `flat_orientation_l2` (по модулю) |
| ноги разные | ↑ `leg_symmetry`, `leg_deviation` |
| дёргается | ↑ `action_rate_l2`, `leg_acc_l2` |

---

## Робот: из CAD в Isaac (`scripts/tools/make_isaac_urdf.py`)

Исходник — `robot_description/wheel_legged_description/urdf/wheel_legged.xacro` (экспорт из Fusion 360).
Скрипт делает из него URDF для Isaac:

1. Бедру и колену задаёт пределы: в CAD все суставы были `continuous`.
2. Добавляет корневое звено `base`, повёрнутое на −90°: в CAD робот смотрит вперёд по +Y, а Isaac Lab считает вперёд +X.
3. Заменяет коллизию колеса сферой R = 78 мм, чтобы колесо катилось гладко.
4. Ставит **реальные массы** (`REAL_MASS`) и пересчитывает инерцию: CAD считал детали сплошной сталью, получалось 96 кг.
5. Убирает пути `package://`, копирует меши в пакет.

Если поменял CAD, URDF или массы, перегенерируй: `python3 scripts/tools/make_isaac_urdf.py`.

Подробно, с нуля и со скриншотами Fusion 360: [docs/create_custom_robot.md](docs/create_custom_robot.md).
Все настройки робота собраны в блоке «НАСТРОЙКИ РОБОТА» в начале файла (подробно: [docs/YOUR_ROBOT.md](docs/YOUR_ROBOT.md)).

**Суставы** (в исходном CAD-экспорте назывались `Revolute N`):

| Сустав | CAD | Ось | Стойка |
|---|---|---|---|
| left_hip_joint | Revolute 1 | −X | −0.848 |
| left_knee_joint | Revolute 5 | −X | +1.696 |
| left_wheel_joint | Revolute 6 | −X | — |
| right_hip_joint | Revolute 7 | +X | +0.848 |
| right_knee_joint | Revolute 8 | +X | −1.696 |
| right_wheel_joint | Revolute 9 | +X | — |

Оси левой и правой ноги зеркальные, поэтому одинаковая поза — это противоположные знаки (`left = −right`).
При нулевых углах нога сложена и лежит горизонтально. Стойка: колесо под бедром, длина ноги 0.45 м,
колени назад, корпус на высоте 0.458 м.

### Оценочные параметры: проверить на реальном роботе

* **Массы** — 14.6 кг (корпус 8, бедро 1.2, голень 0.6, колесо с мотором 1.5). Это оценка, а не взвешивание.
  Как поменять: [docs/SCRIPTS.md → «Как задать массу робота»](docs/SCRIPTS.md#как-задать-массу-робота).
* **Моторы** (`robots/wheel_legged_robot.py`): ноги 24 Нм / 30 рад/с (класс Unitree GO-M8010 / CubeMars AK70-10),
  колёса 10 Нм / 40 рад/с. Если в симуляции моторы сильнее реальных, политика на железе не заработает.
* **Направление колен** (назад) выбрано произвольно. Если на роботе колени вперёд, поменяй знаки
  `HIP_STAND/KNEE_STAND` и пределы в `make_isaac_urdf.py`.

---

## Путь к реальному роботу

1. Обучить, затем `play.py` → `exported/policy.pt` (TorchScript) / `policy.onnx`.
2. На роботе крутить цикл 50 Гц `obs → policy → action` с **тем же порядком и масштабом** наблюдений, что в
   `ObservationsCfg.PolicyCfg` (см. `params/env.yaml`). Ноги: `target = default + 0.5·a` в PD мотора; колёса: `ω = 10·a`.
3. Перед железом проверить в другом симуляторе (sim2sim: MuJoCo / Gazebo).

## Благодарности

* [jaykorea/Isaac-RL-Two-wheel-Legged-Bot](https://github.com/jaykorea/Isaac-RL-Two-wheel-Legged-Bot) (Flamingo):
  идея управления колёсами по скорости, а ногами по позиции.
* [gholibqasobov/IsaacLegs](https://github.com/gholibqasobov/IsaacLegs): структура проекта и путь деплоя в ROS 2.
* [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [rsl_rl](https://github.com/leggedrobotics/rsl_rl).
