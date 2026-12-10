# Как обучить СВОЕГО двуногого колёсного робота

Подходит для робота с **двумя ногами по два звена (бедро + голень) и колесом на конце каждой ноги**:
6 моторов (2 бедра, 2 колена, 2 колеса). Схема как у Ascento, Diablo, Flamingo и у робота из этого репозитория.

Время: 30–60 минут настройки + ~20 минут обучения на ровном полу (RTX 4080/5080).

---

## Шаг 0. Что понадобится

> Робота ещё нет даже в CAD? Начни с [create_custom_robot.md](create_custom_robot.md) — моделирование в Fusion 360 с нуля.

* **URDF робота с мешами** (STL/OBJ). Экспортировать можно из:
  Fusion 360 → [fusion2urdf](https://github.com/syuntoku14/fusion2urdf),
  SolidWorks → [sw_urdf_exporter](http://wiki.ros.org/sw_urdf_exporter),
  Onshape → [onshape-to-robot](https://github.com/Rhoban/onshape-to-robot);
* **массы деталей** (взвесить или взять из CAD с правильными материалами);
* **данные моторов**: пиковый момент (Нм) и максимальная скорость (рад/с).

---

## Шаг 1. Положить описание робота в репозиторий

```
robot_description/
└── my_robot_description/
    ├── urdf/my_robot.urdf        (или .xacro)
    └── meshes/*.stl
```

## Шаг 2. Осмотреть URDF

```bash
python3 scripts/tools/inspect_urdf.py robot_description/my_robot_description/urdf/my_robot.urdf
```

Выпиши из вывода:

| Что | Где в выводе | Пример (этот робот) |
|---|---|---|
| имена 6 суставов | `=== СУСТАВЫ ===` | `left_hip_joint` … |
| ось каждого сустава | `ось +X / -X …` | левые −X, правые +X |
| имена звеньев | `=== ЗВЕНЬЯ ===` | `base_link`, `left_up_1` … |
| общая масса | `ИТОГО МАССА` | 96 кг (⚠ неправильная) |
| радиус колеса, центр колеса | `=== ПОХОЖЕ НА КОЛЁСА ===` | 0.078 м, центр ±0.02 по X |
| куда едет робот | `робот едет вдоль …` | вдоль Y |
| длины звеньев | разница `позиция` у бедра, колена и колеса | 0.30 и 0.30 м |
| высота оси бедра над низом корпуса | `позиция` бедра (Z) и габариты корпуса (Z min) | 0.07 м |

## Шаг 3. Настроить `scripts/tools/make_isaac_urdf.py`

Меняется только блок **НАСТРОЙКИ РОБОТА** в начале файла.

```python
DEFAULT_IN = ... "robot_description/my_robot_description/urdf/my_robot.urdf"

FORWARD_YAW = 0.0            # робот едет вдоль +X -> 0;  вдоль +Y -> -pi/2;  вдоль -Y -> +pi/2;  вдоль -X -> pi

JOINT_MAP = {                # имя в URDF -> (имя в Isaac, тип, нижний, верхний предел [рад], effort, velocity)
    "j_hip_L":   ("left_hip_joint",    "revolute", -1.5, 1.5, 30, 30),
    "j_knee_L":  ("left_knee_joint",   "revolute",  0.0, 2.6, 30, 30),
    "j_wheel_L": ("left_wheel_joint",  "continuous", None, None, 10, 40),
    "j_hip_R":   ("right_hip_joint",   "revolute", -1.5, 1.5, 30, 30),
    "j_knee_R":  ("right_knee_joint",  "revolute", -2.6, 0.0, 30, 30),
    "j_wheel_R": ("right_wheel_joint", "continuous", None, None, 10, 40),
}
LINK_MAP = {                 # имя в URDF -> имя в Isaac
    "body":     "base_link",
    "thigh_L":  "left_thigh",   "shank_L": "left_shank",   "wheel_L": "left_wheel",
    "thigh_R":  "right_thigh",  "shank_R": "right_shank",  "wheel_R": "right_wheel",
}
REAL_MASS = {"body": 6.0, "thigh_L": 0.8, "thigh_R": 0.8, "shank_L": 0.4, "shank_R": 0.4,
             "wheel_L": 1.0, "wheel_R": 1.0}          # кг; None = оставить из CAD
WHEEL_RADIUS = 0.08
WHEEL_CENTER = {"wheel_L": (0, 0, 0), "wheel_R": (0, 0, 0)}   # центр колеса в системе звена колеса
```

**Имена в Isaac лучше оставить как в примере**: `left_/right_` + `hip_joint / knee_joint / wheel_joint`
и звенья `*_thigh / *_shank / *_wheel`. Тогда среда, награды и скрипты заработают без правок:
они ищут суставы по шаблонам `.*_hip_joint`, `.*_knee_joint`, `.*_wheel_joint`, а звенья по `.*_(thigh|shank)` и `base`.

**Пределы суставов** задай с запасом вокруг позы стойки, но так, чтобы нога не пролезала сквозь корпус.
Если не знаешь, начни с ±1.5 рад от стойки.

Запусти:
```bash
python3 scripts/tools/make_isaac_urdf.py
```

## Шаг 4. Задать массу

Всё про массы — в разделе [«Как задать массу робота»](SCRIPTS.md#как-задать-массу-робота).
Если `inspect_urdf.py` показал больше 40 кг для робота размером с собаку, CAD посчитал детали сплошными:
обязательно задай `REAL_MASS`.

Грубая оценка, если взвесить нечем:
корпус = рама + аккумулятор (~1 кг на 200 Вт·ч) + электроника + моторы, которые стоят в корпусе;
звено ноги из алюминия/пластика = 0.3–1.5 кг + мотор на нём (0.3–0.6 кг каждый);
колесо с мотором-колесом = 0.8–2 кг.

## Шаг 5. Настроить робота: `source/wheel_legged/wheel_legged/robots/wheel_legged_robot.py`

```python
# моторы (из даташитов!)
LEG_EFFORT_LIMIT   = 24.0   # Нм, пиковый момент мотора бедра/колена
LEG_VELOCITY_LIMIT = 30.0   # рад/с
LEG_STIFFNESS      = 80.0   # Kp. Ориентир: Kp ≈ 5 × (масса_робота × 9.81 / 2 × длина_бедра)
LEG_DAMPING        = 2.0    # Kd ≈ Kp / 40
WHEEL_EFFORT_LIMIT = 10.0   # Нм
WHEEL_VELOCITY_LIMIT = 40.0 # рад/с
WHEEL_DAMPING      = 1.0    # регулятор скорости колеса

# геометрия (из inspect_urdf.py)
THIGH_LEN = 0.30
SHANK_LEN = 0.30
WHEEL_RADIUS = 0.078
HIP_HEIGHT_IN_BASE = 0.07

# стойка
STAND_LEG_LEN = 0.45        # расстояние бедро -> колесо в стойке (обычно 70–80% от THIGH_LEN + SHANK_LEN)
```

Формула `HIP_STAND` / `KNEE_STAND` рассчитана на **нулевую позу этого робота** (q=0: нога сложена и лежит
горизонтально). Если в твоём URDF q=0 — это прямая нога вниз (частый случай), то для колена назад:
```python
HIP_STAND  = -_a1              # бедро отклонено назад... знак зависит от оси!
KNEE_STAND = _a1 + _a2
```
Знаки зависят от направления осей, поэтому **проверь глазами**:

```bash
python scripts/tools/check_robot.py --hang
```

Робот повиснет в воздухе в позе стойки. Должно быть так:
* колесо **под** бедром (не впереди и не сзади);
* оба колена смотрят **в одну сторону**: обе ноги зеркальны друг другу;
* «вперёд» робота совпадает с **красной осью X** (если нет, поменяй `FORWARD_YAW`).

Если нога выгнута не туда, поменяй знак у `HIP_STAND` или `KNEE_STAND`. Не забудь, что для левой ноги
в `init_state.joint_pos` знаки противоположные, если оси зеркальны (−X / +X). Если оси одинаковые
(обе +X), убери минусы у левой ноги.

## Шаг 6. Проверить, что робот держит вес

```bash
python scripts/tools/check_robot.py --headless
```
* `TOTAL MASS` — твоя масса;
* в первые 0.2 с `tau` у колен **не должен** сразу упираться в `LEG_EFFORT_LIMIT`.
  Если упирается, моторы слабые для такой массы или слишком мал `LEG_STIFFNESS`;
* робот упадёт примерно через 1 с: это нормально, нейросети ещё нет.

## Шаг 7. Обучить

```bash
python scripts/rsl_rl/train.py --task WheelLegged-Flat-v0 --headless --max_iterations 300   # быстрый тест
```
В выводе смотри на `Mean episode length`: если за 100–300 итераций он дорос до сотен и почти до 1000, всё настроено правильно.
Дальше полное обучение и неровная местность:

```bash
python scripts/rsl_rl/train.py --task WheelLegged-Flat-v0 --headless
python scripts/rsl_rl/train.py --task WheelLegged-Rough-v0 --headless --init_from logs/rsl_rl/wheel_legged_flat/<папка>/model_2999.pt
python scripts/rsl_rl/play_keyboard.py
```

## Если не учится

| Симптом | Вероятная причина | Что сделать |
|---|---|---|
| `episode_length` около 20–50 и не растёт | поза стойки неправильная, робот падает сразу | `check_robot.py --hang` |
| ноги «проваливаются» | моторы слабые / мал Kp | ↑ `LEG_STIFFNESS`, проверь `LEG_EFFORT_LIMIT` и массу |
| робот едет боком или назад, когда просят вперёд | неверный `FORWARD_YAW` | поменяй, перегенерируй URDF |
| колёса буксуют | мал момент колеса / мала масса | ↑ `WHEEL_EFFORT_LIMIT`, проверь массы |
| ошибка `body_names ... not found` | звенья названы не по шаблону | используй имена `base`, `*_thigh`, `*_shank` или поправь `flat_env_cfg.py` |
| ошибка `joint_names ... not found` | суставы названы не по шаблону | `*_hip_joint`, `*_knee_joint`, `*_wheel_joint` |
