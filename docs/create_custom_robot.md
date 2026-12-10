# Как сделать своего двуногого колёсного робота для Isaac Sim / Isaac Lab

Пошаговая инструкция от модели в **Fusion 360** до робота, который загружается и учится в **Isaac Lab**.
Пример — робот из этого репозитория (`2_legged_wheel`): корпус, две ноги (бедро + голень) и по колесу на каждой ноге,
6 суставов.

> За основу взят туториал [gholibqasobov/isaac_gym_tutorial — create_custom_robot.md](https://github.com/gholibqasobov/isaac_gym_tutorial/blob/main/docs/create_custom_robot.md)
> (там 4-колёсная тележка). Здесь то же самое для **wheel-legged** робота и дальше — до Isaac Lab.

![Готовый робот в позе стойки](images/custom_robot/09_stand_iso.png)

## Содержание

1. [Что такое URDF и какой робот получится](#1-что-такое-urdf-и-какой-робот-получится)
2. [Перед началом](#2-перед-началом)
3. [Правила моделирования под URDF](#3-правила-моделирования-под-urdf)
4. [Моделируем робота в Fusion 360](#4-моделируем-робота-в-fusion-360)
5. [Компоненты](#5-компоненты-из-тел)
6. [Суставы (joints)](#6-суставы-joints)
7. [Материалы и массы](#7-материалы-и-массы)
8. [Экспорт в URDF (fusion2urdf)](#8-экспорт-в-urdf-fusion2urdf)
9. [Чистим URDF для Isaac Lab](#9-чистим-urdf-для-isaac-lab)
10. [Описываем робота в Isaac Lab (ArticulationCfg)](#10-описываем-робота-в-isaac-lab-articulationcfg)
11. [Проверка в Isaac Sim](#11-проверка-в-isaac-sim)
12. [Частые ошибки](#12-частые-ошибки)

---

## 1. Что такое URDF и какой робот получится

**URDF** (Unified Robot Description Format) — XML-файл, который описывает робота как дерево:
**звенья** (`link`: геометрия, масса, инерция) соединены **суставами** (`joint`: тип, ось, пределы).
Isaac Sim читает URDF, сам конвертирует его в USD и создаёт *articulation* — физическую модель робота.

Наш робот — это перевёрнутый маятник на колёсах (как Ascento / Diablo):

| Звено | Что это | Сустав к родителю | Тип |
|---|---|---|---|
| `base_link` | корпус | — (корень) | — |
| `left_thigh` / `right_thigh` | бедро | `*_hip_joint` | revolute (с пределами) |
| `left_shank` / `right_shank` | голень | `*_knee_joint` | revolute (с пределами) |
| `left_wheel` / `right_wheel` | колесо | `*_wheel_joint` | continuous (крутится бесконечно) |

![Дерево звеньев и суставов](images/custom_robot/11_kinematic_tree.png)

Главное отличие от тележки из исходного туториала: **ноги управляются по позиции** (PD-мотор держит угол),
а **колёса — по скорости**. Плюс робот сам не стоит: без обученной политики он падает. Это нормально.

---

## 2. Перед началом

* **Autodesk Fusion 360** (бесплатная лицензия для студентов/хобби).
* Базовое умение делать эскизы (Sketch) и выдавливание (Extrude).
* Для Isaac: Ubuntu 22.04, NVIDIA GPU, установленные Isaac Sim 5.1 + Isaac Lab 2.3.2 (см. [README](../README.md#установка)).
* Python 3 (для скрипта `make_isaac_urdf.py` Isaac не нужен).

---

## 3. Правила моделирования под URDF

Экспортёр `fusion2urdf` превращает **компоненты** Fusion в звенья, а **суставы** Fusion — в суставы URDF.
Поэтому:

1. **Каждая подвижная часть — отдельное тело**, потом отдельный компонент. У нас 7: корпус, 2 бедра, 2 голени, 2 колеса.
2. **Корпус обязательно называется `base_link`** — экспортёр ищет корень по этому имени.
3. **Никаких вложенных компонентов** (компонент внутри компонента): все 7 лежат прямо в корне дизайна.
4. **Тела — в компоненты** (`Create Components from Bodies`): URDF не знает про «тела», только про звенья.
5. **Суставы — между компонентами**, тип `Revolute` (для колеса тоже revolute, в URDF сделаем `continuous`).
   При создании сустава: **Component 1 = ребёнок** (то, что крутится), **Component 2 = родитель**.
6. **Материал** на каждом компоненте: из него Fusion считает массу и инерцию.
7. **Ось вращения ноги — общая ось X** (в Fusion), все оси бедра, колена и колеса параллельны.
   Тогда нога двигается в одной плоскости, а сустав в URDF получает ось `±1 0 0`.
8. Моделируй ногу в **сложенной** позе (нога горизонтально, колесо на оси бедра) — так проще ставить суставы,
   а нулевые углы суставов = эта поза. Позу стойки зададим позже в Isaac Lab.

---

## 4. Моделируем робота в Fusion 360

Единицы — **мм**, ось Z вверх. Робот смотрит вперёд по **+Y** (это потом развернём для Isaac, см. шаг 9).

### 4.1 Корпус

1. Sketch на плоскости **XY**: прямоугольник **160 × 260 мм** по центру (Center Rectangle).

   ![Эскиз корпуса 160×260](images/custom_robot/01_sketch_body.png)

2. **Extrude** (E) на **140 мм** вверх — **New Body**.
3. На боковой грани — Sketch, окружность **Ø260 мм**, и Extrude → **Cut**, чтобы скруглить переднюю и заднюю стенки
   (необязательно, это просто форма).

   ![Корпус и вырез Ø260](images/custom_robot/02_body_extrude.png)

### 4.2 Оси бёдер (точки крепления ног)

На каждой боковой грани (X = ±80 мм) Sketch → окружность **Ø110 мм** в точке, где будет ось бедра
(у нас на высоте **70 мм** от низа корпуса) → Extrude **25 мм** наружу, операция **Join**.

![Оси бёдер на корпусе](images/custom_robot/03_hip_axles.png)

> Центр этой окружности = будущая ось `hip_joint`. Запомни её координаты: X = ±105 мм, Z = 70 мм.

### 4.3 Бедро

1. На торце оси бедра — Sketch: окружность Ø110 (вокруг оси бедра) и окружность **Ø80** на расстоянии **300 мм**
   назад (−Y) — это ось колена. Соедини их касательными линиями — получится «капля».

   ![Эскиз бедра: Ø110 — 300 мм — Ø80](images/custom_robot/04_thigh_sketch.png)

2. Extrude **60 мм** (40 + 20) наружу — **New Body** (не Join! бедро — отдельная деталь).
3. На внешней стороне колена — небольшой выступ-ось Ø80, 10 мм (Join к бедру) — ось колена.

   ![Левое бедро](images/custom_robot/05_thigh.png)

### 4.4 Голень и колесо

1. На торце колена — Sketch: окружность Ø90 вокруг оси колена и Ø90 на расстоянии **300 мм** вперёд
   (+Y) — то есть обратно, на ось бедра. Соедини касательными → Extrude **30 мм** — **New Body** (голень).
2. Ось колеса: Sketch Ø90 на торце голени → Extrude **10 мм** — **Join**.
3. Колесо: Sketch окружность **Ø156 мм** (радиус 78 мм) на оси колеса → Extrude **40 мм** — **New Body**.

   ![Эскиз колеса Ø156 — на одной оси с бедром](images/custom_robot/06_wheel_sketch.png)

В сложенной позе колесо оказывается **на одной оси с бедром** — это удобно: нулевые углы суставов = «нога сложена».

4. Повтори 4.3–4.4 для второй ноги (зеркально: X → −X). Можно скопировать тела (Copy/Paste + Move/Mirror).

   ![Правая нога: бедро, голень, колесо](images/custom_robot/07_right_leg.png)

### 4.5 Итог по телам

Должно получиться **7 тел**. Переименуй их в Browser → Bodies:

| Тело | Новое имя |
|---|---|
| корпус | `base_link` |
| левое / правое бедро | `left_up`, `right_up` |
| левая / правая голень | `left_low`, `right_low` |
| левое / правое колесо | `left_wheel`, `right_wheel` |

> Можно сразу давать имена в стиле Isaac (`left_thigh`, `left_shank`), тогда в шаге 9 не придётся
> переименовывать звенья. В этом репозитории оставлены имена из CAD, а переименование делает скрипт.

---

## 5. Компоненты из тел

В Browser: правый клик на папке **Bodies** → **Create Components from Bodies**.
Получится 7 компонентов: `base_link:1`, `left_up:1`, `left_low:1`, `left_wheel:1`, `right_up:1`, `right_low:1`, `right_wheel:1`.

Экспортёр уберёт `:1` и добавит `_1`: `left_up:1` → звено `left_up_1`, меш `left_up_1.stl`.

Проверь, что **ни один компонент не Grounded** (не закреплён) и что они не вложены друг в друга.

---

## 6. Суставы (joints)

**J** (Assemble → Joint). Для каждого сустава:

* **Component 1** — ребёнок: выбери центр окружности оси на детали, которая крутится;
* **Component 2** — родитель: тот же центр на детали, к которой она крепится;
* **Motion → Revolute**, ось — вдоль **X**.

| Сустав Fusion | Ребёнок (Comp 1) | Родитель (Comp 2) | Имя в URDF |
|---|---|---|---|
| Revolute 1 | `left_up` | `base_link` | `left_hip_joint` |
| Revolute 5 | `left_low` | `left_up` | `left_knee_joint` |
| Revolute 6 | `left_wheel` | `left_low` | `left_wheel_joint` |
| Revolute 7 | `right_up` | `base_link` | `right_hip_joint` |
| Revolute 8 | `right_low` | `right_up` | `right_knee_joint` |
| Revolute 9 | `right_wheel` | `right_low` | `right_wheel_joint` |

![Все 6 суставов (стрелки — оси вращения)](images/custom_robot/08_joints.png)

> 💡 Переименуй суставы прямо в Fusion (`Revolute 1` → `left_hip_joint` и т.д.) — тогда в URDF сразу будут понятные имена.

**Проверка:** выдели сустав → *Drive Joints* и покрути. Если поставить бедро на **−49°** и колено на **+97°**
(левая нога; правая — с обратными знаками), робот встанет в стойку, колесо окажется ровно под бедром:

![Поза стойки, вид сбоку](images/custom_robot/10_stand_side.png)

⚠ Обрати внимание: у левой ноги ось сустава **−X**, у правой **+X** (зеркально). Поэтому одинаковая поза
ног = **противоположные знаки углов** (`left = −right`). Не сохраняй модель в позе стойки — верни суставы в 0
перед экспортом.

---

## 7. Материалы и массы

Правый клик на компоненте → **Physical Material** и перетащи материал. Fusion по нему считает массу, центр масс и
инерцию, а экспортёр пишет их в URDF (`<inertial>`).

⚠ **Главная ловушка:** модель сплошная. Если поставить сталь на всё, получится **96 кг**
(корпус 47 кг, каждое бедро 10.7 кг…). Реальный робот весит ~15 кг: детали полые, внутри аккумулятор и электроника.

Есть два варианта:
* подобрать материал/плотность так, чтобы масса каждой детали была реальной;
* (как в этом репо) оставить что есть, а реальные массы прописать в `REAL_MASS` в
  [`scripts/tools/make_isaac_urdf.py`](../scripts/tools/make_isaac_urdf.py) — скрипт масштабирует массу и инерцию.

Сейчас стоят оценки: корпус 8 кг, бедро 1.2 кг, голень 0.6 кг, колесо с мотором 1.5 кг (всего 14.6 кг).
**Взвесь реальные детали и впиши их туда.**

---

## 8. Экспорт в URDF (fusion2urdf)

### Установка аддона

1. Открой <https://github.com/syuntoku14/fusion2urdf> → **Code → Download ZIP**, распакуй.
2. Скопируй папку `URDF_Exporter` в папку скриптов Fusion.

   Windows (PowerShell):
   ```powershell
   cd <путь к fusion2urdf>
   Copy-Item ".\URDF_Exporter\" -Destination "${env:APPDATA}\Autodesk\Autodesk Fusion 360\API\Scripts\" -Recurse
   ```
   macOS:
   ```bash
   cd <путь к fusion2urdf>
   cp -r ./URDF_Exporter "$HOME/Library/Application Support/Autodesk/Autodesk Fusion 360/API/Scripts/"
   ```

### Экспорт

1. Fusion → **Utilities → Add-Ins → Scripts and Add-Ins**.
2. Выбери **URDF_Exporter** → **Run** → выбери папку для экспорта.
3. Дождись сообщения об успехе.

Получится ROS-пакет `<имя>_description`:

```
wheel_legged_description/
├── urdf/
│   ├── wheel_legged.xacro    # звенья + суставы + инерция   ← главное
│   ├── materials.xacro
│   ├── wheel_legged.trans    # трансмиссии (для ROS control)
│   └── wheel_legged.gazebo
├── meshes/*.stl              # по одному STL на звено, в мм (scale 0.001)
└── launch/                   # display.launch (rviz), gazebo.launch
```

Положи его в `robot_description/` этого репозитория (у нас: `robot_description/wheel_legged_description/`).

Что сделал экспортёр:
* все суставы стали `type="continuous"` (без пределов);
* `<origin>` каждого сустава — положение оси относительно родителя (например, `left_hip_joint`: `-0.105 0 0.07`);
* пути к мешам — `package://wheel_legged_description/meshes/...` (нужен ROS).

> Хочешь посмотреть модель в ROS: `roslaunch wheel_legged_description display.launch` (rviz + слайдеры суставов).

---

## 9. Чистим URDF для Isaac Lab

Сырой xacro в Isaac **работать будет плохо**. Скрипт [`scripts/tools/make_isaac_urdf.py`](../scripts/tools/make_isaac_urdf.py)
делает из него правильный URDF (обычный Python, Isaac не нужен):

```bash
python3 scripts/tools/make_isaac_urdf.py
# -> source/wheel_legged/wheel_legged/assets/urdf/wheel_legged.urdf  (+ меши в assets/meshes)
```

Что он исправляет и зачем:

| # | Проблема в экспорте | Что делает скрипт |
|---|---|---|
| 1 | все суставы `continuous` | бедро и колено → `revolute` с пределами (`JOINT_MAP`), колёса остаются `continuous` |
| 2 | в CAD «вперёд» = **+Y**, а Isaac Lab считает «вперёд» = **+X** (`lin_vel_x`, награды) | добавляет корень `base`, повёрнутый на **−90°** вокруг Z; `base_link` приклеен к нему fixed-суставом |
| 3 | колесо — многогранный меш, катится «ступеньками» | коллизия колеса → **сфера R = 78 мм** |
| 4 | массы из сплошной стали (96 кг) | ставит `REAL_MASS` и пропорционально масштабирует инерцию |
| 5 | пути `package://` | относительные `../meshes/...`, меши копируются в пакет |
| 6 | имена CAD (`left_up_1`) | понятные имена звеньев (`left_thigh`, `LINK_MAP`) |

![Оси: CAD vs Isaac](images/custom_robot/12_frames_cad_vs_isaac.png)

![Коллизия колеса: меш vs сфера](images/custom_robot/14_wheel_collision.png)

**Для своего робота поменяй в скрипте:**

```python
JOINT_MAP = {   # имя_в_xacro: (имя_в_Isaac, тип, нижний, верхний, effort, velocity)
    "left_hip_joint":  ("left_hip_joint",  "revolute", -2.6, 0.3, 200.0, 20.0),
    ...
}
LINK_MAP  = {"left_up_1": "left_thigh", ...}
REAL_MASS = {"base_link": 8.0, "left_up_1": 1.2, ...}   # кг
WHEEL_RADIUS = 0.078                                     # м
WHEEL_CENTER = {"left_wheel_1": (-0.02, 0, 0), ...}      # центр колеса в системе звена колеса
```

Пределы суставов подбирай так, чтобы в них входила поза стойки и не было самопересечений
(посмотри, при каких углах детали упираются, в Fusion через *Drive Joints*).

> Изменил CAD → заново экспорт → заново `make_isaac_urdf.py`. Сгенерированный `wheel_legged.urdf` руками не правь.

---

## 10. Описываем робота в Isaac Lab (ArticulationCfg)

Файл [`source/wheel_legged/wheel_legged/robots/wheel_legged_robot.py`](../source/wheel_legged/wheel_legged/robots/wheel_legged_robot.py) —
единственное место, где Isaac Lab узнаёт про робота. Три части:

### 10.1 Откуда грузить (`spawn`)

```python
spawn=sim_utils.UrdfFileCfg(
    asset_path=URDF_PATH,
    fix_base=False,               # робот свободный (не прибит к миру)
    merge_fixed_joints=True,      # base_link сольётся с корнем base
    activate_contact_sensors=True,# нужно, чтобы ловить падение (корпус коснулся земли)
    collider_type="convex_hull",
    self_collision=False,
    joint_drive=...PDGainsCfg(stiffness=0.0, damping=0.0),  # усиления — в actuators ниже
)
```

Isaac сам конвертирует URDF в USD и кэширует его.

### 10.2 Начальная поза (`init_state`)

Поза стойки считается из геометрии ноги (бедро 0.30 м, голень 0.30 м, колесо под бедром на 0.45 м):

![Геометрия стойки](images/custom_robot/13_stand_pose_geometry.png)

Все числа — константы вверху файла, меняешь только их:

```python
THIGH_LEN = 0.30            # бедро: ось бедра -> ось колена, м
SHANK_LEN = 0.30            # голень: ось колена -> ось колеса, м
WHEEL_RADIUS = 0.078        # м
HIP_HEIGHT_IN_BASE = 0.07   # ось бедра над низом корпуса, м
STAND_LEG_LEN = 0.45        # бедро -> колесо в стойке (колесо ровно под бедром), м

# дальше всё считается само (теорема косинусов):
HIP_STAND  = ...            # 0.848 рад
KNEE_STAND = ...            # -1.696 рад
STAND_HEIGHT = STAND_LEG_LEN - HIP_HEIGHT_IN_BASE + WHEEL_RADIUS   # 0.458 м

init_state=ArticulationCfg.InitialStateCfg(
    pos=(0.0, 0.0, STAND_HEIGHT + 0.02),          # +2 см, чтобы не появиться в полу
    joint_pos={
        "right_hip_joint":  HIP_STAND,  "right_knee_joint":  KNEE_STAND,
        "left_hip_joint":  -HIP_STAND,  "left_knee_joint":  -KNEE_STAND,   # зеркальные оси!
        ".*_wheel_joint": 0.0,
    },
)
```

### 10.3 Моторы (`actuators`)

```python
LEG_EFFORT_LIMIT = 24.0      # Нм (пик)          ноги: держат УГОЛ (PD)
LEG_VELOCITY_LIMIT = 30.0    # рад/с
LEG_STIFFNESS = 80.0         # Kp
LEG_DAMPING = 2.0            # Kd

WHEEL_EFFORT_LIMIT = 10.0    # Нм                колёса: держат СКОРОСТЬ
WHEEL_VELOCITY_LIMIT = 40.0  # рад/с
WHEEL_DAMPING = 1.0          # stiffness = 0 -> чистый регулятор скорости
```

⚠ Пределы момента и скорости бери **из даташита своих моторов**. Если в симуляции моторы сильнее реальных,
обученная политика на железе не заработает.

### 10.4 Задача

Робот подключается к среде в `tasks/locomotion/flat_env_cfg.py` (`scene.robot = WHEEL_LEGGED_CFG...`),
а задачи регистрируются в `tasks/locomotion/__init__.py` (`WheelLegged-Flat-v0` и т.д.).
Для нового робота обычно хватает поменять `robots/wheel_legged_robot.py`; имена суставов в среде заданы
регулярками (`.*_hip_joint`, `.*_wheel_joint`), поэтому их удобно сохранить.

---

## 11. Проверка в Isaac Sim

```bash
source ~/env_isaaclab/bin/activate
cd ~/wheel-legged-isaaclab
pip install -e source/wheel_legged          # один раз
python scripts/tools/check_robot.py         # с окном
python scripts/tools/check_robot.py --headless   # только текст
python scripts/tools/check_robot.py --hang       # робот подвешен: проверить знаки углов ног
```

Скрипт печатает суставы, звенья, пределы, массы и высоту корпуса. Должно быть:

* 6 суставов `*_hip_joint`, `*_knee_joint`, `*_wheel_joint` (порядок Isaac выбирает сам);
* `TOTAL MASS` ≈ сумме `REAL_MASS` (сейчас 14.6 кг);
* `action dim: 6`;
* `base z` в начале ≈ 0.46–0.48 м.

Что проверить глазами:
* робот появляется **над** полом в позе стойки, колёса касаются земли;
* «вперёд» робота смотрит по красной оси **+X**;
* **через ~1 с робот падает** — это нормально: он перевёрнутый маятник, а политики ещё нет;
* масса ≈ реальной (не 96 кг!).

Если всё так — можно учить:

```bash
python scripts/rsl_rl/train.py --task WheelLegged-Flat-v0 --headless
```

Дальше — см. [README](../README.md#команды), [SCRIPTS.md](SCRIPTS.md) (все скрипты) и
[YOUR_ROBOT.md](YOUR_ROBOT.md) (краткий чек-лист, если URDF уже есть).

---

## 12. Частые ошибки

| Симптом | Причина | Что сделать |
|---|---|---|
| экспортёр падает / пропускает детали | вложенные компоненты или нет `base_link` | все компоненты в корне, корпус = `base_link` |
| деталь «прилипла» к соседней | тела слились при Extrude (Join вместо New Body) | каждая деталь — New Body |
| сустав крутит не то | перепутаны Component 1 / 2 | Comp 1 = ребёнок, Comp 2 = родитель |
| робот весит ~96 кг, моторы не держат | материал «сталь» на сплошных деталях | `REAL_MASS` в `make_isaac_urdf.py` |
| ноги выворачиваются не в ту сторону | знак угла у зеркальной ноги | `left = −right` для бедра и колена |
| робот едет боком | не повёрнут корень (CAD +Y ≠ Isaac +X) | корень `base` с `rpy="0 0 -π/2"` (делает скрипт) |
| колесо подпрыгивает при езде | коллизия-меш колеса | сфера R = радиус колеса (делает скрипт) |
| робот проваливается / взлетает при старте | неправильный `STAND_HEIGHT` или поза | пересчитай высоту, `pos.z = STAND_HEIGHT + 0.02` |
| сразу падает даже при обучении | моторы слабые / толчки сильные | `check_robot.py`; ↑ `WHEEL_EFFORT_LIMIT`; ослабь `push_robot` |

---

**Источники:** [isaac_gym_tutorial](https://github.com/gholibqasobov/isaac_gym_tutorial),
[fusion2urdf](https://github.com/syuntoku14/fusion2urdf), [Isaac Lab](https://github.com/isaac-sim/IsaacLab).
