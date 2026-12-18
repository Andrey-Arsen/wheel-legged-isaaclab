# Установка и обучение с нуля

Инструкция ведёт от чистого компьютера до обученной модели `model_N.pt` и файла `policy.onnx`.
Команды даны для Ubuntu. Отличия для Windows собраны в конце раздела 2.

Проект проверен на такой конфигурации:

| | |
|---|---|
| ОС | Ubuntu 22.04.5 |
| Видеокарта | RTX 5080 16 ГБ, драйвер 580.196.07 |
| Isaac Sim | 5.1.0 (pip-пакет) |
| Isaac Lab | 2.3.2 |
| Python | 3.11 |
| PyTorch | 2.7.0 + CUDA 12.8 |
| rsl-rl-lib | 3.1.2 (ставится вместе с Isaac Lab) |

## Содержание

0. [Что нужно](#0-что-нужно)
1. [Какие версии ставить](#1-какие-версии-ставить)
2. [Установка Isaac Sim и Isaac Lab](#2-установка-isaac-sim-и-isaac-lab)
3. [Установка проекта](#3-установка-проекта)
4. [Обучение на ровном полу](#4-обучение-на-ровном-полу)
5. [Как понять, что обучение идёт](#5-как-понять-что-обучение-идёт)
6. [Просмотр модели и экспорт](#6-просмотр-модели-и-экспорт)
7. [Обучение на неровной местности](#7-обучение-на-неровной-местности)
8. [Где что лежит после обучения](#8-где-что-лежит-после-обучения)
9. [Частые ошибки](#9-частые-ошибки)
10. [Isaac Sim 6 и Isaac Lab 3](#10-isaac-sim-6-и-isaac-lab-3)

---

## 0. Что нужно

| | Минимум | Комментарий |
|---|---|---|
| Видеокарта | NVIDIA RTX, от 8 ГБ памяти | AMD, Intel и Mac не подходят: физика считается на CUDA. С 8 ГБ запускай обучение с `--num_envs 1024` |
| Драйвер NVIDIA | 580 или новее | NVIDIA рекомендует 580.65.06+ для Linux и 580.88+ для Windows |
| ОС | Ubuntu 22.04 / 24.04 или Windows 11 | Ubuntu 20.04 не подходит для pip-установки (нужна GLIBC 2.35+) |
| Оперативная память | 32 ГБ | с 16 ГБ работает, но медленно |
| Диск | 40 ГБ свободно | окружение с Isaac Sim занимает около 21 ГБ, плюс кэши шейдеров и логи |

Проверка:

```bash
nvidia-smi              # видна видеокарта и Driver Version >= 580
ldd --version | head -1 # GLIBC 2.35 или выше
df -h ~                 # хватает ли места
```

## 1. Какие версии ставить

Isaac Sim и Isaac Lab выходят парами, и проект привязан к API Isaac Lab 2.3.
Ставь **Isaac Lab 2.3.2**. Он работает с Isaac Sim 4.5, 5.0 и 5.1:

| Isaac Sim | Isaac Lab | Python | Этот проект |
|---|---|---|---|
| 5.1 | 2.3.2 | 3.11 | проверено, рекомендуется |
| 5.0 | 2.3.2 | 3.11 | Isaac Lab официально поддерживает эту пару, с проектом не проверялось |
| 4.5 | 2.3.2 | 3.10 | то же |
| 4.5 / 5.0 | 2.0 – 2.2 | | не запустится: там rsl-rl-lib 2.x, а скрипты рассчитаны на 3.x |
| 6.x | 3.0 | 3.12 | не запустится без переделки кода, см. [раздел 10](#10-isaac-sim-6-и-isaac-lab-3) |

Источник таблицы совместимости: README репозитория Isaac Lab, раздел *Isaac Sim Compatibility*.

### Если у тебя уже стоит другая версия

Ничего удалять не нужно. Isaac Sim 5.1 из pip ставится внутрь отдельного виртуального окружения
и не трогает другие установки: архив Isaac Sim 6 в отдельной папке, другое окружение conda и т.п.
Просто создай новое окружение по разделу 2 и склонируй Isaac Lab 2.3.2 в новую папку.

Узнать, что стоит в активном окружении:

```bash
pip show isaacsim isaaclab rsl-rl-lib torch | grep -E "^(Name|Version)"
```

Если у тебя уже есть склонированный Isaac Lab другой версии, переключи его или склонируй рядом:

```bash
cd ~/IsaacLab && git fetch --tags && git checkout v2.3.2     # переключить
git clone --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab_2_3   # или рядом
```

После `git checkout` нужно заново выполнить `./isaaclab.sh --install rsl_rl` в окружении Python 3.11.

## 2. Установка Isaac Sim и Isaac Lab

Используется pip-установка Isaac Sim: Isaac Sim ставится как обычный Python-пакет, отдельно
скачивать его не нужно. Все команды выполняются в обычном терминале.

### 2.1. Системные пакеты и окружение Python

```bash
sudo apt update && sudo apt install -y git cmake build-essential

# менеджер окружений uv (можно conda, см. ниже)
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc

# окружение с Python 3.11 (для Isaac Sim 5.x нужен именно 3.11)
uv venv --python 3.11 --seed ~/env_isaaclab
source ~/env_isaaclab/bin/activate
python --version        # Python 3.11.x
```

Вариант с conda вместо uv:

```bash
conda create -n env_isaaclab python=3.11 -y
conda activate env_isaaclab
```

Окружение нужно активировать в каждом новом терминале: `source ~/env_isaaclab/bin/activate`
(или `conda activate env_isaaclab`). Почти все ошибки вида `No module named ...` появляются из-за того,
что окружение не активировано.

### 2.2. Isaac Sim и PyTorch

```bash
pip install --upgrade pip
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
```

Скачивается около 15 ГБ, это занимает 10–40 минут в зависимости от интернета.

Для Isaac Sim 4.5 или 5.0 поменяй версию в первой команде (`==4.5.0` или `==5.0.0`).
Для 4.5 окружение должно быть на Python 3.10.

### 2.3. Первый запуск Isaac Sim

```bash
isaacsim
```

При первом запуске:

1. В терминале спросят про лицензию: `Do you accept the EULA? (Yes/No):` — ответь `Yes`.
2. Isaac Sim скачивает расширения и компилирует шейдеры. Это 5–10 минут, окно может долго
   оставаться серым или не отвечать. Не закрывай его.
3. Открывается окно Isaac Sim с пустой сценой. Значит, установка работает. Закрой окно.

Следующие запуски занимают 30–90 секунд.

### 2.4. Isaac Lab 2.3.2

```bash
git clone --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab
cd ~/IsaacLab
./isaaclab.sh --install rsl_rl      # ставит пакеты isaaclab* и библиотеку rsl_rl
```

Проверка: должно открыться окно с пустой чёрной сценой, закрыть его можно Ctrl+C в терминале.

```bash
python scripts/tutorials/00_sim/create_empty.py
```

Проверка обучения на примере из Isaac Lab (необязательно, 2–3 минуты):

```bash
python scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Cartpole-v0 --headless --max_iterations 50
```

Если `--install` упал:

| Сообщение | Что сделать |
|---|---|
| `No module named 'pkg_resources'` при сборке `flatdict` | `pip install "setuptools<81" && pip install --no-build-isolation flatdict==4.0.1`, затем повторить `--install` |
| после установки `python -c "import torch; print(torch.__version__)"` показывает не `2.7.0+cu128` | повторить команду установки PyTorch из шага 2.2 |

### Windows 11

Порядок тот же, отличаются команды. На Windows проект не проверялся.

* Включи поддержку длинных путей (Long Paths) в Windows, иначе pip может не распаковать Isaac Sim.
* Окружение: `conda create -n env_isaaclab python=3.11` и `conda activate env_isaaclab`.
* Isaac Lab: `isaaclab.bat --install rsl_rl` вместо `./isaaclab.sh --install rsl_rl`.
* В путях обратный слеш: `python scripts\rsl_rl\train.py ...`.

## 3. Установка проекта

```bash
git clone https://github.com/Andrey-Arsen/wheel-legged-isaaclab.git ~/wheel-legged-isaaclab
cd ~/wheel-legged-isaaclab
pip install -e source/wheel_legged
```

`pip install -e` ставит пакет `wheel_legged` в режиме редактирования: правки в коде
применяются сразу, переустанавливать пакет не нужно.

Все дальнейшие команды запускаются **из корня репозитория** (`~/wheel-legged-isaaclab`).
Скрипты сохраняют и ищут модели в папке `logs/` относительно текущей папки терминала.

Проверка, что задачи зарегистрированы:

```bash
python scripts/list_envs.py
```

Должна напечататься таблица из 4 задач: `WheelLegged-Flat-v0`, `WheelLegged-Flat-Play-v0`,
`WheelLegged-Rough-v0`, `WheelLegged-Rough-Play-v0`.

Проверка робота без обучения:

```bash
python scripts/tools/check_robot.py --headless
```

В отчёте должно быть: 6 суставов (`left/right_hip_joint`, `knee_joint`, `wheel_joint`),
`TOTAL MASS: 14.60 kg`, `action dim: 6`, `obs dims: {'policy': (25,), 'critic': (29,)}`.
После этого робот падает примерно через секунду. Так и должно быть: нейросети ещё нет,
а без управления двуногий колёсный робот не стоит.

## 4. Обучение на ровном полу

```bash
python scripts/rsl_rl/train.py --task WheelLegged-Flat-v0 --headless
```

`--headless` запускает без окна, так обучение быстрее. Чтобы смотреть на роботов во время
обучения, убери `--headless` и уменьши число роботов: `--num_envs 256`.

Что происходит после запуска:

1. 30–90 с: запускается Isaac Sim.
2. Только при первом запуске: URDF робота конвертируется в USD (несколько секунд).
3. Создаются 4096 копий робота, по клетке 2.5 × 2.5 м на каждого.
4. Начинаются итерации. Каждая итерация: каждый робот делает 24 шага (98 304 шага всего),
   затем PPO обновляет нейросеть. После каждой итерации в терминале печатается блок статистики.

Время на RTX 5080: 0.35–0.45 с на итерацию, 3000 итераций (значение по умолчанию) занимают 20–25 минут.
Робот перестаёт падать примерно к 75-й итерации. Модель, на которой записаны видео в `media/`,
обучалась 150 итераций (около минуты).

Остановить обучение можно в любой момент клавишами Ctrl+C. Модели, сохранённые до этого, остаются.

Полезные параметры:

| Параметр | Что делает |
|---|---|
| `--num_envs 1024` | меньше роботов: меньше памяти видеокарты, обучение медленнее |
| `--max_iterations 500` | сколько итераций учить |
| `--run_name test1` | добавить имя к папке запуска |
| `--resume --load_run 2026-12-10_18-51-32` | продолжить обучение с последней модели этого запуска |
| `--seed 1` | другое случайное зерно |

## 5. Как понять, что обучение идёт

### Вывод в терминале

Пример блока одной итерации (начало обучения, сокращено):

```
                         Learning iteration 2/3000
                       Computation: 225141 steps/s (collection: 0.377s, learning 0.060s)
             Mean action noise std: 0.98
                       Mean reward: -7.80
               Mean episode length: 36.80
Episode_Reward/track_lin_vel_xy_exp: 0.0207
     Episode_Reward/base_height_l2: -0.0193
               ...
Episode_Termination/bad_orientation: 0.9500
                    Iteration time: 0.44s
                               ETA: 00:21:57
```

| Строка | Что значит | Чего ждать |
|---|---|---|
| `Mean reward` | средняя награда за эпизод | растёт: от отрицательных значений к положительным |
| `Mean episode length` | средняя длина эпизода в шагах, максимум 1000 (20 с) | растёт до 1000, когда робот перестаёт падать |
| `Mean action noise std` | случайность действий | медленно уменьшается от 1.0 |
| `Episode_Reward/<имя>` | вклад каждой награды и штрафа из `RewardsCfg` | `track_*` растут, штрафы уменьшаются по модулю |
| `Episode_Termination/bad_orientation` | доля эпизодов, закончившихся падением | падает к нулю, `time_out` растёт к 1 |
| `ETA` | сколько осталось | |

### Графики (tensorboard)

Во втором терминале:

```bash
source ~/env_isaaclab/bin/activate
cd ~/wheel-legged-isaaclab
tensorboard --logdir logs/rsl_rl
```

Открой в браузере http://localhost:6006. Главные графики: `Train/mean_reward`,
`Train/mean_episode_length`, `Episode_Reward/track_lin_vel_xy_exp`.

## 6. Просмотр модели и экспорт

```bash
python scripts/rsl_rl/play.py --task WheelLegged-Flat-Play-v0
```

Скрипт берёт самую новую папку в `logs/rsl_rl/wheel_legged_flat/` и в ней модель с самым
большим номером. Открывается окно с 16 роботами, которые ездят по случайным командам.
Одновременно модель сохраняется в `exported/policy.pt` и `exported/policy.onnx`.

Конкретная модель:

```bash
python scripts/rsl_rl/play.py --task WheelLegged-Flat-Play-v0 --load_run 2026-12-10_18-51-32
python scripts/rsl_rl/play.py --task WheelLegged-Flat-Play-v0 \
    --checkpoint logs/rsl_rl/wheel_legged_flat/2026-12-10_18-51-32/model_149.pt
```

Видео без окна (сохраняется в `<папка модели>/videos/play/`):

```bash
python scripts/rsl_rl/play.py --task WheelLegged-Flat-Play-v0 --headless --video --video_length 500 --follow
```

Управление одним роботом с клавиатуры:

```bash
python scripts/rsl_rl/play_keyboard.py
```

Клавиши нажимаются в окне Isaac Sim, а не в терминале: сначала кликни мышкой по картинке.
W/S — вперёд/назад, A/D — поворот, пробел — стоп, R — сброс, C — камера.

## 7. Обучение на неровной местности

Начинать лучше с модели, обученной на ровном полу: робот уже умеет держать баланс.

```bash
python scripts/rsl_rl/train.py --task WheelLegged-Rough-v0 --headless \
    --init_from logs/rsl_rl/wheel_legged_flat/<папка>/model_<N>.pt
```

В начале в терминале появятся строки `перенесено: ['actor', ...]` и `пропущено: ['critic', ...]`.
Так и должно быть: у критика в Rough другой размер входа (он видит карту высот), поэтому он
учится заново, а актор переносится целиком.

По умолчанию 6000 итераций, около 1 часа на RTX 5080. Как растёт сложность, видно на графике
`Curriculum/terrain_levels` в tensorboard (уровни от 0 до 9).

Просмотр:

```bash
python scripts/rsl_rl/play.py --task WheelLegged-Rough-Play-v0
python scripts/rsl_rl/play_keyboard.py --task WheelLegged-Rough-Play-v0
```

## 8. Где что лежит после обучения

```
logs/rsl_rl/wheel_legged_flat/2026-12-10_18-51-32/     папка одного запуска (дата и время старта)
├── model_0.pt, model_100.pt, ...                      веса сетей, каждые 100 итераций и в конце
├── params/env.yaml, params/agent.yaml                 все настройки среды и PPO этого запуска
├── events.out.tfevents.*                              данные для tensorboard
├── git/                                               состояние репозитория на момент запуска
└── exported/policy.pt, policy.onnx                    появляются после play.py
```

Обученная модель — это файл `model_N.pt`. Для использования вне Isaac Lab (на реальном роботе,
в другом симуляторе, в браузере) нужен `exported/policy.onnx`: вход 25 чисел в порядке из
`ObservationsCfg.PolicyCfg` в `flat_env_cfg.py`, выход 6 чисел (4 угла ног, 2 скорости колёс).

Папки `logs/`, `outputs/` и `videos/` в git не попадают (см. `.gitignore`).

## 9. Частые ошибки

| Ошибка или симптом | Причина | Что сделать |
|---|---|---|
| `ModuleNotFoundError: No module named 'isaacsim'` или `'isaaclab'` | окружение не активировано | `source ~/env_isaaclab/bin/activate` |
| `No module named 'wheel_legged'` или пустая таблица в `list_envs.py` | проект не установлен | `pip install -e source/wheel_legged` из корня репозитория |
| `gymnasium.error.NameNotFound: Environment WheelLegged-...` | опечатка в `--task` | имена задач см. `python scripts/list_envs.py` |
| `Please install the correct version of RSL-RL` | Isaac Lab старше 2.3 | поставить Isaac Lab 2.3.2 (раздел 1) |
| первый запуск висит на сером окне | компилируются шейдеры | подождать 5–10 минут |
| `CUDA out of memory` | мало памяти видеокарты | `--num_envs 1024` или меньше |
| `play.py` не находит модель: `No runs present in the directory` или `FileNotFoundError: .../logs/rsl_rl/...` | терминал не в корне репозитория или обучения ещё не было | `cd ~/wheel-legged-isaaclab`; проверить, что есть `logs/rsl_rl/wheel_legged_flat/` |
| `play.py --checkpoint model_100.pt` не находит файл | в `play.py` `--checkpoint` — это путь к файлу | указать путь целиком: `logs/rsl_rl/.../model_100.pt` |
| клавиши в `play_keyboard.py` не работают, буквы печатаются в терминале | фокус в терминале | кликнуть мышкой по окну Isaac Sim |
| в Rough-обучении `normal expects all elements of std >= 0.0` | NaN в данных | в этой версии исправлено (`base_height_l2_safe`, защита в `train.py`, `noise_std_type="log"`); если появилось после твоих изменений, ищи, какая награда даёт inf |
| `No space left on device` | закончилось место на диске | кэш Isaac Sim лежит в `~/.cache/ov`, логи в `~/.nvidia-omniverse/logs`, старые запуски в `logs/rsl_rl/` |
| `Exception: ... ProxyArray`, `No module named 'isaaclab_physx'` и похожие | запуск на Isaac Lab 3 | использовать Isaac Lab 2.3.2 или см. раздел 10 |

## 10. Isaac Sim 6 и Isaac Lab 3

Isaac Sim 6.x работает только с Isaac Lab 3.0, а в нём изменился API. Код этого проекта на нём
не запустится. Самый простой путь — поставить рядом Isaac Sim 5.1 + Isaac Lab 2.3.2 по разделу 2.
Это отдельное окружение, установку Isaac Sim 6 оно не трогает.

Для тех, кто захочет перенести проект на Isaac Lab 3.0, основные отличия из официального
руководства *Migrating to 3.0* (в документации Isaac Lab):

| Что | Isaac Lab 2.3 (этот проект) | Isaac Lab 3.0 |
|---|---|---|
| Python | 3.11 | 3.12 |
| Запуск обучения | `python scripts/rsl_rl/train.py ...` | `uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task ...` |
| Данные робота и датчиков (`robot.data.joint_pos`, `ray_hits_w`) | `torch.Tensor` | `ProxyArray`, тензор через `.torch` — нужно поправить `mdp/rewards.py` и `play_keyboard.py` |
| Пределы моторов | `effort_limit_sim`, `velocity_limit_sim` | `joint_effort_limit`, `joint_velocity_limit` (старые имена пока работают с предупреждением) |
| Кватернионы | `(w, x, y, z)` | `(x, y, z, w)` (в этом проекте кватернионы явно не задаются) |
| Камера (`env_cfg.viewer`) | `ViewerCfg` | устарел, см. руководство |
| Запись видео | `gym.wrappers.RecordVideo` | заменена |

Скрипты `train.py` и `play.py` в этом случае проще взять из Isaac Lab 3.0 и заново добавить в них
изменения проекта (они помечены в коде `[проект]`).
