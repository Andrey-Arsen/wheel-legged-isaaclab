"""Частичная загрузка модели: переносятся веса, у которых совпадают имя и размер, остальные пропускаются.

Зачем это нужно. У модели, обученной на ровном полу (Flat), актор такой же, как у Rough:
те же 25 входов и те же слои. А критик другой: в Rough он видит ещё карту высот (216 входов вместо 29).
Обычный runner.load() в этом случае падает с ошибкой размеров. load_compatible переносит
актора и его нормализатор входов, а критика оставляет новым, и он доучивается за первые итерации.

Используется в train.py (--init_from) и в play.py / play_keyboard.py (когда обычная загрузка не удалась).
"""

import torch


def load_compatible(runner, path: str, device: str = "cpu") -> None:
    """Загрузить в runner.alg.policy все веса из файла path, подходящие по имени и форме.

    Файл model_N.pt - это словарь; веса сетей лежат в ckpt["model_state_dict"]
    (ключи вида "actor.0.weight", "critic.2.bias", "actor_obs_normalizer._mean", "std").
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    src = ckpt["model_state_dict"]
    model = runner.alg.policy
    dst = model.state_dict()
    loaded, skipped = [], []
    # шум политики: старые модели хранят "std", новые (noise_std_type="log") — "log_std" = ln(std).
    # Переводим одно в другое, чтобы любые модели грузились в любую конфигурацию.
    if "std" in src and "log_std" in dst and "log_std" not in src:
        src = dict(src)
        src["log_std"] = torch.log(src.pop("std").clamp(min=1e-3))
    elif "log_std" in src and "std" in dst and "std" not in src:
        src = dict(src)
        src["std"] = torch.exp(src.pop("log_std"))
    for k, v in src.items():
        if k in dst and dst[k].shape == v.shape:
            dst[k] = v
            loaded.append(k)
        else:
            skipped.append(k)
    model.load_state_dict(dst)
    groups = lambda keys: sorted({k.split(".")[0] for k in keys})  # noqa: E731
    print(f"[INFO] Частичная загрузка из {path}")
    print(f"[INFO]   перенесено : {groups(loaded)}")
    print(f"[INFO]   пропущено  : {groups(skipped) or '-'} (размеры не совпали -> учатся заново)")
