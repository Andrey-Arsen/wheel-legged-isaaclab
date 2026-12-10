"""Загрузка модели "что подходит": переносит веса, у которых совпадают имя и размер, остальные пропускает.

Зачем: модель, обученная на ровном полу (Flat), имеет такого же актора, как Rough
(те же 25 входов, те же слои), но другого критика (в Rough он видит ещё и карту высот).
Обычный runner.load() в таком случае падает с ошибкой размеров, а эта функция переносит
актора (и его нормализатор), а критика оставляет новым.
"""

import torch


def load_compatible(runner, path: str, device: str = "cpu") -> None:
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
