"""Перевод официальных весов RTMDet-tiny (OpenMMLab, Apache-2.0) в ONNX для детектора людей.

Готового ONNX у OpenMMLab нет, а библиотеки mmdet/mmcv не ставятся на Python 3.14, поэтому сеть
RTMDet-tiny описана здесь на чистом PyTorch (CSPNeXt → CSPNeXtPAFPN → RTMDetSepBNHead, как в
mmdetection 3.x, конфигурация rtmdet_tiny_8xb32-300e_coco). Веса загружаются строго: каждый
слой должен найтись в чекпойнте с тем же размером, иначе — ошибка.

Чекпойнт читается с ``weights_only=True``: служебные объекты mmengine (журнал обучения)
заменяются пустыми заглушками, исполняемый код из файла не запускается.

Результат — ``models/rtmdet_tiny_coco.onnx``. Вход: ``image`` (1, 3, 640, 640), float32,
BGR, 0–255, изображение вписано в левый верхний угол, остаток залит 114 (как в mmdetection).
Выходы: ``boxes`` (1, 8400, 4) — рамки x1, y1, x2, y2 в пикселях входа; ``scores`` (1, 8400) —
уверенность класса «человек» (сигмоида). NMS выполняется в программе.

    python scripts/convert_rtmdet.py --checkpoint rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import re
import sys
import warnings
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_URL = (
    "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_tiny_8xb32-300e_coco/"
    "rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth"
)
CHECKPOINT_SHA256_PREFIX = "78e30dcc"  # в имени файла OpenMMLab — начало SHA-256
INPUT_SIZE = 640
STRIDES = (8, 16, 32)
BN_EPS = 1e-5  # SyncBN из конфигурации RTMDet (eps по умолчанию)


# ---------------------------------------------------------------- строительные блоки
class ConvModule(nn.Module):
    """Свёртка без смещения + BatchNorm + SiLU (ConvModule из mmcv)."""

    def __init__(self, cin: int, cout: int, k: int, stride: int = 1, groups: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride, k // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(cout, eps=BN_EPS)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DepthwiseSeparable(nn.Module):
    def __init__(self, cin: int, cout: int, k: int):
        super().__init__()
        self.depthwise_conv = ConvModule(cin, cin, k, groups=cin)
        self.pointwise_conv = ConvModule(cin, cout, 1)

    def forward(self, x):
        return self.pointwise_conv(self.depthwise_conv(x))


class CSPNeXtBlock(nn.Module):
    def __init__(self, c: int, add_identity: bool):
        super().__init__()
        self.conv1 = ConvModule(c, c, 3)
        self.conv2 = DepthwiseSeparable(c, c, 5)
        self.add_identity = add_identity

    def forward(self, x):
        out = self.conv2(self.conv1(x))
        return x + out if self.add_identity else out


class ChannelAttention(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.fc = nn.Conv2d(c, c, 1, bias=True)
        self.act = nn.Hardsigmoid()

    def forward(self, x):
        return x * self.act(self.fc(x.mean(dim=(2, 3), keepdim=True)))


class CSPLayer(nn.Module):
    def __init__(self, cin: int, cout: int, add_identity: bool, channel_attention: bool):
        super().__init__()
        mid = int(cout * 0.5)
        self.main_conv = ConvModule(cin, mid, 1)
        self.short_conv = ConvModule(cin, mid, 1)
        self.final_conv = ConvModule(2 * mid, cout, 1)
        self.blocks = nn.Sequential(CSPNeXtBlock(mid, add_identity))
        self.attention = ChannelAttention(2 * mid) if channel_attention else None

    def forward(self, x):
        y = torch.cat((self.blocks(self.main_conv(x)), self.short_conv(x)), 1)
        if self.attention is not None:
            y = self.attention(y)
        return self.final_conv(y)


class SPPBottleneck(nn.Module):
    """Пулинги 5, 9, 13 (вычисляются последовательно 5→5→5 — результат тот же)."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        mid = cin // 2
        self.conv1 = ConvModule(cin, mid, 1)
        self.pool = nn.MaxPool2d(5, 1, 2)
        self.conv2 = ConvModule(mid * 4, cout, 1)

    def forward(self, x):
        x = self.conv1(x)
        p1 = self.pool(x)
        p2 = self.pool(p1)
        return self.conv2(torch.cat((x, p1, p2, self.pool(p2)), 1))


# ---------------------------------------------------------------- RTMDet-tiny
class CSPNeXt(nn.Module):
    """Основа сети: widen 0.375, deepen 0.167 → каналы 24/48/96/192/384, по одному блоку."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            ConvModule(3, 12, 3, 2), ConvModule(12, 12, 3), ConvModule(12, 24, 3)
        )
        chans = [(24, 48, True), (48, 96, True), (96, 192, True), (192, 384, False)]
        for i, (cin, cout, identity) in enumerate(chans, 1):
            layers = [ConvModule(cin, cout, 3, 2)]
            if i == 4:
                layers.append(SPPBottleneck(cout, cout))
            layers.append(CSPLayer(cout, cout, identity, channel_attention=True))
            setattr(self, f"stage{i}", nn.Sequential(*layers))

    def forward(self, x):
        x = self.stage1(self.stem(x))
        c3 = self.stage2(x)
        c4 = self.stage3(c3)
        return c3, c4, self.stage4(c4)


class CSPNeXtPAFPN(nn.Module):
    def __init__(self, ins=(96, 192, 384), out=96):
        super().__init__()
        self.reduce_layers = nn.ModuleList(
            [ConvModule(ins[2], ins[1], 1), ConvModule(ins[1], ins[0], 1)]
        )
        self.top_down_blocks = nn.ModuleList(
            [CSPLayer(ins[1] * 2, ins[1], False, False), CSPLayer(ins[0] * 2, ins[0], False, False)]
        )
        self.downsamples = nn.ModuleList(
            [ConvModule(ins[0], ins[0], 3, 2), ConvModule(ins[1], ins[1], 3, 2)]
        )
        self.bottom_up_blocks = nn.ModuleList(
            [CSPLayer(ins[0] * 2, ins[1], False, False), CSPLayer(ins[1] * 2, ins[2], False, False)]
        )
        self.out_convs = nn.ModuleList([ConvModule(c, out, 3) for c in ins])
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, feats):
        c3, c4, c5 = feats
        c5r = self.reduce_layers[0](c5)
        p4 = self.top_down_blocks[0](torch.cat((self.up(c5r), c4), 1))
        p4r = self.reduce_layers[1](p4)
        p3 = self.top_down_blocks[1](torch.cat((self.up(p4r), c3), 1))
        n4 = self.bottom_up_blocks[0](torch.cat((self.downsamples[0](p3), p4r), 1))
        n5 = self.bottom_up_blocks[1](torch.cat((self.downsamples[1](n4), c5r), 1))
        return [conv(f) for conv, f in zip(self.out_convs, (p3, n4, n5), strict=True)]


class RTMDetSepBNHead(nn.Module):
    """Отдельные BatchNorm на уровень, общие свёртки (share_conv), предсказания 1×1."""

    def __init__(self, c: int = 96, num_classes: int = 80, levels: int = 3, stacked: int = 2):
        super().__init__()
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        for _ in range(levels):
            self.cls_convs.append(nn.ModuleList([ConvModule(c, c, 3) for _ in range(stacked)]))
            self.reg_convs.append(nn.ModuleList([ConvModule(c, c, 3) for _ in range(stacked)]))
        for n in range(1, levels):  # свёртки общие для уровней, BatchNorm — свои
            for i in range(stacked):
                self.cls_convs[n][i].conv = self.cls_convs[0][i].conv
                self.reg_convs[n][i].conv = self.reg_convs[0][i].conv
        self.rtm_cls = nn.ModuleList([nn.Conv2d(c, num_classes, 1) for _ in range(levels)])
        self.rtm_reg = nn.ModuleList([nn.Conv2d(c, 4, 1) for _ in range(levels)])

    def forward(self, feats):
        cls_out, reg_out = [], []
        for i, (x, stride) in enumerate(zip(feats, STRIDES, strict=True)):
            c, r = x, x
            for layer in self.cls_convs[i]:
                c = layer(c)
            for layer in self.reg_convs[i]:
                r = layer(r)
            cls_out.append(self.rtm_cls[i](c))
            reg_out.append(self.rtm_reg[i](r) * stride)  # exp_on_reg=False у tiny
        return cls_out, reg_out


class RTMDetTiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = CSPNeXt()
        self.neck = CSPNeXtPAFPN()
        self.bbox_head = RTMDetSepBNHead()
        self.register_buffer("mean", torch.zeros(1, 3, 1, 1))
        self.register_buffer("std", torch.ones(1, 3, 1, 1))

    def forward(self, image):
        """image: BGR 0–255 → (рамки xyxy, уверенность «человек») по 8400 точкам."""
        x = (image - self.mean) / self.std
        cls_out, reg_out = self.bbox_head(self.neck(self.backbone(x)))
        boxes, scores = [], []
        for cls, reg, stride in zip(cls_out, reg_out, STRIDES, strict=True):
            h, w = cls.shape[2], cls.shape[3]
            ys, xs = torch.meshgrid(
                torch.arange(h, dtype=torch.float32),
                torch.arange(w, dtype=torch.float32),
                indexing="ij",
            )
            px = (xs * stride).reshape(1, -1)  # точки сетки без сдвига (offset=0, как в RTMDet)
            py = (ys * stride).reshape(1, -1)
            d = reg.flatten(2)  # (1, 4, H*W): расстояния до левого, верхнего, правого, нижнего края
            boxes.append(torch.stack((px - d[:, 0], py - d[:, 1], px + d[:, 2], py + d[:, 3]), -1))
            scores.append(torch.sigmoid(cls[:, 0].flatten(1)))  # класс 0 COCO — человек
        return torch.cat(boxes, 1), torch.cat(scores, 1)


# ---------------------------------------------------------------- загрузка чекпойнта
def _stub(full: str) -> type:
    mod, _, name = full.rpartition(".")
    cls = type(
        name, (), {"__setstate__": lambda self, st: None, "__init__": lambda self, *a, **k: None}
    )
    cls.__module__, cls.__qualname__ = mod, name
    return cls


def safe_load(path: Path) -> dict:
    """torch.load(weights_only=True); чужие классы mmengine → пустые заглушки, numpy — по белому списку."""
    allowed: list = []
    for _ in range(40):
        try:
            with torch.serialization.safe_globals(allowed):
                return torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if m := re.search(r"Unsupported global: GLOBAL ([\w.]+)", msg):
                name = m.group(1)
                if name.startswith("numpy."):
                    mod, _, attr = name.rpartition(".")
                    allowed.append((getattr(importlib.import_module(mod), attr), name))
                else:
                    allowed.append(_stub(name))
                continue
            if m := re.search(r"but got <class '(numpy\.dtypes\.\w+)'>", msg):
                import numpy.dtypes

                allowed.append(getattr(numpy.dtypes, m.group(1).rsplit(".", 1)[1]))
                continue
            raise
    raise RuntimeError("В чекпойнте слишком много незнакомых объектов")


def build(checkpoint: Path) -> RTMDetTiny:
    sd = safe_load(checkpoint)["state_dict"]  # EMA-веса, подготовленные авторами для применения
    model = RTMDetTiny().eval()
    own = model.state_dict()
    mapped, unexpected = {}, []
    for k, v in sd.items():
        key = {"data_preprocessor.mean": "mean", "data_preprocessor.std": "std"}.get(k, k)
        if key not in own:
            unexpected.append(k)
            continue
        mapped[key] = v.reshape(own[key].shape) if key in ("mean", "std") else v
    missing = [k for k in own if k not in mapped]
    if missing or unexpected:
        raise RuntimeError(f"Веса не совпадают с сетью: нет {missing[:5]}, лишние {unexpected[:5]}")
    for k, v in mapped.items():
        if own[k].shape != v.shape:
            raise RuntimeError(f"Размер слоя {k}: {tuple(v.shape)} ≠ {tuple(own[k].shape)}")
    model.load_state_dict(mapped, strict=True)
    return model


def export_onnx(checkpoint: Path, out: Path) -> Path:
    model = build(checkpoint)
    dummy = torch.full((1, 3, INPUT_SIZE, INPUT_SIZE), 114.0)
    out.parent.mkdir(parents=True, exist_ok=True)
    if importlib.util.find_spec("onnx") is None:
        # Пакет onnx экспортёру нужен только чтобы вставить пользовательские функции onnxscript;
        # в RTMDet только стандартные операции, и без них шаг возвращает модель без изменений.
        from torch.onnx._internal.torchscript_exporter import onnx_proto_utils

        onnx_proto_utils._add_onnxscript_fn = lambda model_bytes, _opsets: model_bytes
    tmp = out.with_suffix(".onnx.part")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # старый экспортёр: не нужен onnxscript
        torch.onnx.export(
            model,
            (dummy,),
            str(tmp),
            input_names=["image"],
            output_names=["boxes", "scores"],
            opset_version=17,
            dynamo=False,
        )
    tmp.replace(out)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", required=True, type=Path, help=f"файл весов ({CHECKPOINT_URL})")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "rtmdet_tiny_coco.onnx")
    args = ap.parse_args()
    out = export_onnx(args.checkpoint, args.out)
    print(f"ONNX сохранён: {out} ({out.stat().st_size / 2**20:.1f} МБ)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
