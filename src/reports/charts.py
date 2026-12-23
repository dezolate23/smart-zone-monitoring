"""Графики результатов экспериментов для PDF и Word (PNG, matplotlib без pyplot).

Один рисунок на эксперимент: слева — доли (точность, полнота и т. п.) сгруппированными столбцами в
процентах, справа — по панели на каждое числовое значение (FPS, задержка, ошибки). Подписи
значений — с десятичной запятой, как в интерфейсе."""

from __future__ import annotations

import io

from matplotlib.figure import Figure

PALETTE = ["#2F6DB5", "#E08A1E", "#3A9D5D", "#C8443B", "#7B5AA6", "#8C6D46"]
FONT = "DejaVu Sans"


def _num(v: float) -> str:
    text = f"{v:.2f}" if abs(v) < 100 else f"{v:.0f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text.replace(".", ",")


def metrics_png(
    labels: list[str],
    shares: list[tuple[str, list[float | None]]],
    numerics: list[tuple[str, list[float | None]]],
) -> bytes | None:
    """labels — варианты (методы); shares — [(показатель, доли 0–1)]; numerics — [(показатель с
    единицей, значения)]. None — значения нет. Возвращает PNG или None, если рисовать нечего."""
    shares = [(n, v) for n, v in shares if any(x is not None for x in v)]
    numerics = [(n, v) for n, v in numerics if any(x is not None for x in v)][:4]
    panels = (1 if shares else 0) + len(numerics)
    if not panels or not labels:
        return None
    widths = ([max(2.4, 0.55 * len(labels) * max(1, len(shares)))] if shares else []) + [2.6] * len(
        numerics
    )
    fig = Figure(figsize=(min(sum(widths) + 0.6, 13.5), 3.4), dpi=150)
    gs = fig.add_gridspec(1, panels, width_ratios=widths, wspace=0.45)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.83, bottom=0.27)
    k = 0
    short = [lb if len(lb) <= 18 else lb[:17] + "…" for lb in labels]
    if shares:
        ax = fig.add_subplot(gs[0, 0])
        n = len(shares)
        bw = 0.8 / n
        for j, (name, vals) in enumerate(shares):
            xs = [i - 0.4 + bw * (j + 0.5) for i in range(len(labels))]
            hs = [(v or 0) * 100 for v in vals]
            ax.bar(xs, hs, bw * 0.92, color=PALETTE[j % len(PALETTE)], label=name)
            for x, v in zip(xs, vals, strict=False):
                if v is not None:
                    ax.text(
                        x,
                        v * 100 + 1.5,
                        f"{v * 100:.0f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.5,
                        family=FONT,
                    )
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100], ["0 %", "25 %", "50 %", "75 %", "100 %"], fontsize=7)
        ax.set_xticks(range(len(labels)), short, fontsize=7, rotation=20, ha="right")
        ax.set_title("Доли, %", fontsize=8.5, family=FONT)
        ax.legend(
            fontsize=6.5,
            ncol=min(4, n),
            loc="lower left",
            bbox_to_anchor=(0, 1.08),
            frameon=False,
            prop={"family": FONT, "size": 6.5},
        )
        ax.spines[["top", "right"]].set_visible(False)
        k = 1
    for j, (name, vals) in enumerate(numerics):
        ax = fig.add_subplot(gs[0, k + j])
        ys = list(range(len(labels)))
        ax.barh(ys, [v or 0 for v in vals], color=PALETTE[(j + len(shares)) % len(PALETTE)])
        top = max((v for v in vals if v is not None), default=1) or 1
        for y, v in zip(ys, vals, strict=False):
            ax.text(
                (v or 0) + top * 0.02,
                y,
                "—" if v is None else _num(v),
                va="center",
                fontsize=6.5,
                family=FONT,
            )
        ax.set_xlim(0, top * 1.28)
        ax.set_yticks(ys, short, fontsize=7)
        ax.invert_yaxis()
        ax.tick_params(axis="x", labelsize=6.5)
        ax.xaxis.set_major_formatter(lambda x, _p: _num(x))
        ax.set_title(name, fontsize=8.5, family=FONT)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in fig.axes:
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_family(FONT)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()
