"""图 1 的矢量绘制。所有几何尺寸单位为 pt，左上角为 (0, 0)，y 轴向下。"""
import math

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

WIDTH, HEIGHT = 252, 197
INK = "#182334"
GRAY = "#475461"
EDGE = "#89939E"
RULE = "#C8CED5"
FILL = "#E9EDF2"
PANEL = "#F4F5F7"
WHITE = "#FFFFFF"
PACE = "#D90022"
TRANSFER = "#0036DF"


def register_fonts(paths):
    for key, path in zip(("T", "TB", "TI", "TBI"), paths, strict=True):
        pdfmetrics.registerFont(TTFont(key, str(path)))


def label_span(text, size, font):
    return pdfmetrics.stringWidth(text, font, size)


class Figure:
    def __init__(self, path, pacing_color, pacing_fill, transfer_color, pool):
        self.pool = pool
        self.pacing_color = pacing_color
        self.pacing_fill = pacing_fill
        self.transfer_color = transfer_color
        self.c = canvas.Canvas(
            str(path), pagesize=(WIDTH, HEIGHT), invariant=True, initialFontName="T"
        )
        self.c.setLineCap(1)
        self.c.setLineJoin(1)
        self.c.setTitle("IMVFC-SPL fitting, recovery, and reciprocal transfer")
        self.c.setAuthor("")

    def text(self, x, y, text, size=9, *, font="T", color=INK, align="center"):
        width = label_span(text, size, font)
        offset = {"left": 0, "center": width / 2, "right": width}[align]
        if x - offset < 0 or x - offset + width > WIDTH:
            raise ValueError(f"Label outside the figure: {text!r}")
        self.c.setFont(font, size)
        self.c.setFillColor(HexColor(color))
        self.c.drawString(x - offset, HEIGHT - y - 0.29 * size, text)

    def math(self, x, y, tokens, size=9, align="center"):
        spans = []
        for token in tokens:
            if isinstance(token, str):
                token = sym(token)
            text, lower, upper, font, color, accent = token
            body = label_span(text, size, font)
            indices = max(label_span(i, size * 0.69, "TI") for i in (lower, upper))
            spans.append((token, body, body + (0.35 + indices if indices else 0)))
        if align == "center":
            x -= sum(span[2] for span in spans) / 2
        for (text, lower, upper, font, color, accent), body, width in spans:
            self.text(x, y, text, size, font=font, color=color, align="left")
            if lower:
                self.text(x + body + 0.28, y + 0.27 * size, lower, size * 0.69,
                          font="TI", color=color, align="left")
            if upper:
                self.text(x + body + 0.28, y - 0.40 * size, upper, size * 0.69,
                          font="TI", color=color, align="left")
            if accent == "hat":
                middle = x + 0.62 * body
                self.line([(middle - 2.0, y - 0.51 * size), (middle, y - 0.69 * size),
                           (middle + 2.05, y - 0.51 * size)], color, 0.60)
            elif accent == "tilde":
                self.line([(x + 0.1, y - 0.57 * size), (x + 1.4, y - 0.68 * size),
                           (x + 2.75, y - 0.57 * size), (x + 4.05, y - 0.62 * size)], color, 0.55)
            x += width

    def line(self, points, color=GRAY, width=0.65, dash=()):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(width)
        self.c.setDash(dash)
        p = self.c.beginPath()
        for k, (x, y) in enumerate(points):
            if k == 0:
                p.moveTo(x, HEIGHT - y)
            else:
                p.lineTo(x, HEIGHT - y)
        self.c.drawPath(p)
        self.c.setDash(())

    def rect(self, x, y, w, h, fill, stroke=None, width=0.56):
        self.c.setFillColor(HexColor(fill))
        if stroke:
            self.c.setStrokeColor(HexColor(stroke))
            self.c.setLineWidth(width)
        self.c.rect(x, HEIGHT - y - h, w, h, stroke=bool(stroke), fill=True)

    def polygon(self, points, color, stroke=None, width=0.68):
        self.c.setFillColor(HexColor(color))
        if stroke:
            self.c.setStrokeColor(HexColor(stroke))
            self.c.setLineWidth(width)
        path = self.c.beginPath()
        path.moveTo(points[0][0], HEIGHT - points[0][1])
        for x, y in points[1:]:
            path.lineTo(x, HEIGHT - y)
        path.close()
        self.c.drawPath(path, stroke=bool(stroke), fill=True)

    def arrow(self, points, color=GRAY, width=0.85, size=3.0, dash=()):
        start, end = points[-2:]
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = math.hypot(dx, dy)
        ux, uy = size * dx / length, size * dy / length
        px, py = end
        self.line([*points[:-1], (px - 0.72 * ux, py - 0.72 * uy)], color, width, dash)
        self.polygon([end, (px - ux + .48 * uy, py - uy - .48 * ux),
                      (px - ux - .48 * uy, py - uy + .48 * ux)], color)

    def circle(self, x, y, r, fill=WHITE, stroke=GRAY, width=0.71):
        self.c.setFillColor(HexColor(fill))
        self.c.setStrokeColor(HexColor(stroke))
        self.c.setLineWidth(width)
        self.c.circle(x, HEIGHT - y, r, stroke=1, fill=1)

    def marker(self, x, y, kind, r=1.72, fill=WHITE):
        if kind == 0:
            self.circle(x, y, r, fill)
        elif kind == 1:
            self.rect(x - r, y - r, 2 * r, 2 * r, fill, GRAY, .68)
        else:
            self.polygon([(x, y - r*1.15), (x + r*1.15, y), (x, y + r*1.15),
                          (x - r*1.15, y)], fill, GRAY)

    def strip(self, x, y, w, h, count, fill=FILL, stroke=EDGE):
        self.rect(x, y - h / 2, w, h, fill, stroke)
        for i in range(1, count):
            left = x + i * w / count
            self.line([(left, y - h / 2), (left, y + h / 2)], stroke, .46)


def sym(text, lower="", upper="", *, font="TI", color=INK, accent=""):
    return text, lower, upper, font, color, accent


def roman(text):
    return sym(text, font="T")


def add_title(fig, y, text, suffix=None):
    fig.text(7, y, text, 10.5, font="TB", align="left")
    if suffix:
        fig.text(245, y, suffix, 8.4, font="TI", color=GRAY, align="right")


def views(fig, left, top, *, imputed):
    """Show full view blocks, with one selected missing row repeated across the figure."""
    width, row_h, rows = 29, 5.3, 4
    for dx, dy in ((8, -5.4), (4, -2.7), (0, 0)):
        fig.rect(left + dx, top + dy, width, row_h * rows, WHITE, EDGE)
        for row in range(rows):
            y = top + dy + (row + .5) * row_h
            is_missing = dx == 0 and row == 2
            if is_missing:
                if imputed:
                    fig.strip(left, y, width, row_h, 4, fig.pacing_fill, fig.pacing_color)
                else:
                    fig.line([(left + 1.35, y), (left + width - 1.35, y)],
                             EDGE, .72, (1.65, 1.15))
            else:
                fig.strip(left + dx, y, width, row_h, 4, FILL if dx == 0 else PANEL)


def matrix(fig, x, y, w, h, rows, cols):
    for j in range(rows):
        fig.strip(x - w / 2, y - h / 2 + (j + .5) * h / rows, w, h / rows, cols)


def prototypes(fig, x, y):
    for j in range(3):
        shift = (j - 1) * 5.95
        fig.marker(x - 9.1, y + shift, j, r=1.38, fill=FILL)
        fig.strip(x - 5.8, y + shift, 13.0, 3.8, 3, WHITE)


def state(fig):
    """缺失行的同一个 s 分别指向加权拟合和更新步长。"""
    accent = fig.pacing_color
    fig.math(9, 30.4, [roman("Prior loss "), "E"], 8.95, align="left")
    fig.math(9, 42, [roman("Pace "), "t", roman("/"), "T"], 8.95, align="left")
    fig.arrow([(55.6, 30.2), (62, 30.2), (62, 36.5), (70.4, 36.5)], GRAY, .75)
    fig.line([(55.6, 42), (62, 42), (62, 36.5)], GRAY, .75)
    fig.circle(82.4, 36.5, 10.8, fig.pacing_fill, accent, .88)
    fig.text(82.4, 36, "s", 15.15, font="TBI", color=accent)
    fig.line([(93.5, 36.5), (209.3, 36.5)], accent, .98)
    for x in (119.5, 209.3):
        fig.arrow([(x, 36.5), (x, 55.4)], accent, .98, 3.45)
    fig.circle(119.5, 36.5, 1.32, accent, accent, .25)
    fig.text(156.1, 30.05, "Shared self-paced weight", 8.9, font="TB", color=accent)
    fig.math(138.1, 47.4, [sym("w", color=accent), sym(" = ", font="T", color=accent),
                           sym("s", font="TBI", color=accent)], 9.5)
    fig.math(228.6, 47.4, [sym("Step ", font="T", color=accent),
                           sym("s", font="TBI", color=accent)], 9.3)


def fit_and_recover(fig):
    accent = fig.pacing_color
    # Feature rows feed the fit. Fitting produces the inputs to the joint prediction.
    fig.text(34.3, 63.25, "Current views", 9.45, font="TB")
    views(fig, 18.1, 75.4, imputed=True)
    fig.math(34.5, 104.5, [sym("X", "", "(v)", font="TBI", accent="tilde")], 8.95)
    fig.arrow([(56.8, 84.3), (77.2, 84.3)], INK, .93, 3.45)

    fig.math(119.5, 63.25, [sym("Fuzzy fit ", font="TB"), sym("Φ", "t", font="T")], 9.6)
    matrix(fig, 89.2, 84.3, 15.5, 16.2, 3, 3)
    matrix(fig, 119.0, 84.3, 15.5, 16.2, 3, 3)
    fig.line([(98.4, 84.3), (110.6, 84.3)], GRAY, .77, (1.42, 1.03))
    fig.math(104.2, 77.55, [sym("P", "v", font="TBI")], 8.4)
    prototypes(fig, 148.4, 84.3)
    for x, name, hi in ((89.2, "U", "(v)"), (119.0, "U", ""), (148.4, "Z", "(v)")):
        fig.math(x, 98.4, [sym(name, "", hi, font="TBI")], 8.65)
    fig.text(119.5, 107.2, "Weighted loss + geometry", 8.45)

    fig.text(209.3, 63.25, "Recover row", 9.33, font="TB")
    fig.arrow([(158.1, 84.3), (173.7, 84.3)], INK, .93, 3.45)
    fig.strip(177, 84.3, 24.0, 5.35, 4, WHITE, GRAY)
    fig.strip(222, 84.3, 24.0, 5.35, 4, fig.pacing_fill, accent)
    fig.math(189.0, 75.05, [sym("f", font="TBI", accent="hat")], 9.85)
    fig.math(234.0, 75.1, [sym("f", font="TBI")], 9.85)
    fig.arrow([(189, 87.55), (189, 91), (204, 98.1)], accent, .78, 3.05)
    fig.arrow([(234, 87.55), (234, 91), (219, 98.1)], accent, .78, 3.05)
    fig.text(188.5, 96.9, "s", 9.3, font="TBI", color=accent)
    fig.math(238.5, 95.5, [sym("1 − ", font="T", color=accent),
                            sym("s", font="TBI", color=accent)], 8.3)
    fig.strip(199.1, 102.4, 24.7, 5.75, 4, fig.pacing_fill, accent)
    fig.math(237.1, 105.3, [sym("f", "", "new", font="TBI")], 8.65)

    # A single back edge carries the new estimate to the next sweep.
    fig.arrow([(211.5, 106.25), (211.5, 116.7), (11.9, 116.7), (11.9, 88.65),
               (17.1, 88.65)], EDGE, .76, 3.1, (2.0, 1.2))
    fig.rect(80, 112.4, 92, 8.4, WHITE)
    fig.text(126, 116.5, "Write back for next sweep", 8.52, font="TI", color=GRAY)


def training_panel(fig):
    fig.rect(1, 1, 250, 123.4, WHITE, RULE, .65)
    fig.rect(1.6, 1.6, 248.8, 16.5, PANEL)
    add_title(fig, 9.8, "(a) Self-paced fitting and recovery")
    state(fig)
    fit_and_recover(fig)


def transfer_operator(fig):
    """中心是第 j 个接收者处的加权平均。箭头表示汇聚和返回。"""
    # The observation graph determines W and fitted U provides the values to transfer.
    link = fig.transfer_color or GRAY
    label = fig.transfer_color or INK
    fig.math(156, 151.7, [roman("Fitted "), sym("U", font="TBI")], 8.5)
    fig.arrow([(156, 156.3), (156, 164.9)], GRAY, .72, 2.75)
    for dy in (-6.25, 0, 6.25):
        for x in (135.5, 176.5):
            fig.circle(x, 171.1 + dy, 1.92, FILL)
        fig.arrow([(138, 171.1 + dy), (150.6, 171.1 + .25*dy)], link, .61, 2.36)
        fig.arrow([(161.1, 171.1 + .25*dy), (174, 171.1 + dy)], link, .61, 2.36)
    fig.circle(156, 171.1, 4.98, WHITE)
    fig.math(155.75, 170.8, [sym(fig.pool, "j", font="TBI" if fig.pool == "p" else "TI")], 8)
    fig.math(156, 187.0, [sym("U", "", "+", font="TBI", color=label), roman(" = "),
                           sym("K", font="TBI", color=label), sym("U", font="TBI")], 9.0)


def cluster_labels(fig):
    for kind, (cx, cy) in enumerate(((213, 163.3), (234.9, 169.0), (217.8, 176.1))):
        fig.c.setFillColor(HexColor(PANEL))
        fig.c.setStrokeColor(HexColor(EDGE))
        fig.c.setLineWidth(.64)
        fig.c.ellipse(cx - 7.7, HEIGHT - cy - 5.0, cx + 7.7, HEIGHT - cy + 5.0, stroke=1, fill=1)
        for dx, dy in ((-3.45, .6), (0, -1.8), (3.2, 1.0)):
            fig.marker(cx + dx, cy + dy, kind, r=1.25)


def readout_panel(fig):
    link = fig.transfer_color or GRAY
    fig.rect(1, 130, 250, 66, WHITE, RULE, .65)
    fig.rect(1.6, 130.6, 248.8, 16.5, PANEL)
    add_title(fig, 138.8, "(b) Reciprocal membership transfer", suffix="After final sweep")
    views(fig, 13.1, 160.0, imputed=False)
    fig.text(30.7, 188.35, "Observed only", 8.7)
    fig.arrow([(52.2, 170.7), (62.7, 170.7)], INK, .88, 3.2)
    for x in (70.2, 110.0):
        fig.circle(x, 170.7, 2.65, FILL)
    fig.arrow([(74, 168.65), (106.0, 168.65)], link, .73, 3.05)
    fig.arrow([(106.0, 172.75), (74, 172.75)], link, .73, 3.05)
    fig.math(89.6, 162.7, [sym("L", "ij")], 8.3)
    fig.math(89.6, 178.9, [sym("L", "ji")], 8.3)
    fig.math(90.2, 188.35, [roman("Mutual graph "), sym("W", font="TBI", color=fig.transfer_color or INK)], 8.7)
    fig.arrow([(115.3, 170.7), (128.7, 170.7)], fig.transfer_color or INK, .85, 3.1)
    transfer_operator(fig)
    fig.arrow([(183.8, 170.7), (199.6, 170.7)], INK, .86, 3.15)
    cluster_labels(fig)
    fig.text(222.8, 188.35, "Cluster labels", 8.7)


def draw(path, fonts, pool="h"):
    """按论文原图使用 h_j，可另选期刊公式中的向量 p_j。"""
    register_fonts(fonts)
    fig = Figure(path, PACE, WHITE, TRANSFER, pool)
    training_panel(fig)
    readout_panel(fig)
    fig.c.showPage()
    fig.c.save()
