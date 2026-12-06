"""
Generate a labeled generic ANN diagram (CSC373 Week 6).
Produces: ann_diagram.png
"""
from PIL import Image, ImageDraw, ImageFont
import os

W, H = 1600, 1000
BG = (255, 255, 255)
INK = (30, 30, 40)
NODE_BORDER = (40, 60, 120)
NODE_FILL_INPUT = (210, 232, 255)
NODE_FILL_HIDDEN = (255, 236, 200)
NODE_FILL_OUTPUT = (210, 246, 214)
EDGE = (130, 140, 160)
ACCENT = (180, 40, 60)

img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)


def load_font(size, bold=False):
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "arial.ttf",
    ]
    for c in candidates:
        try:
            return ImageFont.truetype(c, size)
        except Exception:
            continue
    return ImageFont.load_default()


F_TITLE = load_font(42, bold=True)
F_LAYER = load_font(26, bold=True)
F_SUB = load_font(20)
F_NODE = load_font(22, bold=True)
F_LABEL = load_font(18)
F_NOTE = load_font(18)


layers = [
    {"name": "INPUT LAYER", "sub": "features x_i", "fill": NODE_FILL_INPUT,
     "labels": ["x\u2081", "x\u2082", "x\u2083"]},
    {"name": "HIDDEN LAYER 1", "sub": "ReLU activation", "fill": NODE_FILL_HIDDEN,
     "labels": ["h\u2081\u00B9", "h\u2082\u00B9", "h\u2083\u00B9", "h\u2084\u00B9"]},
    {"name": "HIDDEN LAYER 2", "sub": "ReLU activation", "fill": NODE_FILL_HIDDEN,
     "labels": ["h\u2081\u00B2", "h\u2082\u00B2", "h\u2083\u00B2", "h\u2084\u00B2"]},
    {"name": "OUTPUT LAYER", "sub": "prediction y\u0302", "fill": NODE_FILL_OUTPUT,
     "labels": ["y\u0302"]},
]

title = "Generic Artificial Neural Network"
tb = d.textbbox((0, 0), title, font=F_TITLE)
d.text(((W - (tb[2] - tb[0])) // 2, 24), title, fill=INK, font=F_TITLE)
subtitle = "CSC373 Machine Learning - Week 6"
sb = d.textbbox((0, 0), subtitle, font=F_SUB)
d.text(((W - (sb[2] - sb[0])) // 2, 78), subtitle, fill=INK, font=F_SUB)

LEFT_PAD = 160
RIGHT_PAD = 160
TOP_NODE_AREA = 250
BOT_NODE_AREA = 820
NODE_R = 40

xs = []
n = len(layers)
for i in range(n):
    xs.append(LEFT_PAD + i * (W - LEFT_PAD - RIGHT_PAD) // (n - 1))

positions = []
for i, layer in enumerate(layers):
    k = len(layer["labels"])
    if k == 1:
        ys = [(TOP_NODE_AREA + BOT_NODE_AREA) // 2]
    else:
        step = (BOT_NODE_AREA - TOP_NODE_AREA) // (k - 1)
        ys = [TOP_NODE_AREA + j * step for j in range(k)]
    positions.append(list(zip([xs[i]] * k, ys)))

for i, layer in enumerate(layers):
    tb = d.textbbox((0, 0), layer["name"], font=F_LAYER)
    tw = tb[2] - tb[0]
    d.text((xs[i] - tw // 2, 150), layer["name"], fill=INK, font=F_LAYER)
    sb = d.textbbox((0, 0), layer["sub"], font=F_SUB)
    sw = sb[2] - sb[0]
    d.text((xs[i] - sw // 2, 188), layer["sub"], fill=(80, 80, 90), font=F_SUB)

for i in range(len(layers) - 1):
    for (x1, y1) in positions[i]:
        for (x2, y2) in positions[i + 1]:
            d.line([(x1 + NODE_R, y1), (x2 - NODE_R, y2)], fill=EDGE, width=1)

mid_i = 2
(a_x, a_y) = positions[mid_i][0]
(b_x, b_y) = positions[mid_i + 1][0]
mx, my = (a_x + b_x) // 2, (a_y + b_y) // 2 - 30
box_w, box_h = 240, 56
d.rectangle([mx - box_w // 2, my - box_h // 2,
             mx + box_w // 2, my + box_h // 2],
            fill=(255, 245, 248), outline=ACCENT, width=2)
t1 = "weighted edge:"
t2 = "w\u1d62\u2c7c  +  bias b"
tb1 = d.textbbox((0, 0), t1, font=F_LABEL)
tb2 = d.textbbox((0, 0), t2, font=F_LABEL)
d.text((mx - (tb1[2] - tb1[0]) // 2, my - 22), t1, fill=ACCENT, font=F_LABEL)
d.text((mx - (tb2[2] - tb2[0]) // 2, my + 2), t2, fill=ACCENT, font=F_LABEL)

for i, layer in enumerate(layers):
    for (cx, cy), lab in zip(positions[i], layer["labels"]):
        d.ellipse([cx - NODE_R, cy - NODE_R, cx + NODE_R, cy + NODE_R],
                  fill=layer["fill"], outline=NODE_BORDER, width=3)
        tb = d.textbbox((0, 0), lab, font=F_NODE)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        d.text((cx - tw // 2, cy - th // 2 - 3), lab, fill=INK, font=F_NODE)


arrow_y = 890
ax_start = xs[-1] + NODE_R + 20
ax_end = xs[0] - NODE_R - 20
d.line([(ax_start, arrow_y), (ax_end, arrow_y)], fill=ACCENT, width=3)
for dx, dy in [(14, -9), (14, 9)]:
    d.line([(ax_end, arrow_y), (ax_end + dx, arrow_y + dy)], fill=ACCENT, width=3)
bp = "Backpropagation: gradient descent updates w, b"
bb = d.textbbox((0, 0), bp, font=F_NOTE)
d.text(((W - (bb[2] - bb[0])) // 2, arrow_y + 10), bp, fill=ACCENT, font=F_NOTE)

notes = [
    "Each neuron computes:  a = f( \u03A3 w\u1d62 x\u1d62 + b )    where f is an activation (ReLU, sigmoid, tanh).",
    "Forward pass \u2192 loss (cross-entropy / MSE) \u2192 backward pass \u2192 weight update. Repeat across many epochs.",
]
for k, line in enumerate(notes):
    d.text((80, 948 + k * 26), line, fill=INK, font=F_NOTE)


out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "ann_diagram.png")
img.save(out, "PNG")
print("WROTE:", out, "size=", img.size)
