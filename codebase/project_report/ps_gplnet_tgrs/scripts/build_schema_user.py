#!/usr/bin/env python3
"""
PS-GPLNet (GeoPhysicsLandslideNet) neural schema — programmatic recreation.

Every coordinate below was measured from the digitally recreated diagrams
(main_model_architecture.png, CBM_gate.png, MAO-GeoEGCA.png, MPEF.png, PGDI.png).
Geometry, wiring and labels are reproduced as drawn; only the visual treatment
(translucent semantic palette, black bezels, constant stroke weights) is new.

    python3 build_schema.py            -> ps_gplnet_schema.svg
    python3 build_schema.py --native   -> main_native_check.svg (1:1 with source PNG, for overlay checks)
"""
import sys, html

EXACT_TEXT = True        # True: labels exactly as drawn (typos included). False: apply TEXT_FIXES.
TEXT_FIXES = {"Effecient": "Efficient", "EFPNet": "EfficientNet", "Mechanical Cell": "Mechanistic Cell"}

# ---------------------------------------------------------------- palette
INK = "#0B0B0F"
FONT = "'Source Sans 3', Calibri, 'Helvetica Neue', Arial, sans-serif"
CLASSES = {  # name: (base colour, top alpha, bottom alpha, legend label)
    "yellow": ("#FBBC04", .80, .52, "Encoder / feature-stage tower"),
    "green":  ("#5BBF6A", .78, .50, "Operation / module"),
    "teal":   ("#25B7D3", .74, .46, "Tensor / feature map"),
    "blue":   ("#5B7CFA", .70, .44, "Activation function"),
    "violet": ("#8B5CF6", .72, .0,  "Output"),           # violet -> rose gradient, see defs
    "slate":  ("#94A3B8", .55, .30, "Title / annotation"),
}
NODE_FILL = "#DCE2EA"

# base stroke weights in final canvas units
BEZEL, WIRE, AH_L, AH_W = 3.4, 3.0, 15.0, 7.0


FONT_DIR = "/tmp/claude-0/-home-claude/3c1afee3-ab05-5e2a-b51a-a2caf2d7503d/scratchpad/fonts/node_modules/@fontsource/source-sans-3/files/"
def font_css():
    import base64
    faces = []
    for sub, wt, rng in [("latin", 400, "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+2000-206F,U+2074,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD"),
                         ("latin", 500, "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+2000-206F,U+2074,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD"),
                         ("latin", 600, "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+2000-206F,U+2074,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD"),
                         ("greek", 500, "U+0370-03FF")]:
        b = base64.b64encode(open(f"{FONT_DIR}source-sans-3-{sub}-{wt}-normal.woff2", "rb").read()).decode()
        w = f"font-weight:{wt};" if sub == "latin" else "font-weight:100 900;"
        faces.append(f"@font-face{{font-family:'Source Sans 3';{w}font-style:normal;src:url(data:font/woff2;base64,{b}) format('woff2');unicode-range:{rng};}}")
    return "\n".join(faces)

def esc(s):
    s = html.escape(s, quote=False)
    if not EXACT_TEXT:
        for a, b in TEXT_FIXES.items(): s = s.replace(a, b)
    return s

class Ctx:
    """native panel coordinates -> canvas coordinates"""
    def __init__(self, ox, oy, s, n0x, n0y, k=1.0):
        self.ox, self.oy, self.s, self.n0x, self.n0y, self.k = ox, oy, s, n0x, n0y, k
        self.blocks, self.wires, self.nodes, self.texts = [], [], [], []
    def P(self, x, y): return (self.ox + (x - self.n0x) * self.s, self.oy + (y - self.n0y) * self.s)
    def svg(self): return "\n".join(self.blocks + self.wires + self.nodes + self.texts)

def f2(v): return f"{v:.2f}".rstrip("0").rstrip(".")

def text(c, x, y, lines, fs, weight=500, rot=0, lh=1.2, fill=INK, minfs=11.5, anchor="middle", ls=0):
    if isinstance(lines, str): lines = lines.split("\n")
    px, py = c.P(x, y)
    size = max(fs * c.s, minfs * c.k)
    n = len(lines)
    tr = f' transform="rotate({rot} {f2(px)} {f2(py)})"' if rot else ""
    sp = f' letter-spacing="{ls}"' if ls else ""
    out = [f'<text x="{f2(px)}" y="{f2(py)}" font-family="{FONT}" font-size="{f2(size)}" font-weight="{weight}" '
           f'fill="{fill}" text-anchor="{anchor}"{sp}{tr}>']
    for i, ln in enumerate(lines):
        dy = (i - (n - 1) / 2) * size * lh
        out.append(f'<tspan x="{f2(px)}" y="{f2(py + dy)}" dominant-baseline="central">{esc(ln)}</tspan>')
    out.append("</text>")
    c.texts.append("".join(out))

def block(c, cls, x, y, w, h, label=None, fs=14, rot=0, bw=1.0, rx=3.0, weight=500, lh=1.2, minfs=11.5):
    X, Y = c.P(x, y); W, H = w * c.s, h * c.s
    c.blocks.append(
        f'<rect x="{f2(X)}" y="{f2(Y)}" width="{f2(W)}" height="{f2(H)}" rx="{f2(rx * c.k)}" '
        f'fill="url(#g-{cls})" stroke="{INK}" stroke-width="{f2(BEZEL * bw * c.k)}" stroke-linejoin="round"/>')
    if label: text(c, x + w / 2, y + h / 2, label, fs, weight=weight, rot=rot, lh=lh, minfs=minfs)

def wire(c, pts, arrow=False, back=False, color=INK, w=1.0, dash=None):
    """polyline in native coords; arrow tip = last point (or first when back=True)."""
    P = [c.P(*p) for p in pts]
    if back: P = P[::-1]
    L, aw = AH_L * c.k, AH_W * c.k
    heads = ""
    if arrow:
        (x1, y1), (x0, y0) = P[-1], P[-2]
        dx, dy = x1 - x0, y1 - y0
        d = (dx * dx + dy * dy) ** .5 or 1
        ux, uy = dx / d, dy / d
        l = min(L, d * .95)
        bx, by = x1 - ux * l, y1 - uy * l
        px_, py_ = -uy, ux
        a = aw * (l / L)
        heads = (f'<polygon points="{f2(x1)},{f2(y1)} {f2(bx + px_ * a)},{f2(by + py_ * a)} '
                 f'{f2(bx - px_ * a)},{f2(by - py_ * a)}" fill="{color}"/>')
        P = P[:-1] + [(bx + ux * 0.5, by + uy * 0.5)]
    d = "M" + " L".join(f"{f2(x)},{f2(y)}" for x, y in P)
    da = f' stroke-dasharray="{dash}"' if dash else ""
    c.wires.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{f2(WIRE * w * c.k)}" '
                   f'stroke-linejoin="miter" stroke-linecap="butt"{da}/>{heads}')

def node(c, kind, cx, cy, r):
    X, Y = c.P(cx, cy); R = r * c.s
    sw = 2.6 * c.k
    s = [f'<circle cx="{f2(X)}" cy="{f2(Y)}" r="{f2(R)}" fill="{NODE_FILL}" stroke="{INK}" stroke-width="{f2(sw)}"/>']
    g = R * .58
    if kind == "plus":
        s.append(f'<path d="M{f2(X-g)},{f2(Y)} H{f2(X+g)} M{f2(X)},{f2(Y-g)} V{f2(Y+g)}" stroke="{INK}" stroke-width="{f2(2.4*c.k)}" fill="none"/>')
    elif kind == "times":
        g *= .78
        s.append(f'<path d="M{f2(X-g)},{f2(Y-g)} L{f2(X+g)},{f2(Y+g)} M{f2(X-g)},{f2(Y+g)} L{f2(X+g)},{f2(Y-g)}" stroke="{INK}" stroke-width="{f2(2.4*c.k)}" fill="none"/>')
    elif kind == "dot":
        s.append(f'<circle cx="{f2(X)}" cy="{f2(Y)}" r="{f2(max(R*.27, 3.2*c.k))}" fill="{INK}"/>')
    c.nodes.append("".join(s))

def dots(c, y, xs):
    for x in xs:
        X, Y = c.P(x, y)
        c.nodes.append(f'<circle cx="{f2(X)}" cy="{f2(Y)}" r="{f2(1.7*c.k)}" fill="{INK}"/>')

# ====================================================================== MAIN
# Stage geometry. Heights, order and wiring follow the source; bar widths are widened
# slightly (source: 11/9/6/4/8 px) so each stage can carry its own resolution label.
ENC_BARS = [(0, 11.5, 65), (14.5, 10, 51), (27.5, 9, 32), (39, 8, 20), (50, 8, 12)]   # (dx, w, h)
ENC_CX   = [170 + dx + w / 2 for dx, w, _ in ENC_BARS]                                   # wire x per bar
DEC_BARS = [(587, 8, 12), (597.5, 8, 20), (608, 8, 32), (618.5, 9, 51), (630, 11.5, 65)]   # (x, w, h)
DEC_CX   = [x + w / 2 for x, w, _ in DEC_BARS]
EFF_RES, EFF_CH   = ["128²", "64²", "32²", "16²", "8²"], "24·32·56·160·448 ch"
PHY_RES, PHY_CH   = ["256²", "128²", "64²", "32²", "16²"], "16·32·64·64·64 → 64 ch"
DEC_RES           = ["16²", "32²", "64²", "128²", "256²"]

def tower(c, cy, res):
    for (dx, w, h), r in zip(ENC_BARS, res):
        block(c, "yellow", 170 + dx, cy - h / 2, w, h, r, fs=5.4, rot=90, bw=.62, rx=1.5, minfs=10.4, weight=600)

def panel_main(c):
    groups = [(173.5, EFF_RES), (266.5, PHY_RES), (366.5, EFF_RES), (458.5, PHY_RES)]
    for cy, res in groups: tower(c, cy, res)
    # prithvi encoder box
    block(c, "yellow", 170, 526, 47, 42, "Prithvi\nEncoder\n768 ch", fs=8.4, bw=.8, lh=1.15)
    # slate annotation chips under towers: name + channel schedule
    for (x, y, w, lab, ch) in [(170, 210, 78, "EFNET (RGB)", EFF_CH), (170, 303, 78, "GEOEncoder (RGB)", PHY_CH),
                               (171, 405.5, 78, "EFNET (DEM)", EFF_CH), (170, 497, 78, "GEOEncoder (DEM)", PHY_CH)]:
        block(c, "slate", x, y, w, 21, lab + "\n" + ch, fs=7.0, bw=.55, rx=2, lh=1.18, minfs=10.2)
    # 1x1 conv chips + arrows
    for y, cy in [(156, 173.5), (249, 266.5), (352, 366.5), (444, 458.5), (531, 546.5)]:
        block(c, "green", 236, y, 48.5, 12.5, "1 X 1 CONV", fs=9, bw=.55, rx=2)
        wire(c, [(230 if cy != 546.5 else 218, cy), (290, cy)], arrow=True)
    # 64-d tensors
    for (x, y, w, h) in [(291, 149, 50, 51), (291, 245, 51, 46), (290, 339, 51, 51), (291, 433, 51, 48), (291, 524, 51, 45)]:
        block(c, "teal", x, y, w, h, "64\nDimensional\ntensor", fs=8.3, bw=.8, lh=1.14)
    # combined tensors
    block(c, "teal", 375, 194.5, 55, 50, "64\nDimensional\nTensor", fs=8.3, bw=.8, lh=1.14)
    block(c, "teal", 374, 388, 54, 50, "64\nDimensional\nTensor", fs=8.3, bw=.8, lh=1.14)
    # pair merges
    wire(c, [(341, 173.5), (349.5, 173.5), (349.5, 212)])
    wire(c, [(341.5, 267.5), (349.5, 267.5), (349.5, 227)])
    wire(c, [(341, 365.5), (349.5, 365.5), (349.5, 405)])
    wire(c, [(342, 458), (349.5, 458), (349.5, 419.5)])
    wire(c, [(357, 219.5), (374.5, 219.5)], arrow=True)
    wire(c, [(357, 412), (373.5, 412)], arrow=True)
    node(c, "plus", 349.5, 219.5, 7.5); node(c, "plus", 349.5, 412, 7.5)
    # bus to bottleneck bars
    wire(c, [(430, 219.5), (442, 219.5), (442, 310.5)])
    wire(c, [(428.5, 412.5), (442, 412.5), (442, 310.5)])
    wire(c, [(342, 546.5), (475.5, 546.5), (475.5, 310.5)])
    wire(c, [(442, 310.5), (499, 310.5)], arrow=True)
    block(c, "yellow", 501, 284, 15, 54, "32 X 32", fs=9, rot=90, bw=.8, rx=2)
    block(c, "yellow", 530, 261, 12, 100, "16 X 16", fs=9, rot=90, bw=.8, rx=2)
    wire(c, [(516, 310.5), (529, 310.5)], arrow=True)
    wire(c, [(542, 310.5), (560, 310.5)], arrow=True)
    # --- green stacks
    top = [("FE", 444, 41), ("PGDI", 443, 72), ("PGDI", 444, 102), ("PGDI", 444, 132)]
    bot = [("FE", 452, 562), ("PGDI", 453, 609), ("PGDI", 454, 654), ("PGDI", 455, 699)]
    for lab, x, y in top + bot: block(c, "green", x, y, 47.5, 25, lab, fs=10.5, bw=.8, rx=2)
    # --- decoders (two mirrored stacks)
    for cy in (190.5, 509.5):
        for (x, w, h), r in zip(DEC_BARS, DEC_RES):
            block(c, "yellow", x, cy - h / 2, w, h, r, fs=5.4, rot=90, bw=.62, rx=1.5, minfs=10.4, weight=600)
        dots(c, cy, [596.25, 606.75, 617.25, 628.75])
    for (x, y, lab) in [(630, 128, "DECODER D1"), (633, 546, "DECODER D2")]:
        block(c, "slate", x, y, 44, 22, lab + "\n64 ch · 16²→256²", fs=5.2, bw=.55, rx=2, lh=1.2, minfs=10.2)
    # MPEF boxes
    block(c, "green", 609, 313.6, 23, 60, "MPEF", fs=11, rot=-90, bw=.8, rx=2)
    block(c, "violet", 644.5, 326, 12.5, 30, "2 Masks", fs=6.6, rot=-90, bw=.6, rx=1.5, minfs=8.5)
    block(c, "green", 697, 294, 45, 89, "MPEF", fs=14, rot=-90, bw=.8, rx=2)
    block(c, "violet", 764, 271, 33, 138, "Output mask", fs=14, rot=-90, bw=.8, rx=2)
    # ---- wires: encoder skips -> green boxes (no arrowheads, as drawn)
    e = ENC_CX
    wire(c, [(444, 53.5), (e[0], 53.5), (e[0], 141)])
    wire(c, [(443, 84.5), (e[1], 84.5), (e[1], 148)])
    wire(c, [(444, 114.5), (e[2], 114.5), (e[2], 157.5)])
    wire(c, [(444, 144.5), (e[3], 144.5), (e[3], 163.5)])
    wire(c, [(452, 574.5), (143.5, 574.5), (143.5, 403.5), (e[0], 403.5), (e[0], 398.5)])
    wire(c, [(453, 621.5), (124.5, 621.5), (124.5, 329.6), (e[1], 329.6), (e[1], 341)])
    wire(c, [(454, 666.5), (116.8, 666.5), (116.8, 338.5), (e[2], 338.5), (e[2], 350.5)])
    wire(c, [(455, 711.5), (104.2, 711.5), (104.2, 344.5), (e[3], 344.5), (e[3], 356.5)])
    # ---- wires: green boxes -> decoder side
    d = DEC_CX
    wire(c, [(491, 53.5), (680.5, 53.5), (680.5, 299.5), (696, 299.5)], arrow=True)
    wire(c, [(680.5, 254.5), (592.4, 254.5), (592.4, 323.8), (607.5, 323.8)], arrow=True)
    wire(c, [(490.5, 84.5), (d[3], 84.5), (d[3], 164.5)], arrow=True)
    wire(c, [(491, 114.5), (d[2], 114.5), (d[2], 173.8)], arrow=True)
    wire(c, [(491, 144.5), (501, 144.5), (501, 166), (d[1] - 7.5, 166)])
    wire(c, [(508.5, 284), (508.5, 145.8), (d[1], 145.8), (d[1], 158)])
    wire(c, [(d[1], 173), (d[1], 179.8)], arrow=True)
    wire(c, [(499.5, 574.5), (680.5, 574.5), (680.5, 371.6), (696, 371.6)], arrow=True)
    wire(c, [(680.5, 419.5), (592.4, 419.5), (592.4, 367), (607.5, 367)], arrow=True)
    wire(c, [(500.5, 621.5), (d[3], 621.5), (d[3], 536)], arrow=True)
    wire(c, [(502.5, 666.5), (d[2], 666.5), (d[2], 525.5)], arrow=True)
    wire(c, [(503.5, 711.5), (d[1], 711.5), (d[1], 520)], arrow=True)
    wire(c, [(508.5, 338), (508.5, 634.5), (d[1] - 7.5, 634.5)])
    # decoder input bus
    wire(c, [(561.5, 190.5), (561.5, 509.5)])
    wire(c, [(561.5, 190.5), (585.5, 190.5)], arrow=True)
    wire(c, [(561.5, 509.5), (585.5, 509.5)], arrow=True)
    # decoder outputs
    r5 = DEC_BARS[4][0] + DEC_BARS[4][1]
    wire(c, [(r5, 190.5), (657, 190.5), (657, 310), (696, 310)], arrow=True)
    wire(c, [(r5, 509.5), (657, 509.5), (657, 357), (696, 357)], arrow=True)
    wire(c, [(d[2], 206.5), (d[2], 239), (576.5, 239), (576.5, 340), (607.5, 340)], arrow=True)
    wire(c, [(d[2], 493.5), (d[2], 459), (576.5, 459), (576.5, 350.5), (607.5, 350.5)], arrow=True)
    # hairlines from the 2nd decoder bar
    wire(c, [(d[1], 190.5), (d[1], 332), (605, 332)], color="#80858E", w=.42)
    wire(c, [(d[1], 509.5), (d[1], 359), (605, 359)], color="#80858E", w=.42)
    for yy in (332, 359):
        wire(c, [(d[1] - 1, yy), (607.5, yy)], arrow=True, w=.01)
    wire(c, [(632, 340), (643.5, 340)], arrow=True)
    wire(c, [(742, 339.5), (762.5, 339.5)], arrow=True)
    # nodes
    for (x, y) in [(d[3], 112.4), (d[2], 133.4), (d[1], 165.6), (d[3], 560.5), (d[2], 587), (d[1], 634.5)]:
        node(c, "plus", x, y, 7.5)

# ====================================================================== CBM
def panel_cbm(c):
    block(c, "slate", 298, 40, 330, 70, "CBM GATE", fs=27, weight=600, bw=.7, rx=4)
    block(c, "yellow", 198, 185, 99, 88, "Effecient\nNet", fs=19.5)
    block(c, "yellow", 629, 185, 100, 88, "Physics\nEncoder", fs=19.5)
    block(c, "yellow", 119, 517, 256, 78, "Effecient Net", fs=19.5)
    block(c, "teal", 763, 638, 147, 94, "Hybrid Output\nfor the two", fs=19.5)
    block(c, "green", 955, 660, 56, 51, "1 x 1\nconv", fs=14)
    block(c, "violet", 1083, 553, 49, 235, "64 Dimensional Tensor", fs=19.5, rot=-90)
    wire(c, [(248, 273), (248, 516)])
    wire(c, [(298, 273), (677, 508)])
    wire(c, [(628, 273), (248, 516)])
    wire(c, [(677, 273), (677, 508)])
    wire(c, [(247, 642), (247, 597)], arrow=True)
    wire(c, [(677, 558), (677, 646), (762, 646)], arrow=True)
    wire(c, [(375, 555), (462, 555), (462, 684.5), (762, 684.5)], arrow=True)
    wire(c, [(911, 685), (954, 685)], arrow=True)
    wire(c, [(1012, 683.5), (1082, 683.5)], arrow=True)
    node(c, "plus", 677, 533, 25)
    text(c, 250, 731, "Each value of high dimensional\ntensor of the EFPNet and\nPhyEncoder are multiplied with\neach other", 20.5, weight=400, lh=1.4)

# ====================================================================== MAO
def panel_mao(c):
    block(c, "slate", 274, 43, 252, 53, "MAO-GeoEGCA", fs=23, weight=600, bw=.7, rx=4)
    block(c, "yellow", 181, 192, 111, 98, "Prithvi\nEncoder", fs=20)
    block(c, "teal", 509, 192, 110, 98, "Combined", fs=20)
    block(c, "green", 345, 355, 110, 65, "3x3 conv on the\nnew tensor", fs=15.5)
    block(c, "green", 169, 385, 135, 50, "Key Value matrices", fs=15.5)
    block(c, "green", 497, 385, 134, 50, "Mul Query Matrix", fs=15.5)
    block(c, "teal", 145, 489, 48, 45, "Value", fs=15.5)
    block(c, "teal", 279, 489, 48, 45, "Key", fs=15.5)
    block(c, "teal", 484, 494, 99, 29, "Query", fs=15.5)
    block(c, "blue", 361, 461, 79, 34, "σ(Activation\nfunction)", fs=11.2, lh=1.15, bw=.8)
    block(c, "green", 329, 552, 142, 40, "Conv 3x3 (reshape\n(Attn)(.) G) + Xp", fs=14.2, lh=1.15)
    block(c, "violet", 693, 527, 105, 91, "Output", fs=24)
    # wires
    wire(c, [(292, 240), (380, 240)], arrow=True)
    wire(c, [(509, 240), (420, 240)], arrow=True)
    wire(c, [(236.5, 290), (236.5, 384)], arrow=True)
    wire(c, [(400, 259), (400, 354)], arrow=True)
    wire(c, [(564, 290), (564, 384)], arrow=True)
    wire(c, [(236.5, 435), (236.5, 456)])
    wire(c, [(236.5, 456), (169, 456), (169, 488)], arrow=True)
    wire(c, [(236.5, 456), (303, 456), (303, 488)], arrow=True)
    wire(c, [(400, 420), (400, 460)], arrow=True)
    wire(c, [(400, 519), (400, 551)], arrow=True)
    wire(c, [(471, 572), (692, 572)], arrow=True)
    wire(c, [(564, 435), (564, 493)], arrow=True)
    wire(c, [(563, 523), (563, 796), (373, 796)], arrow=True)
    wire(c, [(169, 534), (169, 637), (352, 637), (352, 684)], arrow=True)
    wire(c, [(303, 534), (303, 796), (333, 796)], arrow=True)
    wire(c, [(353, 777), (353, 757)])
    wire(c, [(353, 737), (353, 724)], arrow=True)
    wire(c, [(371, 704), (405, 704), (405, 593)], arrow=True)
    node(c, "times", 400, 240, 19); node(c, "times", 352, 704, 19); node(c, "times", 353, 796, 19)
    text(c, 396, 194, "Each element of the\nHigh dimensional\ntensor multiplied with\neach other", 10.2, weight=400, lh=1.12, minfs=9.8)
    text(c, 400, 507, "B X 1 X H X M", 12, weight=400, minfs=12.5)
    text(c, 356, 747, "σ (Softmax activation\nfunction)", 8.8, weight=400, lh=1.12, minfs=9.5)
    text(c, 356, 826, "Attention Score", 14, weight=400, minfs=13)

# ====================================================================== MPEF
def panel_mpef(c):
    block(c, "slate", 476, 55, 312, 66, "MPEF", fs=27, weight=600, bw=.7, rx=4)
    block(c, "teal", 185, 241, 290, 107, "Final Mask", fs=23)
    block(c, "violet", 520, 241, 270, 107, "Final Mask", fs=20)
    block(c, "teal", 814, 241, 291, 107, "Final Mask", fs=23)
    block(c, "green", 550, 584, 189, 72, "Conv (1x1)", fs=23)
    block(c, "green", 351, 691, 261, 114, "Separately for D1", fs=23)
    block(c, "green", 674, 691, 262, 114, "Separately for D2", fs=23)
    wire(c, [(329, 348), (329, 485), (447, 485), (447, 522)], arrow=True)
    wire(c, [(1024, 348), (1024, 485), (840, 485), (840, 522)], arrow=True)
    wire(c, [(645, 522), (645, 349)], arrow=True)
    wire(c, [(471, 545.5), (621, 545.5)], arrow=True)
    wire(c, [(816, 545), (669, 545)], arrow=True)
    wire(c, [(645, 584), (645, 569)], arrow=True)
    wire(c, [(488, 691), (488, 639), (449, 639), (449, 570)], arrow=True)
    wire(c, [(801, 691), (801, 641), (840, 641), (840, 570)], arrow=True)
    wire(c, [(597, 691), (597, 657)], arrow=True)
    wire(c, [(700, 691), (700, 657)], arrow=True)
    node(c, "dot", 447, 546, 23); node(c, "plus", 645, 546, 23); node(c, "dot", 840, 546, 23)

# ====================================================================== PGDI
def panel_pgdi(c):
    block(c, "slate", 361, 32, 395, 84, "PGDI", fs=33, weight=600, bw=.7, rx=4)
    block(c, "teal", 162, 194, 173, 154, "Skip tensor", fs=26)
    block(c, "teal", 674, 194, 174, 154, "Decoder\nUpsampler\nTensor", fs=26, lh=1.18)
    block(c, "green", 443, 349, 124, 52, "Conv", fs=20)
    block(c, "blue", 443, 448, 124, 54, "σ(Activation\nfunction)", fs=19, lh=1.18)
    block(c, "green", 336, 437, 61, 334, "Latent Mechanical Cell", fs=25, rot=-90)
    block(c, "violet", 924, 458, 78, 248, "Output", fs=25, rot=-90)
    wire(c, [(335, 270.5), (474, 270.5)], arrow=True)
    wire(c, [(674, 270.5), (536, 270.5)], arrow=True)
    wire(c, [(505, 301), (505, 348)], arrow=True)
    wire(c, [(505, 401), (505, 447)], arrow=True)
    wire(c, [(505, 502), (505, 562)], arrow=True)
    wire(c, [(246, 348), (246, 592), (335, 592)], arrow=True)
    wire(c, [(397, 593), (474, 593)], arrow=True)
    wire(c, [(536, 593), (725, 593)], arrow=True)
    wire(c, [(757, 348), (757, 561)], arrow=True)
    wire(c, [(788, 593), (923, 593)], arrow=True)
    node(c, "plus", 505, 271, 30); node(c, "dot", 505, 593, 30); node(c, "plus", 757, 592, 30)
    text(c, 505, 651, "Concat", 20, weight=400, minfs=13)
    text(c, 964, 790, "Final output combines back\nto decoder start", 19.5, weight=400, lh=1.4, minfs=13)

# ====================================================================== page assembly
def defs():
    d = ['<defs>', '<style>' + font_css() + '</style>']
    for name, (col, a0, a1, _) in CLASSES.items():
        if name == "violet":
            d.append(f'<linearGradient id="g-violet" x1="0" y1="0" x2="0" y2="1">'
                     f'<stop offset="0" stop-color="#8B5CF6" stop-opacity=".78"/>'
                     f'<stop offset="1" stop-color="#FB7185" stop-opacity=".66"/></linearGradient>')
        else:
            d.append(f'<linearGradient id="g-{name}" x1="0" y1="0" x2="0" y2="1">'
                     f'<stop offset="0" stop-color="{col}" stop-opacity="{a0}"/>'
                     f'<stop offset="1" stop-color="{col}" stop-opacity="{a1}"/></linearGradient>')
    d.append('</defs>')
    return "\n".join(d)

def card(x, y, w, h):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="18" fill="#FFFFFF" '
            f'stroke="#D3D9E1" stroke-width="2"/>')

def build_full():
    W, H = 3400, 1780
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
           f'aria-label="PS-GPLNet neural schema: main architecture with CBM Gate, MAO-GeoEGCA, MPEF and PGDI expansions">',
           defs(), f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>']
    # header
    out.append(f'<text x="60" y="78" font-family="{FONT}" font-size="42" font-weight="650" fill="{INK}">GeoPhysicsLandslideNet · neural schema</text>')
    out.append(f'<text x="62" y="112" font-family="{FONT}" font-size="19" font-weight="400" fill="#4B5563">'
               f'Main architecture, with the CBM Gate, MAO-GeoEGCA, MPEF and PGDI modules expanded.</text>')
    # legend
    lx, ly = 1590, 52
    items = list(CLASSES.items())
    colx = [lx, lx + 330, lx + 660, lx + 1010]
    for i, (name, (_, _, _, lab)) in enumerate(items):
        col, row = i % 3, i // 3
        x = lx + col * 590; y = ly + row * 44
        out.append(f'<rect x="{x}" y="{y}" width="46" height="28" rx="4" fill="url(#g-{name})" stroke="{INK}" stroke-width="3"/>')
        out.append(f'<text x="{x+62}" y="{y+14}" dominant-baseline="central" font-family="{FONT}" font-size="20" font-weight="500" fill="{INK}">{lab}</text>')
    # cards
    out += [card(40, 150, 1500, 1590), card(1580, 150, 870, 800), card(2470, 150, 890, 800),
            card(1580, 970, 870, 770), card(2470, 970, 890, 770)]
    # main
    c = Ctx(ox=40 + (1500 - 703 * 2.0) / 2, oy=150 + 120, s=2.0, n0x=98, n0y=34)
    panel_main(c); out.append(f'<g id="main">{c.svg()}</g>')
    # chip caption for main (annotation)
    cap = Ctx(ox=40 + 60, oy=150 + 40, s=1.0, n0x=0, n0y=0)
    block(cap, "slate", 0, 0, 330, 52, "MAIN ARCHITECTURE", fs=22, weight=600, bw=.7, rx=4)
    out.append(f'<g id="main-title">{cap.svg()}</g>')
    # modules
    placements = [
        ("cbm",  panel_cbm,  1580, 150, 870, 800, 0.78, 100, 36, 1040, 776),
        ("mao",  panel_mao,  2470, 150, 890, 800, 0.96, 140, 40, 665, 790),
        ("mpef", panel_mpef, 1580, 970, 870, 770, 0.88, 180, 50, 930, 760),
        ("pgdi", panel_pgdi, 2470, 970, 890, 770, 0.84, 155, 28, 940, 784),
    ]
    for pid, fn, cx0, cy0, cw, ch, s, nx, ny, nw, nh in placements:
        ctx = Ctx(ox=cx0 + (cw - nw * s) / 2, oy=cy0 + (ch - nh * s) / 2, s=s, n0x=nx, n0y=ny)
        fn(ctx); out.append(f'<g id="{pid}">{ctx.svg()}</g>')
    out.append("</svg>")
    return "\n".join(out)

def build_native():
    """main panel at 1:1 with the source PNG (942x756) for overlay verification."""
    c = Ctx(ox=0, oy=0, s=1.0, n0x=0, n0y=0, k=0.85)
    panel_main(c)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 942 756" width="942" height="756">{defs()}'
            f'<rect width="942" height="756" fill="#fff"/>{c.svg()}</svg>')

if __name__ == "__main__":
    if "--native" in sys.argv:
        open("main_native_check.svg", "w").write(build_native()); print("wrote main_native_check.svg")
    else:
        open("ps_gplnet_schema.svg", "w").write(build_full()); print("wrote ps_gplnet_schema.svg")
