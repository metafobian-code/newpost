import sys, os, subprocess
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from scipy.io import wavfile
import render as R
import render2 as R2
from render import ss, TAU, W, H, OW, OH, FPS, LOOP, NX, xx, yy, SC, SR

# ---------- void masks (convex hulls of the portal holes) ----------
VOIDS = {}
for name in ('right', 'mid', 'left'):
    m = np.load(f'build/void_{name}.npy')
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    hm = np.zeros((H, W), np.uint8); cv2.fillPoly(hm, [hull], 255)
    hm = cv2.erode(hm, np.ones((5, 5), np.uint8))
    a = cv2.GaussianBlur(hm.astype(np.float32) / 255, (0, 0), 2.0)
    x, y, w, h = cv2.boundingRect(hull)
    VOIDS[name] = (x, y, w, h, a[y:y + h, x:x + w])

# ---------- GitHub dark palette (RGB) ----------
BG = (13, 17, 23); BAR = (22, 27, 34); BORDER = (48, 54, 61)
C = dict(p=(201, 209, 217), k=(126, 231, 135), s=(165, 214, 255), n=(121, 192, 255),
         c=(139, 148, 158), f=(210, 168, 255), g=(110, 118, 129), o=(255, 123, 114), y=(227, 179, 65))
MONO = '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'
MONOB = '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf'
F11 = ImageFont.truetype(MONO, 11); F11B = ImageFont.truetype(MONOB, 11)
F10 = ImageFont.truetype(MONO, 10); F10B = ImageFont.truetype(MONOB, 10)
F9 = ImageFont.truetype(MONO, 9)

def typed(T, t0, t1, toks):
    """tokens revealed up to time T; returns tokens (possibly truncated) and whether line is complete."""
    total = sum(len(s) for s, _ in toks)
    k = int(round(total * np.clip((T - t0) / max(t1 - t0, 1e-3), 0, 1))) if T >= t0 else -1
    if k < 0: return None, False
    out, left = [], k
    for s, kind in toks:
        if left <= 0: break
        out.append((s[:left], kind)); left -= len(s)
    return out, k >= total

def cursor_on(T): return (T * 2.2) % 1 < 0.6

# ---------- poem.json ----------
P = [
    (0.00, 0.10, [("{", 'p')]),
    (0.10, 0.50, [('  "voz"', 'k'), (": ", 'p'), ('"desde_despues"', 's'), (",", 'p')]),
    (0.50, 0.80, [('  "cielo"', 'k'), (": ", 'p'), ('"girando"', 's'), (",", 'p')]),
    (0.80, 0.95, [('  "estrofa"', 'k'), (": [", 'p')]),
    (1.00, 1.45, [("  [", 'p'), ('"No temas"', 's'), (",", 'p')]),
    (1.45, 2.10, [("   ", 'p'), ('"a este futuro."', 's'), ("],", 'p')]),
    (3.70, 4.30, [("  [", 'p'), ('"Es solo el pasado"', 's'), (",", 'p')]),
    (4.30, 5.00, [("   ", 'p'), ('"con la luz apagada,"', 's'), ("],", 'p')]),
    (8.60, 9.00, [("  [", 'p'), ('"y alguien,"', 's'), (",", 'p')]),
    (9.00, 9.70, [("   ", 'p'), ('"siempre alguien,"', 's'), ("],", 'p')]),
    (11.9, 12.5, [("  [", 'p'), ('"dejando encendida"', 's'), (",", 'p')]),
    (12.5, 12.95, [("   ", 'p'), ('"una ', 's'), ('puerta azul', 'B'), ('"', 's'), ("],", 'p')]),
    (15.4, 16.1, [("  [", 'p'), ('"por si regresas."', 's'), ("]", 'p')]),
    (16.6, 16.7, [("  ],", 'p')]),
    (16.8, 17.3, [('  "esperando"', 'k'), (": ", 'p'), ("true", 'n')]),
    (17.4, 17.45, [("}", 'p')]),
]

def poem_window(T, w, h):
    im = Image.new('RGB', (w, h), BG); d = ImageDraw.Draw(im)
    # tab bar
    ty = 60
    d.rectangle([0, ty, w, ty + 17], fill=BAR); d.line([0, ty + 17, w, ty + 17], fill=BORDER)
    d.rectangle([26, ty, 120, ty + 17], fill=BG); d.line([26, ty, 120, ty], fill=(247, 129, 102), width=2)
    d.text((34, ty + 3), "{ } poema.json", font=F10, fill=C['p'])
    lh, x0, y0 = 13, 38, ty + 22
    cw = d.textlength("M", font=F11)
    blue = ss(12.95, 13.2, T) * 1.0
    flare = np.exp(-((T - 13.05) / 0.35) ** 2)
    last = None
    for i, (t0, t1, toks) in enumerate(P):
        vis, done = typed(T, t0, t1, toks)
        if vis is None: continue
        y = y0 + i * lh
        age = T - t1
        if 0 <= age < 1.2 or not done:   # active line highlight
            a = 1.0 if not done else max(0, 1 - age / 1.2)
            col = tuple(int(BG[j] + (np.array((31, 111, 235))[j] - BG[j]) * 0.28 * a) for j in range(3))
            d.rectangle([x0 - 2, y - 1, w, y + lh - 2], fill=col)
        d.text((x0 - 18, y), f"{i + 1:>2}", font=F9, fill=C['g'])
        x = x0
        for s, kind in vis:
            if kind == 'B':
                c0, c1 = np.array(C['s']), np.array((88, 166, 255)) + 60 * flare
                col = tuple(int(v) for v in np.clip(c0 + (c1 - c0) * blue, 0, 255))
                if blue > 0.05:
                    d.rectangle([x - 1, y - 1, x + cw * len(s) + 1, y + lh - 2],
                                fill=tuple(int(BG[j] + ((31, 111, 235)[j] - BG[j]) * (0.35 * blue + 0.4 * flare)) for j in range(3)))
                d.text((x, y), s, font=F11B if blue > 0.5 else F11, fill=col)
            else:
                d.text((x, y), s, font=F11, fill=C[kind])
            x += cw * len(s)
        last = (x, y, done)
    if last and cursor_on(T):
        d.rectangle([last[0] + 1, last[1], last[0] + 6, last[1] + 12], fill=C['p'])
    return im

# ---------- live music code ----------
CHORDS = [(0, 'Dm9'), (5, 'Bb^7'), (10, 'Gm9'), (15, 'D2')]
def chord_tok(T):
    # retype chord name live, half a second before each change
    cur = CHORDS[0][1]
    for tc, name in CHORDS[1:]:
        if T >= tc - 0.45:
            k = int(np.clip((T - (tc - 0.45)) / 0.35, 0, 1) * len(name))
            cur = name[:k] if k < len(name) else name
    return cur
FL_TRUENO = [2.47, 7.28, 12.47, 17.28]; FL_PULSO = [3.0, 13.0]
FL_PIANO = [1.0, 3.7, 8.6, 11.9, 15.4]; FL_CHORD = [0.0, 5.0, 10.0, 15.0]
def flash(T, times, dec=0.45):
    return max([np.exp(-(T - t) / dec) for t in times if T >= t] + [0])

M = [
    (0.00, 0.20, [("// en vivo", 'c')], []),
    (0.25, 0.55, [("$: ", 'o'), ("s", 'f'), ('("piano")', 's')], FL_PIANO),
    (0.55, 0.90, [(" .", 'p'), ("on", 'f'), ('("verso")', 's')], FL_PIANO),
    (1.20, 1.60, [("$: ", 'o'), ("chord", 'f'), ('("', 's'), ("CHORD", 'y'), ('")', 's')], FL_CHORD),
    (1.60, 1.85, [(" .", 'p'), ("s", 'f'), ('("pad")', 's')], []),
    (1.95, 2.35, [("$: ", 'o'), ("s", 'f'), ('("trueno")', 's')], FL_TRUENO),
    (2.50, 2.70, [("$: ", 'o'), ("s", 'f'), ('("pulso")', 's')], FL_PULSO),
    (2.70, 2.95, [(" .", 'p'), ("bell", 'f'), ('("d5 a5")', 's')], FL_PULSO),
    (12.4, 12.6, [(" .", 'p'), ("gain", 'f'), ("(", 'p'), ("1.3", 'n'), (")", 'p')], [13.0]),
    (12.65, 12.9, [(" .", 'p'), ("shimmer", 'f'), ("()", 'p')], [13.05]),
    (18.2, 18.5, [("hush", 'f'), ("()", 'p')], [18.6]),
]
# lines 9-10 are inserted under the pulse block
ORDER = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

def music_window(T, w, h):
    im = Image.new('RGB', (w, h), BG); d = ImageDraw.Draw(im)
    ty = 14
    d.rectangle([0, ty, w, ty + 14], fill=BAR)
    live = 0.5 + 0.5 * np.sin(T * TAU * 1.0)
    d.ellipse([26, ty + 4, 32, ty + 10], fill=(int(120 + 128 * live), 50, 50))
    d.text((36, ty + 2), "musica.js", font=F9, fill=C['p'])
    cw = d.textlength("M", font=F10)
    lh = 12
    shown = []
    for t0, t1, toks, fl in M:
        toks = [(chord_tok(T), k) if s == "CHORD" else (s, k) for s, k in toks]
        vis, done = typed(T, t0, t1, toks)
        if vis is not None: shown.append((vis, done, fl, t1))
    rows = 7
    scroll = max(0, len(shown) - rows)
    y0 = ty + 20
    last = None
    for j, (vis, done, fl, t1) in enumerate(shown[scroll:]):
        y = y0 + j * lh
        f = flash(T, fl) if done else 0
        if f > 0.02:
            d.rectangle([22, y - 1, w, y + lh - 2],
                        fill=tuple(int(BG[c] + ((56, 139, 253)[c] - BG[c]) * 0.55 * f) for c in range(3)))
        x = 26
        for s, kind in vis:
            col = np.array(C[kind]) + (255 - np.array(C[kind])) * 0.6 * f
            d.text((x, y), s, font=F10B if f > 0.4 else F10, fill=tuple(int(v) for v in col))
            x += cw * len(s)
        last = (x, y)
    if last and cursor_on(T):
        d.rectangle([last[0] + 1, last[1], last[0] + 5, last[1] + 10], fill=C['p'])
    return im

# ---------- spectrum visualiser ----------
sr, aud = wavfile.read('build/music.wav'); aud = aud.astype(np.float32).mean(1) / 32767
NB = 9
edges = np.geomspace(40, 9000, NB + 1)
win = np.hanning(4096)
freqs = np.fft.rfftfreq(4096, 1 / sr)
def spectrum(T):
    c = int(T * sr); seg = aud[max(0, c - 2048):c + 2048]
    if len(seg) < 4096: seg = np.pad(seg, (0, 4096 - len(seg)))
    s = np.abs(np.fft.rfft(seg * win))
    b = np.array([s[(freqs >= edges[i]) & (freqs < edges[i + 1])].mean() for i in range(NB)])
    db = 20 * np.log10(b + 1e-6)
    return np.clip((db + 10) / 55, 0, 1)

def viz_window(T, w, h):
    im = Image.new('RGB', (w, h), BG); d = ImageDraw.Draw(im)
    d.text((14, 12), "fft", font=F9, fill=C['g'])
    v = spectrum(T)
    bw = (w - 28) / NB
    base = h - 22
    for i, a in enumerate(v):
        bh = int(a * (h - 48))
        x = 14 + i * bw
        col = (63, 185, 80) if i < 3 else (88, 166, 255) if i < 7 else (210, 168, 255)
        for yb in range(base - bh, base, 4):
            d.rectangle([x + 1, yb, x + bw - 2, yb + 2], fill=col)
    return im

WIN = {'right': poem_window, 'left': music_window, 'mid': viz_window}

def code_layer(f, T):
    for name, fn in WIN.items():
        x, y, w, h, a = VOIDS[name]
        win_ = np.asarray(fn(T, w, h)).astype(np.float32)[..., ::-1]
        aa = (a * 0.97)[..., None]
        reg = f[y:y + h, x:x + w]
        # faint screen glow: keep a little of the original texture behind
        f[y:y + h, x:x + w] = reg * (1 - aa) + win_ * aa
    return f

# ---------- compose (same as v2 with the code layer inserted) ----------
def render(t, T):
    gf = R2.global_flash(t)
    f = R.sky(t)
    f = R2.lightning(f, t)
    f = code_layer(f, T)
    f = R.fog(f, t)
    f = R.water(f, t)
    f = R.doors(f, t)
    f = R2.pulse(f, t)
    dy = 6.0 * np.sin(TAU * t / 5)
    light = 1 + 1.5 * gf
    f = R2.draw_frags(f, t, dy, False, light)
    f, dy = R.sphere(f, t)
    od = np.hypot((xx - SC[0]) / (SR * R.SCALE), (yy - SC[1] - dy) / (SR * R.SCALE))
    sph_m = ss(1.0, 0.99, od)
    if gf > 0.01:
        f = f + (sph_m * R2.lum_src * 120 * gf)[..., None]
    rim = R2.sphere_rim(t)
    if rim > 0.01:
        ov = (yy - SC[1] - dy) / (SR * R.SCALE)
        rg = np.exp(-((od - 0.965) / 0.035) ** 2) * ss(-0.2, 0.8, ov) * sph_m
        f = f + (rg * 140 * rim)[..., None] * R2.BLUE
    f = R.figure(f, dy)
    f = R2.draw_frags(f, t, dy, True, light)
    f = f * R.vig
    f = f * (1 + 0.10 * gf)
    out = R.camera(f, t)
    dl = 1 + 1.6 * gf
    m = R2.particles_layer(R2.motes, t, 0.6) * dl
    b = R2.particles_layer(R2.bokeh, t, 4.0) * dl
    a = np.clip(m + b, 0, 1)[..., None]
    return out * (1 - a) + R2.DUST_COL * a

grain = np.random.default_rng(1)
def out_frame(i):
    T = i / FPS
    k = i % int(LOOP * FPS); t = k / FPS
    fr = render(t, T)
    if k < NX:
        a = (k + 0.5) / NX; a = a * a * (3 - 2 * a)
        fr = render(t + LOOP, T) * (1 - a) + fr * a
    fr += grain.normal(0, 3.0, (OH, OW, 1)).astype(np.float32)
    return np.clip(fr, 0, 255).astype(np.uint8)

if __name__ == '__main__':
    if sys.argv[1] == 'test':
        for i in map(int, sys.argv[2:]):
            cv2.imwrite(f'build/t3_{i:03d}.png', out_frame(i))
    else:
        out, a, b = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); tmp = out[:-4] + '.tmp.mp4'
        p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                              '-s', f'{OW}x{OH}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '18',
                              '-preset', 'veryfast', '-pix_fmt', 'yuv420p', tmp], stdin=subprocess.PIPE)
        for i in range(a, b):
            p.stdin.write(out_frame(i).tobytes())
            if i % 50 == 0: print(i, flush=True)
        p.stdin.close()
        if p.wait() == 0: os.rename(tmp, out)
