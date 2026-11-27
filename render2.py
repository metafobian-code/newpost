import sys, os, subprocess
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, cv2
import render as R
from render import ss, TAU, W, H, OW, OH, FPS, LOOP, N, NX, xx, yy, img, SC, SR

rng = np.random.default_rng(42)
lum_src = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255

# ---------------- lightning ----------------
EVENTS = [  # time, centre of cloud glow, radius, has bolt
    (2.5, (820, 300), 330, True),
    (7.3, (470, 160), 300, False),
    (7.55, (560, 120), 220, False),
]
def spikes(dt):
    return (np.exp(-(dt / 0.045) ** 2) + 0.75 * np.exp(-((dt - 0.13) / 0.05) ** 2)
            + 0.45 * np.exp(-((dt - 0.30) / 0.04) ** 2))
def flash_env(dt):
    tail = 0.35 * np.exp(-max(dt, 0) / 0.35) if dt > 0 else 0.0
    return spikes(dt) + tail

cloud_glow = []
for te, (cx, cy), rad, _ in EVENTS:
    g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rad ** 2)))
    g *= R.w_sky ** 0.5
    cloud_glow.append((g * (lum_src ** 1.6))[..., None])

def make_bolt(p0, p1, rough, depth):
    pts = [np.array(p0, float), np.array(p1, float)]
    for _ in range(depth):
        new = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            m = (a + b) / 2
            d = b - a; nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-6)
            m = m + nrm * rng.normal(0, rough * np.linalg.norm(d))
            new += [m, b]
        pts = new
    return np.array(pts)
main = make_bolt((870, 95), (745, 520), 0.22, 6)
branches = [make_bolt(main[i], main[i] + rng.uniform([-160, 60], [-40, 170]), 0.25, 4) for i in (14, 30, 44)]
bolt = np.zeros((H, W), np.float32)
cv2.polylines(bolt, [main.astype(np.int32)], False, 1.0, 2, cv2.LINE_AA)
for b in branches: cv2.polylines(bolt, [b.astype(np.int32)], False, 0.65, 1, cv2.LINE_AA)
bolt_glow = cv2.GaussianBlur(bolt, (0, 0), 7) * 3 + cv2.GaussianBlur(bolt, (0, 0), 22) * 4
bolt_layer = (bolt * 1.0 + bolt_glow)[..., None] * np.array([1.0, 0.93, 0.85], np.float32)
bolt_layer *= (R.w_sky ** 0.3)[..., None]

def global_flash(t):
    return sum(flash_env(t - te) * (1.0 if b else 0.6) for te, _, _, b in EVENTS)

def lightning(f, t):
    for (te, _, _, has_bolt), g in zip(EVENTS, cloud_glow):
        dt = t - te
        if -0.2 < dt < 2.0:
            f = f + g * (230 * flash_env(dt)) * np.array([1.0, 0.95, 0.9], np.float32)
            if has_bolt:
                f = f + bolt_layer * (255 * spikes(dt))
    return f

# ---------------- energy pulse ----------------
T_PULSE, DUR = 3.0, 2.1
DOOR = (762, 1042)
ground = ss(985, 1030, yy) * ss(0, 60, yy)
dist_e = lambda Rr: np.sqrt(((xx - DOOR[0]) / Rr) ** 2 + ((yy - DOOR[1]) / (Rr * 0.2)) ** 2)
BLUE = np.array([1.0, 0.8, 0.45], np.float32)

def door_boost(t):
    a = np.exp(-((t - (T_PULSE - 0.05)) / 0.18) ** 2) * 2.2
    a += np.exp(-((t - 7.75) / 0.12) ** 2) * 1.0 + np.exp(-((t - 7.95) / 0.08) ** 2) * 0.8
    return a

def pulse(f, t):
    p = (t - T_PULSE) / DUR
    if 0 < p < 1:
        Rr = 40 + 1150 * p ** 0.8
        de = dist_e(Rr)
        band = np.exp(-(((de - 1) * Rr) / (14 + 30 * p)) ** 2)
        trail = np.exp(-(((de - 0.85) * Rr) / (60 + 80 * p)) ** 2) * 0.35
        inten = (1 - p) ** 1.4
        f = f + ((band + trail) * ground * (0.35 + lum_src) * 150 * inten)[..., None] * BLUE
    b = door_boost(t)
    if b > 0.01:
        for (cx, cy), rad in [((762, 1042), 26), ((585, 1006), 12)]:
            g = np.exp(-(((xx - cx) / (rad * 3)) ** 2 + ((yy - cy) / (rad * 3.5)) ** 2))
            f = f + (g * 90 * b)[..., None] * BLUE
    return f

def sphere_rim(t):
    return np.exp(-((t - (T_PULSE + 0.75)) / 0.35) ** 2)

# ---------------- orbiting fragments ----------------
NF = 30
frags = []
for i in range(NF):
    nv = rng.integers(4, 7)
    angs = np.sort(rng.uniform(0, TAU, nv))
    rads = rng.uniform(0.55, 1.0, nv)
    shape = np.stack([np.cos(angs) * rads, np.sin(angs) * rads], 1)
    frags.append(dict(shape=shape, size=rng.uniform(4, 15),
                      a0=rng.uniform(0, TAU), speed=rng.choice([1, 1, 2]),
                      rx=rng.uniform(320, 400), ry=rng.uniform(50, 85),
                      dy=rng.normal(0, 18), spin=rng.choice([-2, -1, 1, 2]), sp0=rng.uniform(0, TAU),
                      tone=rng.uniform(0.6, 1.1)))
TILT = np.deg2rad(-11)

def frag_pos(fr, t, dy_s):
    a = fr['a0'] + TAU * fr['speed'] * t / LOOP
    x, y = fr['rx'] * np.cos(a), fr['ry'] * np.sin(a) + fr['dy']
    xr = x * np.cos(TILT) - y * np.sin(TILT); yr = x * np.sin(TILT) + y * np.cos(TILT)
    return SC[0] + xr, SC[1] + 40 + yr + dy_s, np.sin(a)  # depth: >0 front

def draw_frags(f, t, dy_s, front, light):
    layer = np.zeros((H, W, 3), np.float32); alpha = np.zeros((H, W), np.float32)
    any_ = False
    for fr in frags:
        x, y, dep = frag_pos(fr, t, dy_s)
        if (dep > 0) != front: continue
        if not front and np.hypot(x - SC[0], y - SC[1] - dy_s) < SR * R.SCALE: continue
        any_ = True
        s = fr['size'] * (1 + 0.25 * dep)
        rot = fr['sp0'] + TAU * fr['spin'] * t / LOOP
        c, sn = np.cos(rot), np.sin(rot)
        pts = fr['shape'] @ np.array([[c, sn], [-sn, c]]) * s + [x, y]
        pts16 = (pts * 16).astype(np.int32)
        base = 40 * fr['tone'] * (0.75 + 0.25 * dep)
        cv2.fillPoly(layer, [pts16], (base, base, base * 1.05), cv2.LINE_AA, 4)
        top = pts[np.argsort(pts[:, 1])[:2]]
        hl = 170 * fr['tone'] * light
        cv2.line(layer, tuple((top[0] * 16).astype(int)), tuple((top[1] * 16).astype(int)),
                 (hl, hl, hl * 1.05), 1, cv2.LINE_AA, 4)
        cv2.fillPoly(alpha, [pts16], 1.0, cv2.LINE_AA, 4)
    if not any_: return f
    alpha = np.maximum(alpha, (layer.max(2) > 0) * 1.0)
    if not front:
        layer = cv2.GaussianBlur(layer, (0, 0), 0.7); alpha = cv2.GaussianBlur(alpha, (0, 0), 0.7)
    a = alpha[..., None]
    return f * (1 - a) + layer * a

# ---------------- dust (output space) ----------------
def make_particles(n, rmin, rmax, amin, amax, amp):
    return dict(x=rng.uniform(0, OW, n), y=rng.uniform(0, OH, n), r=rng.uniform(rmin, rmax, n),
                a=rng.uniform(amin, amax, n), ph=rng.uniform(0, TAU, (n, 6)),
                amp=amp * rng.uniform(0.5, 1.3, n), tw=rng.uniform(0, TAU, n))
motes = make_particles(160, 0.8, 1.8, 0.35, 0.8, 40)
bokeh = make_particles(14, 7, 18, 0.10, 0.22, 70)

def particles_layer(P, t, blur):
    lay = np.zeros((OH, OW), np.float32)
    w = TAU * t / LOOP
    ph = P['ph']
    x = P['x'] + P['amp'] * (np.sin(w + ph[:, 0]) + 0.5 * np.sin(2 * w + ph[:, 1]) + 0.3 * np.sin(3 * w + ph[:, 2]))
    y = P['y'] + P['amp'] * (0.8 * np.sin(w + ph[:, 3]) + 0.4 * np.sin(2 * w + ph[:, 4]) + 0.3 * np.sin(4 * w + ph[:, 5]))
    tw = 0.65 + 0.35 * np.sin(3 * w + P['tw'])
    for xi, yi, ri, ai, ti in zip(x, y, P['r'], P['a'], tw):
        cv2.circle(lay, (int(xi * 16), int(yi * 16)), int(ri * 16), float(ai * ti), -1, cv2.LINE_AA, 4)
    if blur: lay = cv2.GaussianBlur(lay, (0, 0), blur)
    return lay

DUST_COL = np.array([215, 222, 230], np.float32)

# ---------------- compose ----------------
def render(t):
    gf = global_flash(t)
    f = R.sky(t)
    f = lightning(f, t)
    f = R.fog(f, t)
    f = R.water(f, t)
    f = R.doors(f, t)
    f = pulse(f, t)
    dy = 6.0 * np.sin(TAU * t / 5)
    light = 1 + 1.5 * gf
    f = draw_frags(f, t, dy, False, light)
    f, dy = R.sphere(f, t)
    # flash on sphere + blue rim from energy pulse
    od = np.hypot((xx - SC[0]) / (SR * R.SCALE), (yy - SC[1] - dy) / (SR * R.SCALE))
    sph_m = ss(1.0, 0.99, od)
    if gf > 0.01:
        f = f + (sph_m * lum_src * 120 * gf)[..., None]
    rim = sphere_rim(t)
    if rim > 0.01:
        ov = (yy - SC[1] - dy) / (SR * R.SCALE)
        rg = np.exp(-((od - 0.965) / 0.035) ** 2) * ss(-0.2, 0.8, ov) * sph_m
        f = f + (rg * 140 * rim)[..., None] * BLUE
    f = R.figure(f, dy)
    f = draw_frags(f, t, dy, True, light)
    f = f * R.vig
    f = f * (1 + 0.10 * gf)
    out = R.camera(f, t)
    # dust lit by flash
    dl = 1 + 1.6 * gf
    m = particles_layer(motes, t, 0.6) * dl
    b = particles_layer(bokeh, t, 4.0) * dl
    a = np.clip(m + b, 0, 1)[..., None]
    out = out * (1 - a) + DUST_COL * a
    return out

grain = np.random.default_rng(1)
def out_frame(i):
    t = i / FPS
    fr = render(t)
    if i < NX:
        a = (i + 0.5) / NX; a = a * a * (3 - 2 * a)
        fr = render(t + LOOP) * (1 - a) + fr * a
    fr += grain.normal(0, 3.0, (OH, OW, 1)).astype(np.float32)
    return np.clip(fr, 0, 255).astype(np.uint8)

if __name__ == '__main__':
    if sys.argv[1] == 'test':
        for i in map(int, sys.argv[2:]):
            cv2.imwrite(f'build/t2_{i:03d}.png', out_frame(i))
    else:
        out = sys.argv[2]; tmp = out[:-4] + '.tmp.mp4'
        p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                              '-s', f'{OW}x{OH}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '18',
                              '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', tmp],
                             stdin=subprocess.PIPE)
        for i in range(N):
            p.stdin.write(out_frame(i).tobytes())
            if i % 60 == 0: print(i, flush=True)
        p.stdin.close()
        if p.wait() == 0: os.rename(tmp, out)
