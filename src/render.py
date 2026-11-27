import cv2, numpy as np, subprocess, sys, os

SRC = 'assets/imagen.png'
img = cv2.imread(SRC).astype(np.float32)
H, W = img.shape[:2]
FPS, LOOP, XF = 30, 10.0, 1.5
N, NX = int(FPS * LOOP), int(FPS * XF)
OW, OH = 1080, 1350
TAU = 2 * np.pi

def ss(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

# ---------- figure mask + clean plate ----------
hsv = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2HSV)
x0, x1, y0, y1 = 305, 405, 70, 335
sub = hsv[y0:y1, x0:x1]
m = ((sub[:, :, 1] > 55) | (sub[:, :, 2] < 55)).astype(np.uint8) * 255
m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
n, l, st, _ = cv2.connectedComponentsWithStats(m)
m = (l == 1 + np.argmax(st[1:, 4])).astype(np.uint8) * 255
ff = m.copy(); mm = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8)
cv2.floodFill(ff, mm, (0, 0), 255); m = m | cv2.bitwise_not(ff)
fig = np.zeros((H, W), np.uint8); fig[y0:y1, x0:x1] = m
fig[312:, :] = 0; fig[312:332, 326:383] = 255          # feet only, not the sphere top
fig = cv2.dilate(fig, np.ones((3, 3), np.uint8))
fig_a = cv2.GaussianBlur(fig.astype(np.float32) / 255, (5, 5), 1.2)[..., None]
plate = cv2.inpaint(img.astype(np.uint8), cv2.dilate(fig, np.ones((11, 11), np.uint8)), 9,
                    cv2.INPAINT_TELEA).astype(np.float32)
fig_dist = cv2.distanceTransform(255 - cv2.dilate(fig, np.ones((7, 7), np.uint8)), cv2.DIST_L2, 5)

# ---------- sphere ----------
SC = np.array([341.0, 591.0]); SR = 287.0
d_sph = np.hypot(xx - SC[0], yy - SC[1])

# ---------- sky swirl field ----------
VC = np.array([690.0, 460.0])
rx, ry = xx - VC[0], yy - VC[1]
r = np.hypot(rx, ry); ang = np.arctan2(ry, rx)
yend0 = 540 + (700 - 540) * ss(820, 760, xx)
yend1 = 610 + (790 - 610) * ss(820, 760, xx)
w_sky = (1 - ss(yend0, yend1, yy)) * ss(SR + 4, SR + 80, d_sph) * ss(4, 45, fig_dist)
theta_r = 0.13 / (1 + r / 380.0)

def sky(t):
    s = t / LOOP
    a = ang - theta_r * s * w_sky
    rr = r * (1 + 0.035 * s * w_sky)
    mx = (VC[0] + rr * np.cos(a)).astype(np.float32)
    my = (VC[1] + rr * np.sin(a)).astype(np.float32)
    return cv2.remap(plate, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

# ---------- fog ----------
rng = np.random.default_rng(7)
def tile_noise(h, w, sig):
    nz = rng.random((h, w)).astype(np.float32)
    big = np.tile(nz, (1, 3))
    big = cv2.GaussianBlur(big, (0, 0), sig)
    return big[:, w:2 * w]
fog_tex = 0.6 * tile_noise(H, W, 40) + 0.4 * tile_noise(H, W, 14)
fog_tex = (fog_tex - fog_tex.min()) / (fog_tex.max() - fog_tex.min())
fog_tex = ss(0.3, 0.85, fog_tex)
fog_band = np.exp(-((yy - 965) / 75.0) ** 2) * (0.35 + 0.65 * ss(880, 740, xx))
FOG_COL = np.array([212, 208, 204], np.float32)

def fog(frame, t):
    sh = int(round(t * 14)) % W
    f = np.roll(fog_tex, sh, axis=1)
    f2 = np.roll(fog_tex[::-1], -int(round(t * 8)) % W, axis=1)
    a = (0.20 * f + 0.10 * f2) * fog_band
    return frame * (1 - a[..., None]) + FOG_COL * a[..., None]

# ---------- water ----------
wm = np.zeros((H, W), np.uint8)
poly = np.array([[395, 1098], [560, 1098], [480, 1140], [470, 1215], [525, 1255], [560, 1330],
                 [565, 1402], [395, 1402], [415, 1320], [380, 1262], [315, 1215], [330, 1150]], np.int32)
cv2.fillPoly(wm, [poly], 255)
wm = cv2.GaussianBlur(wm.astype(np.float32) / 255, (0, 0), 10)
wnoise = tile_noise(H, W, 5)

def water(frame, t):
    dx = 1.8 * np.sin(yy * 0.21 + t * 2 * TAU / 2.5 + wnoise * 9) * wm
    dy = 0.8 * np.sin(xx * 0.05 - t * TAU / 2.5) * wm
    out = cv2.remap(frame, (xx + dx).astype(np.float32), (yy + dy).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    glint = np.clip(np.sin(yy * 0.33 - t * TAU / 1.25 + wnoise * 14) - 0.82, 0, 1) / 0.18
    lum = cv2.cvtColor(np.clip(frame, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY) / 255.0
    out += (glint * wm * lum * 55)[..., None]
    return out

# ---------- doors ----------
DOORS = [((762, 1042), 26, 0.0, 1.0), ((585, 1006), 12, 1.7, 0.7)]
GLOW = np.array([1.0, 0.82, 0.55], np.float32)

def doors(frame, t):
    for (cx, cy), rad, ph, k in DOORS:
        p = 0.55 + 0.45 * np.sin(TAU * t / (10 / 3) + ph)
        p += 0.08 * np.sin(TAU * t * 3.0 + ph * 2)       # tiny flicker
        g = np.exp(-(((xx - cx) / (rad * 1.1)) ** 2 + ((yy - cy) / (rad * 1.9)) ** 2))
        g2 = np.exp(-(((xx - cx) / (rad * 4)) ** 2 + ((yy - cy) / (rad * 4)) ** 2))
        frame = frame + (GLOW * ((120 * g + 40 * g2) * p * k)[..., None])
    return frame

# ---------- sphere layer ----------
SCALE = (SR + 9) / SR
u = (xx - SC[0]) / SR; v = (yy - SC[1]) / SR
rad2 = u * u + v * v
inside = rad2 < 0.999
cw = np.sqrt(np.clip(1 - v * v, 1e-4, 1))
lon = np.arcsin(np.clip(u / cw, -1, 1))
spec_base = None

def sphere(frame, t):
    dy = 6.0 * np.sin(TAU * t / 5)
    phi = 0.07 * np.sin(TAU * t / LOOP)
    # rotate reflection in sphere-space (output coords -> sample coords)
    ou = (xx - SC[0]) / (SR * SCALE); ov = (yy - SC[1] - dy) / (SR * SCALE)
    ocw = np.sqrt(np.clip(1 - ov * ov, 1e-4, 1))
    olon = np.arcsin(np.clip(ou / ocw, -1, 1)) - phi * (1 - np.abs(ov) * 0.5)
    su = np.sin(olon) * ocw
    mx = (SC[0] + su * SR).astype(np.float32)
    my = (SC[1] + ov * SR).astype(np.float32)
    sph = cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    od = np.hypot(ou, ov)
    alpha = ss(1.0, 0.993, od)[..., None]
    # moving specular sweep along upper-left limb
    a0 = -2.3 + 0.55 * np.sin(TAU * t / LOOP)
    hx, hy = 0.72 * np.cos(a0), 0.72 * np.sin(a0)
    spec = np.exp(-(((ou - hx) ** 2 + (ov - hy) ** 2) / 0.018)) * (od < 1)
    sph = sph + (spec * 38)[..., None]
    return frame * (1 - alpha) + sph * alpha, dy

def figure(frame, dy):
    off = -(SCALE - 1) * SR + dy
    M = np.float32([[1, 0, 0], [0, 1, off]])
    f = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    a = cv2.warpAffine(fig_a, M, (W, H), flags=cv2.INTER_LINEAR)[..., None]
    return frame * (1 - a) + f * a

# ---------- camera + grade ----------
vig = (1 - 0.28 * ss(0.45, 1.05, np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2))))[..., None]

def camera(frame, t):
    z = 1.0 + 0.03 * (0.5 - 0.5 * np.cos(TAU * t / LOOP))
    fx, fy = 560.0, 640.0
    s = OW / W * z
    tx = OW / 2 - fx * s + (fx - W / 2) * (OW / W) * 0  # keep focal point near centre
    tx = OW / 2 - (W / 2 + (fx - W / 2) * (1 - 1 / z)) * s
    ty = OH / 2 - (H / 2 + (fy - H / 2) * (1 - 1 / z)) * s
    tx += 4 * np.sin(TAU * t / LOOP); ty += 3 * np.sin(TAU * t / 5 + 1)
    M = np.float32([[s, 0, tx], [0, s, ty]])
    return cv2.warpAffine(frame, M, (OW, OH), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

def render(t):
    f = sky(t)
    f = fog(f, t)
    f = water(f, t)
    f = doors(f, t)
    f, dy = sphere(f, t)
    f = figure(f, dy)
    f = f * vig
    return camera(f, t)

grain_rng = np.random.default_rng(1)
def out_frame(i):
    t = i / FPS
    fr = render(t)
    if i < NX:
        a = (i + 0.5) / NX
        a = a * a * (3 - 2 * a)
        fr = render(t + LOOP) * (1 - a) + fr * a
    fr += grain_rng.normal(0, 3.0, (OH, OW, 1)).astype(np.float32)
    return np.clip(fr, 0, 255).astype(np.uint8)

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'test':
        for i in map(int, sys.argv[2:]):
            cv2.imwrite(f'build/test_{i:03d}.png', out_frame(i))
    else:
        out = sys.argv[2]; tmp = out[:-4] + '.tmp.mp4'
        p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                              '-s', f'{OW}x{OH}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '18',
                              '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', tmp],
                             stdin=subprocess.PIPE)
        for i in range(N):
            p.stdin.write(out_frame(i).tobytes())
            if i % 30 == 0: print(i, flush=True)
        p.stdin.close()
        if p.wait() == 0: os.rename(tmp, out)
