import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
from scipy.io import wavfile

SR = 48000
DUR = 20.0
n = int(SR * DUR)
t = np.arange(n) / SR
rng = np.random.default_rng(3)
mid = lambda m: 440 * 2 ** ((m - 69) / 12)

def lp(x, f, o=2): return sosfilt(butter(o, f, 'low', fs=SR, output='sos'), x)
def hp(x, f, o=2): return sosfilt(butter(o, f, 'high', fs=SR, output='sos'), x)
def bp(x, a, b, o=2): return sosfilt(butter(o, [a, b], 'band', fs=SR, output='sos'), x)
def ss(e0, e1, x):
    k = np.clip((x - e0) / (e1 - e0), 0, 1); return k * k * (3 - 2 * k)

def stereo(x, pan=0.0):
    l = np.cos((pan + 1) * np.pi / 4); r = np.sin((pan + 1) * np.pi / 4)
    return np.stack([x * l, x * r], 1)

dry = np.zeros((n, 2)); wet = np.zeros((n, 2))

# ---------- pad ----------
def saw(f, ph):
    return 2 * ((f * t + ph) % 1) - 1
CHORDS = [(0, 6.2, [50, 57, 60, 64, 65]),
          (4.8, 11.2, [46, 53, 57, 62, 69]),
          (9.8, 16.2, [43, 50, 58, 65, 69]),
          (14.8, 20.5, [50, 57, 62, 64, 69])]
for t0, t1, notes in CHORDS:
    env = ss(t0, t0 + 1.6, t) * (1 - ss(t1 - 1.6, t1, t))
    for k, m in enumerate(notes):
        f = mid(m)
        v = sum(saw(f * (1 + d), rng.random()) for d in (-0.004, 0.0, 0.0045)) / 3
        v = lp(v, 700 + 250 * k / len(notes), 2)
        v *= env * (0.9 + 0.1 * np.sin(2 * np.pi * (0.13 + 0.05 * k) * t + k))
        p = stereo(v * 0.055, -0.6 + 1.2 * k / (len(notes) - 1))
        dry += p * 0.6; wet += p

# sub drone
sub = np.sin(2 * np.pi * mid(38) * t) * 0.10 + np.sin(2 * np.pi * mid(26) * t) * 0.07
dry += stereo(sub * ss(0, 2, t))

# ---------- air / wind ----------
for side, pan in ((0, -0.7), (1, 0.7)):
    nz = rng.normal(0, 1, n)
    w = bp(nz, 250, 1800) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.07 * t + side * 2)) ** 2
    dry += stereo(w * 0.035, pan)

# ---------- thunder ----------
def thunder(t0, amp, crack, far):
    seg = (t >= t0)
    tt = np.clip(t - t0, 0, None)
    nz = rng.normal(0, 1, n)
    rum = lp(nz, 160 if not far else 110, 2)
    mod = lp(rng.normal(0, 1, n), 3) ; mod = 0.5 + np.abs(mod) / (np.abs(mod).max() + 1e-9)
    env = (1 - np.exp(-tt / 0.08)) * np.exp(-tt / (3.2 if not far else 2.5)) * seg
    out = rum * env * mod
    out = out / (np.abs(out).max() + 1e-9) * amp
    if crack:
        ck = hp(rng.normal(0, 1, n), 1500) * np.exp(-tt / 0.06) * seg
        ck += bp(rng.normal(0, 1, n), 300, 3000) * np.exp(-tt / 0.25) * seg * 0.5
        ck = ck / (np.abs(ck).max() + 1e-9) * amp * 0.55
        out = out + ck
    return out
for t0, amp, crack, far, pan in [(2.47, 0.55, True, False, 0.35), (7.28, 0.3, False, True, -0.4),
                                 (12.47, 0.6, True, False, 0.35), (17.28, 0.32, False, True, -0.4)]:
    th = thunder(t0, amp, crack, far)
    dry += stereo(th, pan) * 1.5; wet += stereo(th, pan) * 0.3

# ---------- energy pulse ----------
def bell(f0, t0, amp, decay=4.0):
    tt = np.clip(t - t0, 0, None); on = t >= t0
    parts = [(1, 1), (2.0, 0.5), (2.76, 0.35), (5.4, 0.18), (8.9, 0.08)]
    out = sum(a * np.sin(2 * np.pi * f0 * r * tt) * np.exp(-tt * (1 + r * 0.6) / decay) for r, a in parts)
    return out * on * (1 - np.exp(-tt / 0.004)) * amp

def pulse(t0, amp):
    out = np.zeros((n, 2))
    # riser
    tt = t - (t0 - 1.0)
    rise = ss(0, 1.0, tt) * (t < t0 + 0.02)
    sw = bp(rng.normal(0, 1, n), 400, 6000) * rise ** 3 * 0.08
    out += stereo(sw)
    # sub boom
    tb = np.clip(t - t0, 0, None); on = t >= t0
    f = 55 * np.exp(-tb / 0.6) + 34
    boom = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tb / 1.6) * on * 0.26
    out += stereo(boom)
    # bells
    for m, p, a in ((74, -0.3, 0.06), (81, 0.3, 0.05), (88, 0.0, 0.03), (69, -0.1, 0.05)):
        out += stereo(bell(mid(m), t0 + rng.uniform(0, 0.04), a * amp), p)
    return out
for t0, amp in ((3.0, 0.8), (13.0, 1.3)):
    p = pulse(t0, amp)
    dry += p * 0.7; wet += p * 0.8
# extra shimmer when "puerta azul" turns blue
for i, m in enumerate((86, 90, 93, 98)):
    b = stereo(bell(mid(m), 13.05 + i * 0.11, 0.025, 3.0), -0.5 + i / 3)
    dry += b * 0.4; wet += b

# ---------- verse notes (soft piano) ----------
def piano(m, t0, amp, decay=2.5):
    f0 = mid(m); tt = np.clip(t - t0, 0, None); on = t >= t0
    out = sum((0.6 ** (k - 1)) * np.sin(2 * np.pi * f0 * k * (1 + 0.0004 * k * k) * tt) * np.exp(-tt * k ** 0.7 / decay)
              for k in range(1, 7))
    return out * on * (1 - np.exp(-tt / 0.006)) * amp
VERSE = [(1.0, [62, 69, 74]), (3.7, [65, 72, 77]), (8.6, [58, 65, 69]),
         (11.9, [67, 71, 76]), (15.4, [62, 69, 74, 81])]
for t0, notes in VERSE:
    for k, m in enumerate(notes):
        pz = stereo(piano(m, t0 + k * 0.09, 0.05 if m < 80 else 0.035, 3.0 if t0 < 15 else 4.5), -0.25 + 0.25 * k)
        dry += pz * 0.6; wet += pz

# ---------- reverb ----------
L = int(SR * 4.0); ti = np.arange(L) / SR
ir = np.stack([rng.normal(0, 1, L) * np.exp(-ti / 0.9) for _ in range(2)], 1)
ir[:, 0] = lp(ir[:, 0], 6000); ir[:, 1] = lp(ir[:, 1], 6000)
ir /= np.sqrt((ir ** 2).sum(0))
rev = np.stack([fftconvolve(wet[:, c], ir[:, c])[:n] for c in range(2)], 1)
mix = dry + rev * 0.9

# ---------- master ----------
mix = hp(mix.T, 25).T
mix *= (ss(0, 0.4, t) * (1 - ss(DUR - 1.6, DUR - 0.05, t)))[:, None]
mix /= np.abs(mix).max()
mix = np.tanh(mix * 1.3) / np.tanh(1.3) * 0.89
wavfile.write('build/music.wav', SR, (mix * 32767).astype(np.int16))
print('ok', np.abs(mix).max())
