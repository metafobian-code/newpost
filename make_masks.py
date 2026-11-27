"""Detecta los huecos negros de los tres arcos (los "portales") y guarda sus mascaras."""
import os, cv2, numpy as np

os.makedirs('build', exist_ok=True)
im = cv2.imread('assets/imagen.png')
g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (7, 7), 0)
for name, seed, tol in [('right', (990, 840), 14), ('mid', (690, 900), 12), ('left', (140, 910), 12)]:
    mk = np.zeros((g.shape[0] + 2, g.shape[1] + 2), np.uint8)
    cv2.floodFill(g.copy(), mk, seed, 0, tol, tol,
                  cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8))
    m = mk[1:-1, 1:-1]
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    np.save(f'build/void_{name}.npy', m)
    print(name, int((m > 0).sum()), 'px')
