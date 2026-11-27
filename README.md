# Carta desde después

<p align="center">
  <img src="media/preview.gif" alt="Vista previa: una esfera de espejo flota bajo un vórtice de nubes; dentro de los arcos se escribe el poema como código" width="360">
</p>

> No temas a este futuro.  
> Es solo el pasado con la luz apagada,  
> y alguien, siempre alguien,  
> dejando encendida una `puerta azul`  
> por si regresas.

Una imagen fija convertida en un poema animado de 20 segundos. El cielo gira, la esfera de mercurio flota, caen relámpagos y los portales negros de los arcos se vuelven pantallas. En una se escribe el poema como **JSON**, en otra se programa la **música en vivo** y en la del centro se ve el espectro del audio.

▶️ **Verlo en línea:** https://metafobian-code.github.io/newpost/ · **Video completo con sonido:** [`media/carta_desde_despues.mp4`](media/carta_desde_despues.mp4)

---

## Qué pasa en el video

| Tiempo | Imagen | Código | Sonido |
|---|---|---|---|
| 0–1 s | Nubes en espiral, polvo flotando | `poema.json` abre `{` | Pad en re menor, viento |
| 1.0 s | | `["No temas", "a este futuro."]` | Piano |
| 2.5 s | ⚡ Rayo dentro del vórtice | `s("trueno")` se ilumina | Trueno |
| 3.0 s | Onda azul desde la puerta | `s("pulso")` se ilumina | Golpe grave y campanas |
| 7.3 s | Doble destello lejano | | Trueno distante |
| 13.0 s | Segundo pulso | **`puerta azul`** se enciende | Clímax con campanitas |
| 15.4 s | | `["por si regresas."]` | Resolución en re |
| 17.3 s | | `"esperando": true` | |
| 18.4 s | | `hush()` | Silencio |

## Estructura

```
.
├── index.html                 página para ver el video en el navegador
├── assets/imagen.png          imagen original
├── media/
│   ├── carta_desde_despues.mp4   video final (20 s, 1080×1350, con audio)
│   ├── preview.gif               vista previa para este README
│   └── poster.jpg                portada mientras carga el video
├── poema/poema.json           el poema completo y los tiempos de cada verso
├── musica/
│   ├── musica.js              partitura en estilo live coding
│   └── musica.wav             banda sonora original
├── src/
│   ├── render.py              cielo, esfera, niebla, agua, puertas, cámara
│   ├── render2.py             relámpagos, pulso, fragmentos, polvo
│   ├── render3.py             ventanas de código en los portales
│   ├── make_masks.py          detecta los huecos de los arcos
│   └── music.py               síntesis de la música
└── build.sh                   genera todo desde cero
```

## Generarlo tú mismo

Requisitos: Python 3.10+ y [ffmpeg](https://ffmpeg.org/).

```bash
pip install -r requirements.txt
./build.sh            # unos 6 min con 2 núcleos → out/carta_desde_despues.mp4
```

Para ver solo algunos cuadros: `python3 src/render3.py test 75 390`. Los guarda en `build/`.

## Cómo está hecho

Todo es código, sin IA generativa de video ni audio.

- **Animación:** NumPy y OpenCV deforman la imagen original. Las nubes rotan alrededor del centro del vórtice y el reflejo de la esfera gira en coordenadas esféricas. El rayo se dibuja con desplazamiento de punto medio.
- **Loop:** el fondo dura 10 s y se funde sobre sí mismo para repetirse sin corte.
- **Música:** se sintetiza nota por nota con osciladores, ruido filtrado y una reverb por convolución, y se sincroniza a mano con los eventos del video.
- **Estilo del código:** la paleta de colores del tema oscuro de GitHub, con DejaVu Sans Mono.
