#!/usr/bin/env bash
# Genera musica + video desde cero. Ejecutar desde la raiz del repo.
set -euo pipefail
mkdir -p build out

echo "1/4  Componiendo la musica..."
python3 src/music.py

echo "2/4  Detectando los portales..."
python3 src/make_masks.py

echo "3/4  Renderizando los 600 cuadros (dos mitades en paralelo)..."
python3 src/render3.py full build/parteA.mp4 0 300 &
python3 src/render3.py full build/parteB.mp4 300 600 &
wait

echo "4/4  Uniendo video y audio..."
printf "file 'parteA.mp4'\nfile 'parteB.mp4'\n" > build/lista.txt
ffmpeg -y -loglevel error -f concat -safe 0 -i build/lista.txt -i build/music.wav \
  -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k -shortest -movflags +faststart \
  out/carta_desde_despues.mp4
echo "Listo: out/carta_desde_despues.mp4"
