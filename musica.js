// carta desde después — partitura en estilo live coding
// ------------------------------------------------------------------
// Es la "partitura" que aparece escribiéndose en el portal izquierdo
// del video. Está inspirada en la sintaxis de Strudel, pero los sonidos
// ("trueno", "pulso", "campana"...) no existen en Strudel: el audio real
// se sintetiza con src/music.py. Léela como un mapa de la pieza.
// Duración: 20 s · Tonalidad: re menor · Tiempos en segundos.

setcps(0.5)

// piano: unas notas suaves cada vez que aparece un verso
$: s("piano").on("verso")
   .at(1.0, 3.7, 8.6, 11.9, 15.4)
   .notes("<[d4 a4 d5] [f4 c5 f5] [bb3 f4 a4] [g4 b4 e5] [d4 a4 d5 a5]>")

// pad: cuatro acordes, uno cada 5 s
$: chord("<Dm9 Bb^7 Gm9 D2>").slow(5)
   .s("pad").lpf(700).room(0.9)

// bajo y viento de fondo
$: n("d1 d2").s("sub")
$: s("viento").bandpass(250, 1800)

// truenos: rayo + retumbo; los lejanos suenan más suaves
$: s("trueno").at(2.47, 12.47)
$: s("trueno").at(7.28, 17.28).gain(0.5).lejos()

// pulso de energía: subida + golpe grave + campanas
$: s("pulso").at(3.0, 13.0)
   .bell("d5 a5 e6 a4")
   .gain("<1 1.3>")     // el segundo pulso es el clímax: "puerta azul"
   .shimmer()           // campanitas agudas a los 13.05 s

hush()                  // 18.4 s → silencio
