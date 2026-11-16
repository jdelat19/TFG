# Comportamiento de perro: de dónde sale cada reacción

El TurtleBot2 reacciona a la emoción de la persona imitando a un perro
(`src/human_detection/src/dog_behaviors.py`). Esta tabla es el **punto de partida**: con la IA
personalizada el robot la va cambiando según lo que funcione con cada persona.

Para cada emoción se indica qué dicen los estudios sobre perros y cuánto respaldan lo que hace el
robot. Una base que solo avanza y gira únicamente puede aproximar el lenguaje corporal. Por ejemplo,
"mover la cola" son giros rápidos de ±15° y "ladear la cabeza" es un giro corto con una pausa.

| Emoción | Qué dicen los estudios | Qué hace el robot | Respaldo |
|---|---|---|---|
| Feliz | Los perros se acercan más a caras humanas contentas que a enfadadas [5] y prefieren a la persona que ha mostrado una emoción positiva [6]. Ante su dueño mueven la cola con más fuerza, con un sesgo hacia la derecha que se asocia a acercarse [3] | **Saluda**: se acerca rápido y, al llegar, mueve la cola | Bueno |
| Triste | Ante una persona que finge llorar, los perros la miran y se le acercan, sea o no su dueño, con un acercamiento que observadores ciegos calificaron de sumiso [1] | **Consuela**: se acerca despacio hasta quedarse muy cerca y se queda quieto | Bueno (el estudio más directo) |
| Enojo | Los perros apartan la mirada de las caras humanas enfadadas, posiblemente para apaciguar [4]. Les cuesta acercarse a ellas [5] y evitan a quien ha mostrado una emoción negativa [6] | **Rabo entre las patas**: retrocede mirando a la persona y se esconde bajo una mesa | Apartarse, sí. Esconderse es una versión exagerada de la evitación |
| Disgusto | No se han encontrado estudios específicos. Los trabajos agrupan las emociones en positivas y negativas [2, 6] | Igual que con el enojo | Solo por ser una emoción negativa |
| Miedo | Cuando el dueño muestra miedo ante un objeto, el perro se aleja de él e imita a su dueño [7]. Ante una amenaza, el perro busca a su dueño como refugio [8, 9] | **Se pone a su lado** | Parcial: los estudios tratan el miedo del perro, no el del dueño |
| Sorpresa | No se han encontrado estudios. Ladear la cabeza se ha relacionado con procesar estímulos con significado, como palabras conocidas [10], no con la sorpresa del dueño | **Curiosea**: ladea la cabeza y se acerca a olisquear a pasitos | Decisión de diseño |
| Neutral | No se han encontrado estudios. Lo más cercano es que el perro busca la cercanía de su dueño como parte del apego [8] | **Le sigue** a ~1 m | Decisión de diseño |

Los comportamientos que solo usa la IA (**jugar**, **husmear** y **sentarse**) son decisiones de
diseño, sin un estudio detrás.

## Referencias

> Resumidas a partir de los resúmenes y de la prensa sobre cada estudio, no de los textos
> completos. Hay que comprobar los datos bibliográficos (volumen, páginas, año) antes de citarlos.

1. Custance, D. y Mayer, J. (2012). Empathic-like responding by domestic dogs (*Canis familiaris*)
   to distress in humans: an exploratory study. *Animal Cognition*, 15(5), 851–859.
   doi:10.1007/s10071-012-0510-1
2. Albuquerque, N., Guo, K., Wilkinson, A., Savalli, C., Otta, E. y Mills, D. (2016). Dogs
   recognize dog and human emotions. *Biology Letters*, 12(1). doi:10.1098/rsbl.2015.0883
3. Quaranta, A., Siniscalchi, M. y Vallortigara, G. (2007). Asymmetric tail-wagging responses by
   dogs to different emotive stimuli. *Current Biology*, 17(6).
4. Somppi, S. et al. (2016). Dogs evaluate threatening facial expressions by their biological
   validity: evidence from gazing patterns. *PLoS ONE*.
5. Müller, C. A., Schmitt, K., Barber, A. L. A. y Huber, L. (2015). Dogs can discriminate emotional
   expressions of human faces. *Current Biology*, 25(5).
6. Albuquerque, N. et al. (2021). Dogs can infer implicit information from human emotional
   expressions. *Animal Cognition*.
7. Merola, I., Prato-Previde, E. y Marshall-Pescini, S. (2012). Social referencing in dog-owner
   dyads? *Animal Cognition*, 15, 175–185. Y: Dogs' social referencing towards owners and
   strangers. *PLoS ONE*, 7, e47653.
8. Topál, J., Miklósi, Á., Csányi, V. y Dóka, A. (1998). Attachment behavior in dogs (*Canis
   familiaris*): a new application of Ainsworth's (1969) Strange Situation Test. *Journal of
   Comparative Psychology*, 112(3).
9. Gácsi, M. et al. (2013). Human analogue safe haven effect of the owner: behavioural and heart
   rate response to stressful social stimuli in dogs. *PLoS ONE*.
10. Sommese, A. et al. (2021/2022). An exploratory analysis of head-tilting in dogs. *Animal
    Cognition*.
