<div class="portada">

<p class="inst">Tecmilenio · Maestría en Inteligencia Artificial</p>

<h1 class="titulo-doc">Asistente inteligente de check-in para Cas'aguacate</h1>

<p class="subt">Aplicación web con chatbot de PLN, clasificador visual y agente híbrido, desplegada con su API REST integrada en Streamlit</p>

<p class="datos"><strong>Proyecto Final</strong><br>
Curso: Desarrollo de aplicaciones con inteligencia artificial (CC.MBIA2602FLE)</p>

<p class="datos"><strong>Autor:</strong> José Pablo Herrera Fernández<br>
<strong>Matrícula:</strong> al07317961</p>

<p class="datos"><strong>Fecha de entrega:</strong> 4 de diciembre de 2026</p>

<p class="datos"><strong>Video de demostración (5:08):</strong> <a href="https://drive.google.com/file/d/1pmVFaW2hfenZY7asG_XtA7g_qLiIjJLa/view">https://drive.google.com/file/d/1pmVFaW2hfenZY7asG_XtA7g_qLiIjJLa/view</a><br>
<strong>Aplicación:</strong> <a href="https://hospedaje-asistente-ia.streamlit.app">https://hospedaje-asistente-ia.streamlit.app</a><br>
<strong>Código:</strong> <a href="https://github.com/jospabloh/chatbot-hospedaje-nltk">https://github.com/jospabloh/chatbot-hospedaje-nltk</a> (rama <code>proyecto-final</code>)<br>
<strong>Cuaderno de ejecución:</strong> <code>proyecto_final/notebooks/Proyecto_Final_Jose_Pablo_Herrera_Fernandez.ipynb</code></p>

<p class="aviso-portada">Demostración académica. No es el canal oficial de Cas'aguacate.</p>

</div>

<div class="pb"></div>

## Resumen

Este documento describe el diseño, la implementación, la evaluación y el despliegue de un asistente de check-in para Cas'aguacate, un hospedaje pequeño en La Asunción de Belén, Heredia, Costa Rica. La solución integra tres componentes de inteligencia artificial: un chatbot de procesamiento de lenguaje natural (PLN) bilingüe que clasifica 15 intenciones, un clasificador visual con EfficientNetB0 que reconoce fotografías de los accesos y un agente híbrido, con una capa reactiva de reglas de seguridad y una capa deliberativa, que decide si responder, pedir una foto, aclarar o escalar a la anfitriona. La interfaz en Streamlit consume por HTTP una API REST en Flask; ambas se publican en Streamlit Community Cloud, con la API dentro del mismo contenedor.

Todas las cifras provienen del cuaderno de ejecución (anexo A). El clasificador de intenciones obtiene una exactitud de 0.818 (español) y 0.773 (inglés), con F1 macro por validación cruzada de 0.704 y 0.700. Sobre 20 preguntas nuevas, el chatbot da una respuesta adecuada en 19 (0.95). El clasificador visual alcanza 0.974 en 39 imágenes de prueba de Wikimedia y 0.841 en 44 recortes reales del hotel. Pasan las 266 pruebas automatizadas y 7 de los 8 casos de la matriz de pruebas de la interfaz en la URL pública; el caso que falló reveló un defecto que corregí y verifiqué en local (sección 10.3).

**Palabras clave:** agente inteligente, chatbot, visión por computadora, Grad-CAM, Flask, Streamlit, despliegue.

## 1. Introducción

Cas'aguacate es un hospedaje de escala pequeña en el que la anfitriona atiende de forma manual, principalmente por WhatsApp, las dudas de los huéspedes durante la llegada: horarios, cómo abrir la cerradura o el portón, cómo ingresar al fraccionamiento, dónde estacionar, tarifas y reglas. Gran parte de esas preguntas se repite y tiene una respuesta definida por el negocio; otras requieren criterio humano, como una llegada fuera de horario, una falla, un reembolso o una urgencia.

El propósito del sistema es automatizar la parte repetible de esa atención sin sustituir a la anfitriona en lo que le corresponde. El criterio de diseño es que el asistente responde solo cuando puede hacerlo con datos reales del negocio y con suficiente confianza, y en cualquier otro caso escala. En un servicio donde un huésped puede estar frente a un portón cerrado por la noche, una respuesta inventada cuesta más que un «voy a avisar a la anfitriona».

El trabajo se desarrolló en tres entregas. El Avance 1 produjo un chatbot basado en reglas con la base de conocimiento del negocio. El Avance 2 incorporó el clasificador de intenciones con aprendizaje automático, el clasificador de imágenes y su integración. El Proyecto Final agrega el agente híbrido, la API REST, la interfaz web, las pruebas, el despliegue y el análisis de calidad. El dominio es turismo y hospitalidad: consultas repetitivas, varios idiomas, demanda a cualquier hora y errores de costo acotado que el escalamiento mitiga. La aplicación es una demostración académica y así lo declara un aviso fijo en la interfaz.

## 2. Descripción del problema

### 2.1 Problema y usuarios

Los huéspedes escriben a cualquier hora, en español o en inglés, con frases cortas, errores de ortografía y, con frecuencia, sin contexto («no me abre»). Esa frase puede referirse a la cerradura, al portón o a la caseta del fraccionamiento, y la respuesta correcta es distinta en cada caso. Una fotografía de lo que no funciona aporta información que el texto no tiene. Los usuarios son tres: el huésped, que necesita una respuesta rápida y correcta; la anfitriona, que necesita recibir solo los casos que requieren su atención; y el dueño, que necesita saber que el asistente no revela datos sensibles ni inventa políticas.

### 2.2 Objetivos y alcance

El objetivo general es construir y desplegar una aplicación web que atienda el check-in integrando un chatbot de PLN, un clasificador visual y un agente que decida cuándo responder y cuándo escalar, con un flujo documentado, pruebas automatizadas y métricas. Los objetivos específicos son: (1) clasificar la intención en español e inglés con un modelo evaluado con matriz de confusión, AUC y F1 macro; (2) reconocer fotografías de los accesos y rechazar las que no son del dominio con una clase «otro» y un umbral; (3) implementar un agente que perciba, decida y actúe, con reglas de seguridad independientes de los modelos; (4) exponer los servicios en una API REST con manejo de errores, validación, registros y métricas, consumida desde Streamlit; (5) desplegar la solución con una URL pública y reunir evidencias; y (6) analizar desempeño, escalabilidad, mantenibilidad y ética.

El alcance cubre una propiedad, dos idiomas, 15 intenciones y seis clases de imagen. Quedan fuera las reservas y pagos, el envío real de avisos a la anfitriona y la consulta de la reserva del huésped en plataformas.

### 2.3 Datos y metodología de evaluación

El corpus de intenciones, elaborado para el proyecto, tiene 711 frases en español y 375 en inglés en 15 intenciones (tarifas, ubicación, cerradura, portón y estacionamiento, acceso al fraccionamiento, servicios, reglas, horarios, llegada tarde, early o late check-out, disponibilidad, reportar un problema, contactar a la anfitriona, saludo y cancelación). La cancelación se agregó en el Proyecto Final con la política real que confirmó el dueño: la reserva directa no es reembolsable ni cancelable salvo causa mayor, que revisa la anfitriona, y en plataformas depende de la tarifa elegida.

Para visión hay dos fuentes: imágenes públicas de Wikimedia Commons (256 únicas tras eliminar casi duplicados con un hash perceptual, y 6 fuera de dominio), con créditos en `avance2/datos`, y 33 páginas del folleto del hotel, de las que se extrajeron 44 recortes (25 interiores, 15 de otro tipo, 3 de portón y 1 de cerradura). Los recortes no se publican porque muestran accesos de la propiedad.

Las particiones usan la semilla 42: texto 80/20 estratificado; Wikimedia 70/15/15 estratificado; y en las fotografías reales se deja fuera una toma completa por vez, de modo que una escena nunca esté en entrenamiento y prueba a la vez. Las métricas son exactitud, precisión, exhaustividad, F1 por clase y macro, matriz de confusión, AUC uno contra el resto y precisión promedio (Fawcett, 2006; Saito y Rehmsmeier, 2015); con clases desbalanceadas se prefiere el F1 macro (He y Garcia, 2009). Herramientas: scikit-learn (Pedregosa et al., 2011) y NLTK (Bird et al., 2009); TensorFlow y Keras (Abadi et al., 2016; Chollet, 2015); Flask (Pallets, s. f.); Streamlit (Streamlit, s. f.); pytest. Las versiones están fijadas en `proyecto_final/app/requirements.txt`.

## 3. Arquitectura general

El sistema se organiza en capas con responsabilidades separadas (figura 1). El huésped usa la interfaz Streamlit, que envía por HTTP el texto, la foto opcional y el estado de la conversación a la API Flask. La API valida y entrega el caso al agente, que consulta al chatbot, al clasificador visual y a la base de conocimiento, y devuelve una acción, una respuesta y una traza de decisiones.

<figure>
<img src="../app/docs/arquitectura_final.png" alt="Arquitectura final del sistema" style="max-height:7.6cm">
<figcaption><strong>Figura 1.</strong> Arquitectura final. Interfaz, API, agente y modelos comparten un contenedor en Streamlit Community Cloud. Fuente: <code>app/docs/arquitectura_final.png</code>.</figcaption>
</figure>

**Tabla 1.** Función de cada componente e información que intercambia. Fuente: `app/docs/flujo_coordinacion.md`.

| Componente | Función | Recibe | Entrega |
|---|---|---|---|
| Interfaz Streamlit | Conversación, foto, traza y estado del servicio | Mensajes del huésped | Texto, foto y estado a `/agent` |
| API REST Flask | Validar, autenticar, limitar, registrar y medir | Petición HTTP | Caso validado al agente; JSON con la decisión al cliente |
| Capa reactiva | Reglas de seguridad sin modelos | Texto normalizado | Regla activada (urgencia, dato sensible, persona, política, fuera de alcance) |
| Chatbot NLP | Clasificar la intención | Texto e idioma | Intención (15), confianza, tres mejores |
| Clasificador visual | Reconocer la foto | Imagen 160 x 160 | Clase (6, «otro» si la confianza es menor que 0.60), confianza |
| Capa deliberativa | Combinar evidencias con el estado | Salidas anteriores y estado | Acción, intención final, quién decidió y motivo |
| Base de conocimiento | Respuesta con datos reales | Intención final, texto e idioma | Texto bilingüe sin códigos ni claves |

**Flujo de coordinación.** La integración ocurre en `POST /agent`, el único endpoint que usa los tres componentes. La API valida longitud, formato real de la imagen y estado; el agente ejecuta la capa reactiva y, si ninguna regla aplica, consulta al chatbot y al clasificador; la capa deliberativa combina ambas evidencias con el estado; la base de conocimiento arma la respuesta; y la API devuelve acción, respuesta, traza y estado nuevo, registra un evento y actualiza `/metrics` sin guardar el texto del huésped. El principio de combinación es que la foto aporta lo que el texto no puede decir: si el huésped escribe «no me abre» y manda la foto de un portón, el agente responde como portón. El cuaderno lo muestra con trazas reales (anexo A, caso 3: el texto produce `PEDIR_FOTO` y la foto sola decide «portón»).

Tres decisiones de diseño: **la API no guarda nada del huésped** (el estado viaja en cada petición, lo que elimina una base de datos con datos personales); **los modelos se cargan una vez y se comparten** (si el backbone no carga, la API arranca igual y `/health` lo informa); y **la base de conocimiento es única** y no contiene códigos de acceso, claves de Wi-Fi ni números de propiedad, que el huésped recibe en su mensaje de bienvenida.

## 4. Módulo de NLP

### 4.1 Preprocesamiento y modelo

El texto se normaliza (minúsculas, sin acentos salvo la «ñ», sin signos y sin letras repetidas), se tokeniza con NLTK, se eliminan stopwords conservando palabras que portan intención («no», «cuánto», «dónde», «antes», «tarde») y se aplica stemming Snowball (Porter, 2001). El idioma se detecta con marcadores léxicos y se desempata con el turno anterior. La representación combina TF-IDF de palabras (1 y 2) y de caracteres (2 a 5), robusta a errores de ortografía; el clasificador es una SVM lineal (C = 0.5) calibrada con validación cruzada de 5 particiones (Platt, 1999), un modelo por idioma. Si la probabilidad ganadora es menor que 0.40, el chatbot no confía en su respuesta. Los hiperparámetros vienen del Avance 2, cuya ablación mostró que los n-gramas de caracteres son el cambio que más mejora (F1 macro de 0.633 a 0.723) y que la SVM supera a Naive Bayes (0.706 contra 0.660). El modelo de tono (F1 macro 0.603 y 0.557) es débil y no se despliega: el tono lo detecta un léxico reactivo.

### 4.2 Métricas de clasificación

El cuaderno reentrena ambos modelos con la misma receta y obtiene exactamente las cifras guardadas junto a los artefactos que usa la API (las siete métricas por idioma coinciden; anexo A).

**Tabla 2.** Métricas de clasificación de intenciones (partición de prueba). Fuente: cuaderno, sección 1; `app/artefactos/metricas_texto.json`; `app/evidencias/metricas_evaluacion_texto.json`.

| Idioma | Frases | Prueba | Exactitud | F1 macro | F1 macro CV (5) | AUC OvR macro | Precisión prom. macro | Cobertura (0.40) | Exactitud cubierta |
|---|---|---|---|---|---|---|---|---|---|
| Español | 711 | 143 | 0.818 | 0.792 | 0.704 ± 0.041 | 0.963 | 0.829 | 0.804 | 0.887 |
| Inglés | 375 | 75 | 0.773 | 0.777 | 0.700 ± 0.056 | 0.968 | 0.813 | 0.720 | 0.833 |

La cobertura es la proporción de mensajes con confianza de al menos 0.40, y la exactitud cubierta, la exactitud sobre esos mensajes: el sistema renuncia a contestar entre el 20 % y el 28 % de los mensajes de prueba, pero acierta en 0.887 y 0.833 de los que contesta. De las frases fuera de alcance, el 37.5 % (español) y el 100 % (inglés) quedan bajo el umbral; por eso el agente añade reglas explícitas de fuera de alcance.

<figure>
<img src="../app/evidencias/matriz_confusion_es.png" alt="Matriz de confusión del texto en español" style="width:46%">
<img src="../app/evidencias/matriz_confusion_en.png" alt="Matriz de confusión del texto en inglés" style="width:46%">
<figcaption><strong>Figura 2.</strong> Matrices de confusión de intenciones, español (n = 143) e inglés (n = 75). Fuente: <code>app/evidencias/</code> y cuaderno, sección 1.</figcaption>
</figure>

**Análisis de errores.** En español las confusiones más frecuentes son «reglas» como «early o late check-out» (2), «tarifas» como «servicios» (2) y «ubicación» como «acceso al fraccionamiento» (2): temas que comparten vocabulario. La clase más débil es «reglas» (F1 0.250, 6 frases de prueba). En inglés domina «servicios» como «reportar un problema» (exhaustividad 0.2, 5 frases). El AUC por intención es de 0.90 o más salvo «reglas» (0.794) y «ubicación» (0.839) en español. Con 5 a 15 frases de prueba por clase, cada error pesa mucho en el F1.

### 4.3 Métricas del chatbot

Para medir el chatbot como lo vive un huésped definí 20 preguntas nuevas (10 por idioma), que el cuaderno comprueba que no están en el corpus, con la intención esperada y las acciones aceptables según la política: `RESPONDER` en preguntas informativas; `RESPONDER` o `PEDIR_FOTO` en accesos; `RESPONDER_Y_AVISAR` en cancelación; `ESCALAR` al pedir una persona, cambiar la salida o salir del alcance; `ESCALAR_URGENTE` en urgencias. Una respuesta es adecuada si la acción es aceptable y, cuando el agente responde o pide foto, la intención final es la esperada.

**Tabla 3.** Métricas del chatbot sobre 20 preguntas independientes. Fuente: cuaderno, sección 2; `notebooks/salidas/evaluacion_chatbot.csv`.

| Idioma | Preguntas | Adecuadas | Tasa de respuestas adecuadas | Cobertura (confianza ≥ 0.40) | Tasa de escalamiento |
|---|---|---|---|---|---|
| Español | 10 | 10 | 1.00 | 1.00 | 0.30 |
| Inglés | 10 | 9 | 0.90 | 0.80 | 0.20 |
| **Total** | **20** | **19** | **0.95** | **0.90** | **0.25** |

La única respuesta no adecuada fue «Can I bring my dog with me?»: el clasificador acertó la intención («reglas») pero con confianza 0.349, bajo el umbral, y el agente pidió aclarar en lugar de responder. Es un error conservador, coherente con el sesgo por idioma (sección 11). Dos casos muestran que la capa reactiva compensa al clasificador: «Hay olor a gas en la cocina» fue clasificada como «servicios» (0.486), pero la regla de urgencia la escaló al 911; y «Can you recommend a good restaurant nearby?» (0.322) se escaló como fuera de alcance. Son 20 preguntas redactadas por mí, no tráfico real: la cifra es indicativa.

## 5. Módulo de visión por computadora

### 5.1 Diseño y comparación de backbones

El clasificador reconoce seis clases: cerradura, portón, caseta, controles, interior y «otro». Usa un backbone preentrenado en ImageNet (Deng et al., 2009) y congelado, con entrada de 160 x 160 y promedio global, y una cabeza de estandarización y regresión logística (C = 0.1, `class_weight="balanced"`). Si la confianza ganadora es menor que 0.60, la foto se trata como «otro» y se escala. Congelar el backbone evita sobreajustar un conjunto propio muy pequeño, deja un artefacto de unos 90 KB y permite reproducir todo en minutos sin GPU; la contrapartida es que las características no se adaptan al dominio.

Comparé ResNet50 (He et al., 2016), MobileNetV2 (Sandler et al., 2018) y EfficientNetB0 (Tan y Le, 2019) con la misma cabeza y los mismos datos. El criterio, registrado en `vision_meta.json`, fue elegir el más ligero en memoria con exactitud a menos de 0.02 de ResNet50.

**Tabla 4.** Comparación de backbones. Fuente: cuaderno, sección 3 (exactitud, F1 y latencia, recalculadas); memoria pico de `app/artefactos/vision_meta.json`.

| Modelo | Exactitud Wikimedia (n = 39) | F1 macro Wikimedia | Exactitud fotos reales (n = 44) | F1 macro fotos reales | Parámetros | Latencia media CPU | Latencia p95 CPU | Memoria pico |
|---|---|---|---|---|---|---|---|---|
| ResNet50 (referencia) | 0.974 | 0.975 | 0.818 | 0.411 | 23.6 M | 104.5 ms | 120.1 ms | 560 MB |
| MobileNetV2 | 0.897 | 0.898 | 0.795 | 0.442 | 2.3 M | 48.8 ms | 50.8 ms | 517 MB |
| **EfficientNetB0 (despliegue)** | **0.974** | **0.975** | **0.841** | **0.597** | **4.0 M** | **97.6 ms** | **101.8 ms** | **378 MB** |

EfficientNetB0 empata a ResNet50 en Wikimedia, la supera en las fotos reales, tiene casi seis veces menos parámetros y menos memoria pico; MobileNetV2, el más rápido, pierde 7.7 puntos de exactitud. La latencia se midió en el cuaderno, en el mismo proceso, con 20 inferencias de una imagen; la versión anterior del documento citaba la medición del script de entrenamiento en un subproceso aislado (128.1 ms de media para EfficientNetB0), y aquí se reporta la cifra del cuaderno.

### 5.2 Matrices de confusión y fotografías reales

Sobre Wikimedia (n = 39) hubo un solo error: un «controles» clasificado como «cerradura» (exactitud 0.974, F1 macro 0.975). Sobre los 44 recortes reales, con validación dejando una toma fuera, el modelo acierta 24 de 25 interiores y 10 de 15 «otro»; de los tres portones acierta dos y la única cerradura se clasifica bien; no hay ejemplos reales de caseta ni de controles. El conjunto es muy desbalanceado y las clases de exterior tienen de 1 a 3 ejemplos, por lo que el F1 macro (0.597) es la lectura honesta y el 0.841 es indicativo. Además, los recortes vienen de un folleto de marketing, no de fotos tomadas por un huésped frente a la cerradura. Con el modelo desplegado, las 8 fotos de interiores de la galería pública del hotel, que no se usaron para entrenar, se clasifican bien; una foto de un pasillo con la puerta de entrada, que no pertenece a ninguna clase, sale «interior» (0.859), un error que muestra el límite de la clase «otro».

<figure>
<img src="../app/evidencias/matriz_confusion_vision.png" alt="Matrices de confusión del clasificador visual" style="max-height:6.2cm">
<figcaption><strong>Figura 3.</strong> Matrices de confusión de EfficientNetB0: prueba de Wikimedia (izquierda) y recortes reales dejando una toma fuera, con umbral 0.60 (derecha). Fuente: <code>app/evidencias/matriz_confusion_vision.png</code>; recalculadas en el cuaderno, sección 3.</figcaption>
</figure>

### 5.3 Interpretabilidad con Grad-CAM

Grad-CAM (Selvaraju et al., 2017) pondera el último mapa convolucional con el gradiente del puntaje de la clase ganadora; como la cabeza es lineal sobre el promedio global, el puntaje se reconstruye en TensorFlow con sus coeficientes y se deriva con `GradientTape`. El mapa de EfficientNetB0 a 160 x 160 tiene 5 x 5 celdas, por lo que las zonas son amplias. En la recámara y sala («interior», 0.995) la activación se concentra en la cama; en el portón de Wikimedia («portón», 0.995), en las hojas de la reja; y en el árbol del jardín («otro», 0.989), en el tronco, sin objeto de acceso. La cabeza de despliegue se entrena con todas las imágenes, así que la figura ilustra a qué atiende el modelo y no su capacidad de generalizar, que miden las matrices de la figura 3. El cuaderno repite el análisis con imágenes públicas (anexo A).

<figure>
<img src="../app/evidencias/gradcam_efficientnetb0.png" alt="Mapas Grad-CAM" style="max-height:7.2cm">
<figcaption><strong>Figura 4.</strong> Grad-CAM con la cabeza de despliegue: recámara y sala (arriba), árbol del jardín (centro) y portón de Wikimedia (abajo). Fuente: <code>app/evidencias/gradcam_efficientnetb0.png</code>.</figcaption>
</figure>

## 6. Arquitectura del agente inteligente

### 6.1 Percibir, decidir y actuar

El agente sigue el ciclo de percepción, decisión y acción (Russell y Norvig, 2021). El entorno es la conversación; sus sensores son el texto, la foto opcional y el estado; sus actuadores son la respuesta, el aviso a la anfitriona y la traza. Devuelve una de siete acciones: `RESPONDER`, `RESPONDER_Y_AVISAR`, `PEDIR_FOTO`, `ACLARAR`, `ESCALAR`, `ESCALAR_URGENTE` y `PROTEGER_DATOS`.

### 6.2 Arquitectura híbrida

El agente es híbrido, en el sentido de las arquitecturas por capas de Wooldridge (2009). La **capa reactiva** son expresiones regulares sobre el texto normalizado, en ambos idiomas, que se ejecutan antes de cualquier modelo y no dependen de su confianza. Su orden es fijo: urgencias (fuego, humo, gas, emergencia médica, robo), que remiten al 911; datos sensibles (tarjeta, CVV), que se rechazan sin procesar ni registrar; petición de hablar con una persona; política de la anfitriona (early check-in y early o late check-out); y fuera de alcance. También detecta tono molesto, que convierte una respuesta en `RESPONDER_Y_AVISAR`.

La **capa deliberativa** combina la intención y su confianza, la clase de la foto y su confianza, y el estado. Si el texto es ambiguo sobre un acceso y no hay foto, pide una foto, nunca dos veces en el mismo problema; si hay una foto confiable y el texto es ambiguo, decide la foto; si no entendió, aclara una vez y a la segunda escala; las intenciones reservadas a la anfitriona se escalan; un reporte de problema pide foto una vez y luego escala; y las cancelaciones se responden con la política real y se avisa a la anfitriona. Umbrales: texto 0.40, texto ambiguo con foto 0.60, imagen 0.60 y dos aclaraciones fallidas como máximo.

<figure>
<pre class="flujo">Huésped: texto y/o foto + estado  -->  Flask: validar  -- inválido -->  400, 401, 413, 415, 422, 429 (código y mensaje)
        |
CAPA REACTIVA (reglas, sin modelos)          1 urgencia -> ESCALAR_URGENTE   2 dato sensible -> PROTEGER_DATOS
                                             3 pide persona, 4 política, 5 fuera de alcance -> ESCALAR
        | ninguna regla aplica
CAPA DELIBERATIVA: chatbot NLP (intención, confianza) + clasificador visual (clase, confianza) + estado
   foto confiable y texto ambiguo, o acceso .. decide la foto      texto ambiguo de acceso, sin foto .. PEDIR_FOTO
   intención de la anfitriona .............. ESCALAR              reporte de problema ......... PEDIR_FOTO, luego ESCALAR
   no entendió 1 vez ....................... ACLARAR              no entendió 2 veces ......... ESCALAR
        | intención final
Base de conocimiento --> cancelación o tono molesto: RESPONDER_Y_AVISAR; si no: RESPONDER  --> acción + traza + estado</pre>
<figcaption><strong>Figura 5.</strong> Flujo de coordinación del agente en <code>POST /agent</code>. Diagramas completos (flujo y secuencia) en <code>app/docs/flujo_coordinacion.md</code>.</figcaption>
</figure>

### 6.3 Alternativas descartadas y métricas del agente

Descarté el **aprendizaje por refuerzo** porque cada ensayo sería una conversación con un huésped real y no existe historial con el que entrenar una política, y un **sistema multiagente** porque hay un solo decisor, un conjunto cerrado de acciones y un único dueño de la política; ambos quedan como trabajo futuro. Las métricas del agente se cuentan en `/metrics` (acciones, idiomas, avisos) sin el texto del huésped. En los 29 casos de la regresión contra el Avance 2 (`app/evidencias/regresion_avance2.csv`), el agente respondió en 16 (55.2 %), escaló en 11 (37.9 %) y respondió y avisó en 2 (6.9 %); decidieron el texto (12), texto e imagen coincidentes (5), la imagen sola (4), una regla de política (3), texto con tono (3) y fuera de alcance (2). Seis comportamientos cambiaron a propósito frente al Avance 2 (fallas del aire acondicionado que ahora escalan, restaurantes fuera de alcance, late check-out en inglés como política y la foto de un perro rechazada como «otro»). El cuaderno ejecuta diez casos representativos con su traza (anexo A).

## 7. Desarrollo web

La interfaz (`app/ui/streamlit_app.py`) consume la API por HTTP con el mismo cliente tanto si la API está integrada como si es externa. Con `st.session_state` conserva idioma, historial, estado del agente e identificador de sesión. La foto se adjunta con `st.file_uploader` (jpg, jpeg, png, hasta 5 MB) y se limpia tras cada envío. Cada respuesta muestra la acción y un panel con la traza de decisiones. Los errores de la API se convierten en mensajes amables y bilingües (`cliente_api.py`), y la barra lateral indica si el asistente está conectado y si la API es integrada o externa. Las cuatro pestañas (Asistente, Cómo funciona, Estado del servicio y Privacidad y ética) son bilingües; desde el primer mensaje la interfaz dice que el huésped habla con una inteligencia artificial y cómo pedir una persona.

Las pruebas de navegador de la sección 10.3 encontraron un defecto: al adjuntar un archivo dañado con extensión .jpg, la vista previa de Streamlit lanzaba un error de Python. Lo corregí en esta entrega: la vista previa solo se dibuja si la imagen es legible (`imagen_legible` en `cliente_api.py`, con su prueba); si no, aparece un aviso amable y, si el huésped la envía, la API responde 415 y la interfaz muestra «No pude leer esa foto». También corregí la etiqueta del clasificador en el diagrama de la pestaña «Cómo funciona», que decía MobileNetV2 en lugar de EfficientNetB0.

<figure>
<img src="../app/evidencias/captura_ui_inicio.png" alt="Captura de la interfaz publicada" style="max-height:5.2cm">
<figcaption><strong>Figura 6.</strong> Interfaz publicada: aviso de demostración, idioma, cargador de foto, indicador «Conectado al asistente» y pestañas. Fuente: <code>app/evidencias/captura_ui_inicio.png</code>.</figcaption>
</figure>

## 8. API REST

La API (`app/casaguacate/api.py`, entrada `app/servidor.py`) expone cinco endpoints (tabla 5). Las entradas se validan antes de los modelos: texto de hasta 500 caracteres; imágenes jpg, jpeg o png de hasta 5 MB, con lado mínimo de 32 píxeles y a lo más 25 millones de píxeles, verificando el formato real y no solo la extensión. Toda falla regresa como JSON con un código estable, un mensaje en español y el identificador de la petición (encabezado `X-Request-ID`); manejadores de errores evitan que el cliente reciba una traza de Python. Si se define `API_TOKEN`, la API exige `X-API-Token` y lo compara en tiempo constante. El límite de peticiones (60 por minuto) se cuenta por huésped con token válido y, sin él, por la IP de la conexión (`X-Forwarded-For` solo cuenta detrás de un proxy declarado en `TRUSTED_PROXY_HOPS`), porque en el modo integrado todas las peticiones llegan de la misma dirección local. Los registros son JSON y no contienen el texto del huésped.

**Tabla 5.** Endpoints y su verificación en el cuaderno (sección 5, cliente de pruebas de Flask con los modelos reales). Fuente: cuaderno y `proyecto_final/README.md`.

| Endpoint | Método | Descripción | Resultado en el cuaderno |
|---|---|---|---|
| `/health` | GET | Estado, versión, tiempo en línea y modelos | 200, estado «ok», visión `efficientnetb0` |
| `/chat` | POST JSON | `{texto, idioma?}`: intención y respuesta | 200, «tarifas» (4.8 ms) |
| `/image` | POST multipart | Campo `file`: clase y confianza | 200, «interior» 0.999 (105.2 ms) |
| `/agent` | POST JSON o multipart | Texto, estado y foto opcional: acción, traza y estado | 200, `RESPONDER` con los 5 componentes en la traza; urgencia: `ESCALAR_URGENTE` |
| `/metrics` | GET | Conteos, errores y latencia p50 y p95 por ruta | 200, sin errores 5xx |

Los casos de error del cuaderno devolvieron el código esperado: sin token, 401 `token_invalido`; foto inválida, 415 `imagen_corrupta`; foto de más de 5 MB, 413 `archivo_demasiado_grande`; agente sin entrada, 400 `entrada_vacia`; y con un límite de 3 por minuto, la cuarta llamada recibió 429 (`[200, 200, 200, 429]`). Con la API integrada levantada en loopback mediante `start_embedded_api`, el mismo arranque de la aplicación publicada, las llamadas por HTTP real dieron los mismos códigos (incluidos 401 y 415) y latencias, medidas por el cliente, de p50 4.5 ms y p95 4.8 ms en `/chat` (30 peticiones) y p50 103.5 ms y p95 105.3 ms en `/image` (20 peticiones tras una de calentamiento). Para usarla en local: `python servidor.py` desde `proyecto_final/app` y `curl -s localhost:5000/chat -H 'Content-Type: application/json' -d '{"texto": "a que hora es el check-in?"}'`.

## 9. Despliegue en la nube

### 9.1 Proceso y topología

La solución se publica en Streamlit Community Cloud desde GitHub: repositorio `jospabloh/chatbot-hospedaje-nltk`, rama `proyecto-final`, archivo principal `proyecto_final/app/ui/streamlit_app.py`, dependencias en `proyecto_final/app/ui/requirements.txt` y Python 3.12, porque TensorFlow 2.16.2 y NumPy 1.26.4 no tienen ruedas para 3.13. El proceso fue: (1) crear la app desde «Create app» con esos datos; (2) elegir el subdominio `hospedaje-asistente-ia` y Python 3.12; (3) dejar la app pública; (4) no definir `API_URL` en Secrets, de modo que la app arranca la API Flask en un hilo, escuchando solo en `127.0.0.1` con un token aleatorio por proceso; y (5) cada cambio que se integra en la rama se publica solo («Pulling code changes from GitHub», «Updated app!»); tras cada actualización o reinicio verifico la URL, el indicador «Conectado al asistente» y los registros. La leyenda «API REST integrada en la app» de la barra lateral confirma que no hay `API_URL` configurada. La figura 7 reúne las capturas D01 a D05.

<figure>
<img src="../app/evidencias/mosaico_despliegue.png" alt="Capturas de despliegue" style="max-height:7.4cm">
<figcaption><strong>Figura 7.</strong> Capturas de despliegue D01 a D05 (Streamlit Community Cloud, 28 de noviembre de 2026). Originales en <code>app/evidencias/despliegue/</code>.</figcaption>
</figure>

Fuera de Streamlit, la API se sirve con gunicorn con un proceso y cuatro hilos (`gunicorn -w 1 --threads 4 -b 127.0.0.1:5000 servidor:app`), porque el limitador y las métricas viven en memoria.

### 9.2 Decisión de despliegue: API integrada y uso de Cloudflare Tunnel

La instrucción del proyecto menciona GitHub, Streamlit Community Cloud y Cloudflare Tunnel, y los tres se usaron. Durante el desarrollo, el 23 de noviembre, publiqué la API desde mi computadora con un túnel rápido de Cloudflare (Cloudflare, s. f.) y la interfaz la consumió con `API_URL`; la prueba de humo pública pasó 9 de 9 según el README, aunque esa salida no quedó guardada en el repositorio. Para la versión final dejé de usar el túnel por tres razones: su URL es temporal y cambia en cada arranque; depende de que mi equipo esté encendido durante la evaluación; y la alternativa de alojar la API en un contenedor en Hugging Face Spaces exigía una suscripción de pago (el intento devolvió el error 402). En la sesión del 26 de noviembre de 2026 el profesor indicó que basta con la aplicación funcionando en Streamlit, que la API no es obligatoria para esta entrega y que evalúa con el código y la URL pública. Aun así conservé la API: corre en el mismo contenedor, la interfaz la consume por HTTP y conserva rutas, validación, token, límite, registros y métricas.

Lo que se pierde es que un tercero no puede llamar a la API desde fuera; puede ejecutarla en local (sección 8). Para revertir, basta definir `API_URL` y `API_TOKEN` en Secrets para que la misma interfaz use una API externa, servida con gunicorn o expuesta de nuevo con un túnel, y verificarla con `scripts/prueba_humo.py --api <url>`.

### 9.3 Monitoreo

`/health` informa si la API está viva, su versión, su tiempo en línea y qué modelos cargó; un backbone que no cargó es visible sin que la API caiga. `/metrics` da, por ruta, peticiones, errores 4xx y 5xx, latencia (media, p50, p95 y máximo) sobre las últimas 500 muestras y eventos (acciones, idiomas, avisos y límites excedidos); la interfaz lo muestra en «Estado del servicio». Los registros JSON llegan a la consola de Streamlit Community Cloud (D05). Todo vive en memoria y se reinicia con el proceso.

## 10. Resultados

### 10.1 Métricas de clasificación y del chatbot

Las métricas de clasificación están en las tablas 2 (intenciones) y 4 (visión) y las del chatbot en la tabla 3. En resumen: F1 macro por validación cruzada de 0.704 (español) y 0.700 (inglés) y AUC OvR macro de 0.963 y 0.968; tasa de respuestas adecuadas de 0.95 sobre 20 preguntas nuevas, cobertura de 0.90 y escalamiento de 0.25; exactitud visual de 0.974 en Wikimedia y 0.841 en recortes reales (F1 macro 0.597).

### 10.2 Pruebas automatizadas

La suite de pytest tiene 274 pruebas que pasan (`app/evidencias/pruebas_pytest.txt`), organizadas por módulo: reglas (69), agente (45), API (42), interfaz (29), horarios (27), validación (22), modo integrado (14), modelos reales (21) y regresión contra el Avance 2 (5). El cuaderno (sección 6) ejecutó las 266 previas a dos correcciones de seguridad de la revisión de código, cada una con sus pruebas: el límite de peticiones ya no confía en encabezados reenviados que el cliente puede rotar, salvo detrás de un proxy confiable declarado, y las reglas de seguridad se evalúan antes de exigir la visión, así que una urgencia con foto recibe `ESCALAR_URGENTE` aunque el clasificador visual no esté disponible. Las pruebas con modelos reales llevan la marca `modelos` para omitirlas sin TensorFlow. Las pruebas del Avance 1 dan el mismo resultado antes y después de la integración (`pruebas_avance1_antes.txt` y `pruebas_avance1_despues.txt`).

### 10.3 Evidencias de pruebas de la aplicación integrada

La matriz de pruebas se ejecutó con Playwright (Chromium sin interfaz y un perfil temporal nuevo por caso) contra la URL pública el 28 de noviembre de 2026 (`scripts/pruebas_ui_publica.py`). El tiempo incluye abrir la aplicación desde cero y esperar la respuesta. El caso P07 no se puede provocar en la nube sin tocar el despliegue, así que se ejecutó con la misma interfaz en local apuntada a una API inexistente.

**Tabla 6.** Matriz de pruebas de la aplicación integrada. Fuente: `app/evidencias/pruebas_ui_publica.txt` y capturas en `app/evidencias/capturas/`.

| Caso | Entrada | Esperado | Obtenido | Tiempo | Estado |
|---|---|---|---|---|---|
| P01 Texto | «¿A qué hora es el check-in?» | Horario 15:00, acción Respondió | «Check-in desde las 15:00; check-out a las 11:00…», Respondió | 9.8 s | Pasa |
| P02 Foto | Foto de una sala, sin texto | Respuesta sin error con su acción | «Gracias por la foto. Le aviso a Lore…», pasó el caso a la anfitriona | 11.3 s | Pasa |
| P03 Texto + foto | «no puedo abrir esto» + cerradura | Combina ambos y responde | Instrucciones del acceso peatonal y la cerradura | 15.5 s | Pasa |
| P04 Sin entrada | Enter con el campo vacío | No envía nada ni falla | Mensajes antes 1, después 1, sin error | 13.0 s | Pasa |
| P05 Archivo inválido | Archivo dañado «danada.jpg» (manual en Chrome, tras integrar) | Aviso amable | «No pude leer esa foto. Usa una imagen JPG o PNG que no esté dañada.», sin error de Python; límite «Limit 5MB per file» | manual | Pasa |
| P05b Archivo inválido (local, previa) | Igual que P05, antes de integrar la corrección | Aviso amable | El mismo aviso amable | 4.7 s | Pasa |
| P06 Foto ambigua | Foto de un perro | No la etiqueta y escala | «No logro identificar qué muestra la foto. Le aviso a Lore…» | 11.4 s | Pasa |
| P07 Error de API (local) | API inalcanzable | «Sin conexión» y aviso amable | Indicador «Sin conexión» y «No pude conectarme con el asistente…» | 2.5 s | Pasa |
| P08 Acceso desde URL externa | Perfil nuevo, URL pública | HTTP 200 y «Conectado» | HTTP 200, título de la app, «Conectado al asistente» | 9.0 s | Pasa |

En la URL pública pasaron 8 de 8 casos. P05 falló en la primera corrida automática (error de Python `UnidentifiedImageError` en la vista previa) y fue un hallazgo real: se corrigió con una prueba nueva, pasó en local (P05b) y, tras integrar la rama, se repitió en la nube el 28 de noviembre a las 13:15, en Chrome y con un archivo dañado inyectado al campo de carga. El cuaderno verificó además la URL pública por HTTP (200 en la página y «ok» en `/~/+/_stcore/health`).

<figure>
<img src="../app/evidencias/mosaico_pruebas.png" alt="Capturas de las pruebas de la interfaz" style="max-height:8cm">
<figcaption><strong>Figura 8.</strong> Capturas P01 a P08 de la matriz de pruebas (recortadas a la zona de conversación); la de P05 es la de la primera corrida, con el error ya corregido. Originales en <code>app/evidencias/capturas/</code>.</figcaption>
</figure>

### 10.4 Análisis de desempeño, escalabilidad y mantenibilidad

**Desempeño.** La parte de texto es casi instantánea: `/chat` tuvo p50 de 4.5 ms y p95 de 4.8 ms en la API integrada, y el agente resolvió una urgencia en 0.9 ms porque la capa reactiva no consulta modelos. El costo está en la imagen: `/image` tuvo p50 de 103.5 ms y p95 de 105.3 ms, coherente con los 97.6 ms de EfficientNetB0 de la tabla 4. Del lado del huésped, los casos de la tabla 6 tardaron entre 9 y 16 s incluyendo abrir la aplicación desde cero en un perfil nuevo; esa cifra está dominada por la carga de Streamlit y no por la inferencia. El arranque en frío es el momento más lento: TensorFlow se carga hasta la primera foto y, tras inactividad, la aplicación se duerme.

**Escalabilidad.** Con unos 104 ms por foto, un proceso atiende del orden de 9 a 10 imágenes por segundo en serie y cientos de mensajes de texto; es una estimación a partir de las latencias medidas, no una prueba de carga. Como la conversación viaja con la petición, la API puede replicarse sin sesiones pegajosas; lo impiden solo los contadores y el limitador en memoria, que habría que mover a un almacén compartido como Redis. La memoria pico de EfficientNetB0 (378 MB) fija el tamaño mínimo de la máquina; MobileNetV2 bajaría la latencia a 48.8 ms con la pérdida de exactitud ya medida. El tope de 5 MB, el de 25 millones de píxeles y el límite de 60 peticiones por minuto acotan el costo por petición (verificados con 413 y 429 en el cuaderno).

**Mantenibilidad.** El código está en módulos de una responsabilidad (configuración, texto, visión, reglas, agente, conocimiento, validación, métricas y API), con umbrales en un solo archivo y variables de entorno. Las dependencias están fijadas y el cuaderno reproduce exactamente las métricas del texto y las de visión a la cuarta cifra. Las 274 pruebas y la regresión protegen el comportamiento: cuando la matriz de navegador encontró el defecto de P05, la corrección entró con una prueba nueva. Actualizar una tarifa no requiere reentrenar, porque la base de conocimiento tiene una sola fuente.

## 11. Consideraciones éticas

**Privacidad.** El repositorio, las respuestas y los registros no contienen códigos de acceso, claves de Wi-Fi, números de propiedad ni datos de huéspedes; la API no almacena conversaciones y procesa las fotos en memoria; los registros del cuaderno y de D05 muestran solo metadatos técnicos. El tratamiento de datos personales en Costa Rica está regulado por la Ley N.º 8968 (Asamblea Legislativa de la República de Costa Rica, 2011); el diseño sin almacenamiento reduce la superficie de cumplimiento, pero una operación real debería revisarse con ese marco. Por eso los recortes reales del folleto no se publican.

**Seguridad y supervisión humana.** Tarjetas y CVV se rechazan sin procesarse (`PROTEGER_DATOS` en el cuaderno); las urgencias se remiten al 911 aunque el clasificador se equivoque (la fuga de gas clasificada como «servicios» se escaló igual). La interfaz declara que es una inteligencia artificial, ofrece hablar con una persona, muestra la traza de cada decisión y avisa que es una demostración que no envía avisos reales.

**Sesgos identificados y su evidencia.** (1) *Idioma:* el corpus en inglés tiene 375 frases contra 711 en español; la exactitud es menor (0.773 contra 0.818), la cobertura también (0.720 contra 0.804 en la prueba y 0.80 contra 1.00 en las 20 preguntas) y la única respuesta no adecuada de la tabla 3 fue en inglés. Un huésped angloparlante recibe en promedio un servicio peor y más aclaraciones. El corpus lo redactó una sola persona y no cubre otros idiomas. (2) *Pocas fotos reales:* 44 recortes de folleto, sin caseta ni controles; el modelo se apoya en Wikimedia y puede fallar con iluminación nocturna o ángulos cerrados, como mostró el pasillo clasificado como «interior». El umbral y la clase «otro» prefieren escalar a adivinar (P06), pero el riesgo no desaparece. (3) *Automatización:* un huésped puede confiar en una respuesta solo por venir de un asistente; la mitigación es la transparencia y la ruta a una persona. Ningún sesgo se midió con huéspedes reales.

## 12. Conclusiones

El proyecto cumplió su objetivo: una aplicación web pública que atiende el check-in integrando un chatbot bilingüe, un clasificador visual y un agente híbrido, con un flujo documentado, una API con manejo de errores, 274 pruebas que pasan, un cuaderno que reproduce las métricas y evidencias de pruebas y despliegue. Tres aprendizajes resumen el trabajo. En un servicio con consecuencias reales, lo más importante es lo que ocurre cuando el modelo duda: la capa reactiva, el umbral, la clase «otro» y el escalamiento aportan más seguridad que un punto de exactitud. Las métricas deben leerse con su contexto: el 0.841 con fotos reales es honesto solo si se dice que son 44, con 25 interiores. Y las pruebas de punta a punta encuentran lo que las unitarias no ven, como el archivo dañado de P05.

### 12.1 Limitaciones

El aviso a la anfitriona se marca y se registra, pero ningún canal lo entrega. Hay pocas fotos reales y de un dominio distinto al de uso, y un corpus pequeño de un solo autor. No hay conversaciones reales; las métricas salen de frases redactadas. El asistente no consulta la tarifa de la reserva en plataformas. Hay una sola propiedad, métricas en memoria y ninguna prueba de carga. La API no tiene URL pública propia y comparte recursos con la interfaz, sin medición dentro del contenedor.

### 12.2 Plan de mejoras futuras

**Tabla 7.** Plan de mejoras futuras, ordenado por impacto en el riesgo del huésped. El esfuerzo es una estimación del autor.

| # | Mejora | Problema que resuelve | Cómo se sabrá que funcionó | Esfuerzo |
|---|---|---|---|---|
| 1 | Canal real de aviso a la anfitriona (WhatsApp o correo) | El aviso se marca pero no se entrega | Cada aviso llega y se mide el tiempo de respuesta | Medio |
| 2 | Consultar la tarifa de la reserva en la plataforma | Hoy solo se explica que depende de la tarifa | La respuesta indica la condición y la anfitriona la valida | Medio |
| 3 | Fotos tomadas como huésped (de día y de noche) y ajuste fino del backbone | Pocos ejemplos, dominio de folleto, clases sin datos | Exactitud y F1 macro en un conjunto propio de exteriores | Medio |
| 4 | Corpus ampliado con preguntas reales de un piloto, sobre todo en inglés | Corpus pequeño y brecha entre idiomas | F1 macro CV y tasa de respuestas adecuadas iguales en ambos idiomas | Medio |
| 5 | Búsqueda de hiperparámetros con validación cruzada anidada | Valores heredados del Avance 2 | F1 macro CV mayor que 0.704 y 0.700 | Bajo |
| 6 | Prueba de carga y matriz de navegador en cada despliegue | Capacidad estimada; P05 se detectó tarde | p95 y tasa de errores bajo carga conocida; matriz completa en verde | Bajo |
| 7 | Métricas persistentes con alertas y contadores en un almacén compartido | Métricas en memoria y un solo proceso | Métricas que sobreviven a un reinicio y alertas ante 5xx | Medio |
| 8 | Grad-CAM en la interfaz y tarjeta del modelo (Mitchell et al., 2019) | La explicación hoy es solo textual | La anfitriona entiende por qué se clasificó una foto | Medio |
| 9 | Evaluación de sesgos con huéspedes reales por idioma | Sesgos documentados, no medidos en operación | Diferencia entre idiomas bajo un umbral acordado | Medio |
| 10 | API externa estable (contenedor o túnel con nombre) si hay integraciones de terceros | La API no tiene URL pública propia | `prueba_humo.py` pasa contra la URL externa | Medio |

## Referencias

Abadi, M., Barham, P., Chen, J., Chen, Z., Davis, A., Dean, J., Devin, M., Ghemawat, S., Irving, G., Isard, M., Kudlur, M., Levenberg, J., Monga, R., Moore, S., Murray, D. G., Steiner, B., Tucker, P., Vasudevan, V., Warden, P., … Zheng, X. (2016). TensorFlow: A system for large-scale machine learning. En *Proceedings of the 12th USENIX Symposium on Operating Systems Design and Implementation (OSDI 16)* (pp. 265-283). USENIX Association.

Asamblea Legislativa de la República de Costa Rica. (2011). *Ley N.º 8968: Protección de la persona frente al tratamiento de sus datos personales*. La Gaceta N.º 170, 5 de septiembre de 2011.

Bird, S., Klein, E., y Loper, E. (2009). *Natural language processing with Python*. O'Reilly Media.

Chollet, F. (2015). *Keras* [Software]. https://keras.io

Cloudflare. (s. f.). *Cloudflare Tunnel*. https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/

Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., y Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. En *2009 IEEE Conference on Computer Vision and Pattern Recognition* (pp. 248-255). IEEE. https://doi.org/10.1109/CVPR.2009.5206848

Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters, 27*(8), 861-874. https://doi.org/10.1016/j.patrec.2005.10.010

He, H., y Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering, 21*(9), 1263-1284. https://doi.org/10.1109/TKDE.2008.239

He, K., Zhang, X., Ren, S., y Sun, J. (2016). Deep residual learning for image recognition. En *2016 IEEE Conference on Computer Vision and Pattern Recognition* (pp. 770-778). IEEE. https://doi.org/10.1109/CVPR.2016.90

Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., y Gebru, T. (2019). Model cards for model reporting. En *Proceedings of the Conference on Fairness, Accountability, and Transparency* (pp. 220-229). ACM. https://doi.org/10.1145/3287560.3287596

Pallets. (s. f.). *Flask* [Software]. https://flask.palletsprojects.com

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., y Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.

Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. En A. J. Smola, P. Bartlett, B. Schölkopf, y D. Schuurmans (Eds.), *Advances in large margin classifiers* (pp. 61-74). MIT Press.

Porter, M. F. (2001). *Snowball: A language for stemming algorithms*. http://snowball.tartarus.org/texts/introduction.html

Russell, S., y Norvig, P. (2021). *Artificial intelligence: A modern approach* (4.ª ed.). Pearson.

Saito, T., y Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432

Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., y Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. En *2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 4510-4520). IEEE. https://doi.org/10.1109/CVPR.2018.00474

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., y Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. En *2017 IEEE International Conference on Computer Vision* (pp. 618-626). IEEE. https://doi.org/10.1109/ICCV.2017.74

Streamlit. (s. f.). *Streamlit documentation*. https://docs.streamlit.io

Tan, M., y Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. En *Proceedings of the 36th International Conference on Machine Learning* (pp. 6105-6114). PMLR.

Wooldridge, M. (2009). *An introduction to multiagent systems* (2.ª ed.). John Wiley & Sons.

<div class="pb"></div>

## Anexo A. Cuaderno de ejecución

El cuaderno `proyecto_final/notebooks/Proyecto_Final_Jose_Pablo_Herrera_Fernandez.ipynb` (con su exportación `.html`) se ejecutó completo el 28 de noviembre de 2026 en Python 3.9.6, scikit-learn 1.6.1 y TensorFlow 2.16.2, en CPU, y quedó guardado con todas sus salidas. Abre en Google Colab con el botón de su primera celda, que clona el repositorio e instala las dependencias fijadas; en Colab los recortes privados no están disponibles y la sección de visión muestra para ellos las cifras guardadas en `vision_meta.json`, indicándolo. Sus resultados se guardan en `notebooks/salidas/resultados_cuaderno.json`.

**Tabla A1.** Resumen de resultados del cuaderno.

| Sección | Qué se ejecuta | Resultado |
|---|---|---|
| 1. Datos y NLP | Reentrenamiento de los dos clasificadores, reporte por clase, matrices | Exactitud 0.818 y 0.773; F1 macro CV 0.704 y 0.700; las 14 cifras coinciden con los artefactos |
| 2. Chatbot | 20 preguntas nuevas con el agente real | 19 adecuadas (0.95); cobertura 0.90; escalamiento 0.25 |
| 3. Visión | Tres backbones, matriz, Grad-CAM, galería pública | EfficientNetB0: 0.974 Wikimedia, 0.841 recortes; galería: 8 de 8 interiores |
| 4. Agente | Diez casos con traza | Acción esperada en los diez casos (tabla A2) |
| 5. API | Cliente de Flask y API integrada en loopback | 200 en los 5 endpoints; 401, 415, 413, 400 y 429 en los errores; `/chat` p95 4.8 ms, `/image` p95 105.3 ms |
| 6. Pruebas | pytest completo | 266 aprobadas en 17.90 s (274 tras las correcciones de seguridad, sección 10.2) |
| 7. URL pública | GET a la app y a su punto de salud | HTTP 200 y «ok» |

**Tabla A2.** Casos del agente ejecutados en el cuaderno (sección 4).

| Caso | Entrada | Acción | Intención final | Motivo |
|---|---|---|---|---|
| 1 | «¿A qué hora es el check-in?» | `RESPONDER` | horarios | texto |
| 2 | «Is there parking for my car?» | `RESPONDER` | portón y estacionamiento | texto |
| 3 | «no me abre» y luego solo la foto de un portón | `PEDIR_FOTO`, luego `RESPONDER` | cerradura, luego portón | texto ambiguo, luego decide la imagen |
| 4 | «no puedo abrir esto» + foto de cerradura | `RESPONDER` | cerradura | texto e imagen coinciden |
| 5 | Foto de un perro | `ESCALAR` | ninguna | foto bajo el umbral («otro») |
| 6 | «Quiero hablar con una persona» | `ESCALAR` | contactar a la anfitriona | regla: pide humano |
| 7 | «Hay humo en el cuarto» | `ESCALAR_URGENTE` | ninguna | regla: urgencia |
| 8 | «Quiero cancelar mi reserva, ¿me devuelven el dinero?» | `RESPONDER_Y_AVISAR` | cancelación | política de cancelación |
| 9 | Número de tarjeta | `PROTEGER_DATOS` | ninguna | regla: datos sensibles |
| 10 | Dos mensajes sin sentido | `ACLARAR`, luego `ESCALAR` | ninguna confiable | dos fallos seguidos |

<figure>
<img src="../notebooks/salidas/gradcam.png" alt="Grad-CAM del cuaderno" style="max-height:4cm">
<figcaption><strong>Figura A1.</strong> Grad-CAM del cuaderno con imágenes públicas: portón de Wikimedia («portón», 0.995), recámara de la galería («interior», 0.999) y pasillo con puerta («interior», 0.859, error discutido en la sección 5.2). Fuente: <code>notebooks/salidas/gradcam.png</code>.</figcaption>
</figure>
