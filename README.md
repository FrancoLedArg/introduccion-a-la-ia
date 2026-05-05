# Introducción a la IA

Proyecto para la asignatura **Introducción a la IA**.

## Entorno

El código está pensado para **ejecutarse en Google Colab** (por ejemplo, cámara del navegador y utilidades de visualización propias de Colab).

## Alcance del proyecto

- **Flujo principal:** una **sola captura** por ejecución: se obtiene la imagen desde la cámara, se procesa y se muestra el resultado. Así se evita depender de un tiempo real continuo, poco estable en Colab.
- **Detección de rostro:** se parte del enfoque de la cátedra con **cascadas Haar** de OpenCV para localizar la cara (y, si aplica, regiones del rostro).
- **Efecto creativo:** sobre la región detectada (o una composición con el resto de la imagen) se aplica un **modelo preentrenado** de **Magenta** vía **TensorFlow Hub**: transferencia de estilo arbitraria (*arbitrary image stylization*). Permite combinar la foto (contenido) con una **imagen de referencia de estilo** (por ejemplo un dibujo o garabato) para obtener un resultado pictórico sobre la cara detectada.
- **Entrenamiento:** en esta versión del trabajo **no hay entrenamiento propio**; solo **inferencia** con el modelo ya entrenado, integrado en el mismo pipeline en Colab.

## Modelo (Magenta / TensorFlow Hub)

- Tutorial oficial: [Fast style transfer for arbitrary styles](https://www.tensorflow.org/hub/tutorials/tf2_arbitrary_image_stylization)
- Entrada en Hub: [arbitrary-image-stylization-v1-256](https://tfhub.dev/google/magenta/arbitrary-image-stylization-v1-256/2)

## Imágenes de referencia de estilo (`assets/`)

En la carpeta **`assets/`** del repositorio hay **cuatro imágenes de prueba** pensadas como **galería de estilos** para Magenta: en cada ejecución se puede usar una de ellas como imagen de estilo (en lugar de depender de una sola referencia fija). Subís o clonás el repo en Colab y apuntás el código a los archivos dentro de `assets/` según la que quieran mostrar o elegir en el notebook.

Flujo recomendado en Colab: [`colab.ipynb`](colab.ipynb) + `pip install -r requirements.txt` + `%cd` al repo + `run_pipeline(style_index)` (el índice sigue la lista ordenada de `assets/`: jpg, jpeg, png, webp).

Este README resume el concepto acordado para el repo; los detalles de implementación viven en el código y en el notebook de Colab.
