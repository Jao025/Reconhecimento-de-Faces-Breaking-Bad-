# Reconhecimento de Faces — Breaking Bad 🧪💎
Este projeto aplica técnicas de Visão Computacional e Aprendizado de Máquina para identificar três personagens da série **Breaking Bad**: **Walter White**, **Jesse Pinkman** e **Saul Goodman**.

O pipeline inclui:
- **YOLO** - detecção/segmentação de faces  
- **Data Augmentation** - expansão da base de dados  
- **FaceNet** - geração de embeddings vetoriais  
- **KNN supervisionado** - classificação das faces  
- **Avaliação** - acurácia e testes em novas imagens  

---

## Tecnologias e Bibliotecas
- **Python 3.7.12**  
- **Keras 2.1.2**  
- **TensorFlow 1.15.0**  
- **NumPy 1.21.6**  
- **scikit-learn 1.0.2 (KNN)**  
- **Ultralytics YOLO**  
- **OpenCV / Matplotlib / Pandas** 


---
# Extração de Faces

Foram selecionadas cerca de 20 imagens de cada personagem (Walter, Jesse e Saul) a partir da internet.  
Essas imagens foram organizadas em pastas separadas, uma para cada personagem.  

É importante destacar que as imagens devem conter **apenas o personagem de interesse**, já que o modelo YOLO detecta **todas as faces visíveis** na cena. Caso apareçam outras pessoas, o reconhecimento pode ser prejudicado, pois o sistema também irá processar rostos que não correspondem ao personagem desejado.

## Extração com a YOLO

Para a detecção de faces foi utilizado o modelo pré-treinado **YOLO8n**, disponível no repositório [YapaLab/yolo-face](https://github.com/YapaLab/yolo-face?tab=readme-ov-file).  
Esse modelo pode ser substituído por versões mais atuais, como o **YOLO12**, que oferecem maior capacidade de processamento e resultados potencialmente melhores.

### Entrada:

<img src="Input\breaking-bad.jpg" alt="Saída" width="600"/>

```py
caminho = r""
img_original = cv2.imread(caminho)

resultados = face_model.predict(img_original, conf=0.50, imgsz=1200)

for info in resultados:
    parametros = info.boxes
    for box in parametros:
        x1, y1, x2, y2 = box.xyxy[0]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        h, w = y2 - y1, x2 - x1
        cvzone.cornerRect(img_original, [x1, y1, w, h], l=2, rt=2)

```
Saida:

<img src="output\Face_walter_jesse_seg.jpeg" alt="Saída" width="600"/>

É realizado isso para todas as imagens de cada pasta, e salvaremos apenas as faces.


## Data Augmentation

Como temos poucas imagens de cada personagem, é necessário aumentar a base de dados para reduzir o risco de overfitting do modelo. Para isso, utilizamos o TensorFlow para gerar, a partir de cada imagem original, mais três imagens modificadas, ampliando assim a diversidade do conjunto de dados.

```python
import os
from os import listdir
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img, array_to_img
import shutil

pasta_faces = r'Fotos\Faces'
principal = os.listdir(path=r'Fotos\Faces')

# Gerador
datagen = ImageDataGenerator(
    rotation_range=30,       # rotação até 30°
    width_shift_range=0.1,   # deslocamento horizontal
    height_shift_range=0.1,  # deslocamento vertical        
    horizontal_flip=True    # flip horizontal     
)
for pastas in principal: 
    if pastas != 'Faces':
        input_dir = os.path.join(pasta_faces, pastas) 
        output_dir = os.path.join(pasta_faces, pastas) 
       
        for filename in os.listdir(input_dir):
            filepath = os.path.join(input_dir, filename)
            

            img = load_img(filepath)  
            x = img_to_array(img)  
            x = x.reshape((1,) + x.shape)  

            # Gerar 3 imagens por arquivo
            i = 0
            for batch in datagen.flow(x, batch_size=1,
                                        save_to_dir=output_dir,
                                        save_prefix="aug",
                                        save_format="jpg"):
                i += 1
                if i > 3:
                    break

```

Com isso se tinhamos 20 imagens do Jesse pinkman, agora temos 80.


## Processamento de Imagem

O código realiza o carregamento e organização de imagens faciais a partir de diretórios estruturados por classes (pasta = rótulo).  

###  Funções principais

- **`load_face(filename)`**  
  - Abre uma imagem pelo caminho informado.  
  - Converte para RGB.  
  - Retorna a imagem como um array NumPy.  

- **`load_faces(diretorio_mae)`**  
  - Percorre todas as imagens dentro de um diretório.  
  - Carrega cada face com `load_face`.  
  - Ignora arquivos inválidos, exibindo mensagens de erro.  
  - Retorna uma lista de arrays de faces.  

- **`load_fotos(diretorio_mae)`**  
  - Percorre os subdiretórios do diretório raiz.  
  - Cada subdiretório representa uma **classe (rótulo)**.  
  - Carrega todas as faces da pasta com `load_faces`.  
  - Associa o nome do subdiretório como label para cada face.  
  - Retorna os arrays `x` (imagens) e `y` (rótulos).  

### Uso

```python
diretoria_raiz = "Fotos\\Faces'"

trainX, trainY = load_fotos(diretorio_mae=diretoria_raiz)
```
- **trainX** → contém as imagens em formato de array  
- **trainY** → contém os rótulos correspondentes a cada imagem  

# Facenet


Modelo utilizado para **extração de embeddings faciais**, ou seja, transformar uma imagem de rosto em um vetor numérico que representa suas características.  
O modelo utilizado já está **pré-treinado**.

###  Uso

```python
from keras.models import load_model

model = load_model("facenet_keras.h5")

```

## Geração de Embeddings

Depois de carregar o modelo **FaceNet**, cada imagem de rosto é transformada em um **vetor de números** (*embedding*). Cada vetor tem 128 posições que resumem as características únicas de cada face.

O processo:  
- Primeiro, a imagem é **normalizada** (média e desvio padrão dos pixels).  
- Em seguida, é ajustada para o formato de entrada esperado pelo modelo.  
- O FaceNet gera então um **vetor** que representa a face em um espaço de características.  


### Resultado
- **Embeddings (newtrainx):** matriz contendo a representação vetorial de cada face.  
- **DataFrame :** versão tabular dos embeddings, facilitando análise, visualização e armazenamento.Ainda adionamos uma colunar chamada taget que indica a quem pertence aquela face.


|    | 0       | 1       | 2       | ... | 126     | 127     | target |
|----|---------|---------|---------|-----|---------|---------|--------|
| 0  | 0.5680  | 0.8084  | -1.1212 | ... | -1.3117 | -2.2988 | Jesse  |
| 1  | 1.3135  | 0.4323  | -1.2983 | ... | -0.6762 | -1.8885 | Jesse  |
| 2  | 0.4827  | 0.7189  | -0.9836 | ... | -0.4769 | -1.9885 | Jesse  |
| 3  | 1.4027  | 1.3220  | -0.6575 | ... | -0.8876 | -1.7581 | Jesse  |
| 4  | 0.5711  | 0.3441  | 0.0054  | ... | -1.0926 | -2.4117 | Jesse  |
| …  | …       | …       | …       | …   | …       | …       | …      |
| 249| -0.6158 | -1.5055 | -0.4162 | ... | -1.4339 | -0.9348 | Walter |
| 250| 0.1210  | -1.4343 | -0.3549 | ... | -0.2528 | -1.3805 | Walter |
| 251| -1.3281 | -2.0067 | 0.9126  | ... | -0.7902 | -0.1787 | Walter |
| 252| -0.5358 | -0.6634 | 0.0950  | ... | -0.7936 | -0.5387 | Walter |
| 253| -0.2144 | -2.0269 | 0.4513  | ... | -1.2315 | -0.2438 | Walter |

## Treinamento com KNN

Após gerar os **embeddings faciais**, utilizamos o algoritmo **KNN (K-Nearest Neighbors)** para classificação.

###  Passos principais
- **Embaralhamento dos dados** → uso de `shuffle` para misturar `trainX` (embeddings) e `trainY` (labels).  
- **Codificação dos rótulos** → transformação das classes de texto em valores discretos com `LabelEncoder()`.  
- **Validação cruzada (Cross-Validation)** → aplicação de `StratifiedKFold` com 5 divisões para avaliar o desempenho do modelo.  

###  Resultado
```python
from sklearn.model_selection import cross_val_score, StratifiedKFold

cv = StratifiedKFold(n_splits=5) #cross_validation
scores = cross_val_score(knn, trainx, trainy, cv=cv)
print("Acurácia média:", scores.mean()
```
- **Acurácia média obtida:** `0.9842` (aprox. **98,4%**) 

## Matriz de confusão
<img src="Matriz.png" alt="Saída" width="600"/>

## Treinando o KNN

Após a etapa de cross-validation, realizamos o treinamento do classificador KNN.

```python
knn_final = KNeighborsClassifier(n_neighbors=5)
knn_final.fit(trainx, trainy)  
```

# Previsão Final do Projeto

Nesta etapa, integramos **YOLO**, **FaceNet** e **KNN** para realizar a previsão de quem é a pessoa na imagem.

## Passo a passo:
1. **Carregar imagem de entrada**
   - A imagem é lida via `cv2.imread`.

2. **Detecção de faces com YOLO**
   - O modelo YOLO detecta as regiões faciais na imagem.
   - São extraídas as coordenadas `(x1, y1, x2, y2)` de cada face.

3. **Pré-processamento da face**
   - A região é recortada (ROI).
   - Redimensionada para **160x160** pixels.
   - Normalizada (`float32` e dividido por 255).

4. **Geração do embedding**
   - A face processada é passada para o **FaceNet**, que gera o vetor de características (embedding).

5. **Classificação com KNN**
   - O embedding é passado para o modelo **KNN** previamente treinado.
   - É feita a previsão da classe e da probabilidade associada.

6. **Exibição do resultado**
   - Se a probabilidade for **≥ 90%**, a face é destacada com um retângulo verde.
   - O nome da pessoa (classe prevista) e a probabilidade são mostrados na imagem.
   - O resultado é salvo e exibido.

###  Saída esperada
- Exemplo: 
    - Ex1:

    <img src="output\Face_walter_jesse.jpeg" alt="Saída" width="600"/>

    - Ex2:
    
    <img src="output\Face_walter_jesse_saul.jpeg" alt="Saída" width="600"/>





