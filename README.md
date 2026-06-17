# Tradutor de Libras AT1N2

Protótipo funcional que reconhece sinais de Libras em tempo real via câmera
e os converte em áudio usando síntese de voz.

## Pipeline

```
Câmera (browser) → JPEG via WebSocket → Python (MediaPipe + LSTM) → predição → browser → Web Speech API
```

## Estrutura do projeto

```
libras-tradutor/
├── data/
│   ├── raw_videos/            # vídeos do MINDS-Libras (não versionado)
│   ├── landmarks/             # arrays .npy por classe (não versionado)
│   ├── splits/                # train/val/test (não versionado)
│   ├── hand_landmarker.task   # modelo MediaPipe (baixado automaticamente)
│   └── classes.json           # lista de sinais e configurações
├── notebooks/
│   ├── 01_preprocess.ipynb
│   ├── 02_train.ipynb
│   └── 03_evaluate.ipynb
├── model/
│   ├── lstm_model.keras       # modelo treinado (não versionado)
│   ├── label_encoder.pkl      # encoder de classes
│   └── tfjs/                  
├── scripts/
│   ├── extract_landmarks.py   # extrai landmarks dos vídeos
│   ├── convert_to_tfjs.py     # conversão para browser (não utilizado)
│   └── server.py              # servidor WebSocket principal
├── web/
│   ├── index.html
│   ├── app.js
│   └── style.css
├── requirements.txt
└── README.md
```

## Configuração do ambiente

```bash
# 1. crie e ative um ambiente virtual
python -m venv .venv
source .venv/bin/activate      # Linux/Mac
.venv\Scripts\activate         # Windows

# 2. instale as dependências
pip install -r requirements.txt

# 3. registre o kernel no Jupyter (necessário para rodar os notebooks)
pip install ipykernel
python -m ipykernel install --user --name=libras-venv --display-name "Python (libras-venv)"
```

## Execução passo a passo

### Etapa 1 — Extrair landmarks

Coloque todos os vídeos do MINDS-Libras em `data/raw_videos/` (podem ficar
soltos na pasta, sem subpastas). Na primeira execução o script baixa
automaticamente o modelo MediaPipe (~25MB).

```bash
python scripts/extract_landmarks.py
```

### Etapa 2 — Pré-processamento

Abra o VSCode, selecione o kernel **Python (libras-venv)** e execute:

```
notebooks/01_preprocess.ipynb
```

### Etapa 3 — Treinar o modelo

```
notebooks/02_train.ipynb
```

Pode demorar 10 a 30 minutos ou mais de 1 hora dependendo do hardware. O EarlyStopping
para automaticamente quando o modelo parar de melhorar.

### Etapa 4 — Avaliar

```
notebooks/03_evaluate.ipynb
```

Mostra acurácia, matriz de confusão e relatório por classe.

### Etapa 5 - Rodar o protótipo

Abra dois terminais com o `.venv` ativo:

**Terminal 1 - servidor Python (MediaPipe + LSTM):**
```bash
python scripts/server.py
```

**Terminal 2 - servidor web:**
```bash
python -m http.server 8080
```

Acesse no browser:
```
http://localhost:8080/web/
```

## Sinais reconhecidos

| Índice | Sinal      | Prefixo MINDS-Libras |
|--------|------------|----------------------|
| 0      | acontecer  | 01                   |
| 1      | aluno      | 02                   |
| 2      | amarelo    | 03                   |
| 3      | america    | 04                   |
| 4      | aproveitar | 05                   |
| 5      | bala       | 06                   |
| 6      | banco      | 07                   |
| 7      | banheiro   | 08                   |
| 8      | barulho    | 09                   |
| 9      | cinco      | 10                   |
| 10     | conhecer   | 11                   |
| 11     | espelho    | 12                   |
| 12     | esquina    | 13                   |
| 13     | filho      | 14                   |
| 14     | maca       | 15                   |
| 15     | medo       | 16                   |
| 16     | ruim       | 17                   |
| 17     | sapo       | 18                   |
| 18     | vacina     | 19                   |
| 19     | vontade    | 20                   |

## Tecnologias

- **MediaPipe Hands** - extração de 21 landmarks por mão (roda em Python)
- **TensorFlow / Keras** - treinamento e inferência da LSTM
- **WebSocket** - comunicação em tempo real entre browser e Python
- **Web Speech API** - síntese de voz em português
- **MINDS-Libras** - dataset de vídeos de Libras

## Observações

- O servidor Python precisa estar rodando **antes** de abrir o browser
- Se a porta 8765 já estiver em uso, feche todos os terminais e abra um novo
- A predição só é disparada quando o modelo atinge confiança ≥ 80% por
  8 frames consecutivos, evitando falsos positivos

Projeto desenvolvido para a disciplina AT1N2.