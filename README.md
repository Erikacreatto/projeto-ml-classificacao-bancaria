# 🏦 Predição de Contratação de Depósito Bancário

> Classificação binária com **sete algoritmos** de Aprendizagem de Máquina para prever se um cliente vai contratar um depósito a prazo em uma campanha de telemarketing bancário, acompanhada de dashboard interativo em **Streamlit**.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)

---

## 📑 Sumário

1. [Sobre o projeto](#-sobre-o-projeto)
2. [Os dados](#-os-dados)
3. [Fluxo do projeto](#-fluxo-do-projeto)
4. [Estrutura do repositório](#-estrutura-do-repositório)
5. [Como executar](#-como-executar)
6. [Dashboard](#-dashboard)
7. [Modelos e métricas](#-modelos-e-métricas)
8. [Decisões técnicas](#-decisões-técnicas)
9. [Tecnologias](#-tecnologias)
10. [Autoria e créditos](#-autoria-e-créditos)

---

## 🎯 Sobre o projeto

Uma campanha de telemarketing consome tempo e recursos operacionais a cada ligação realizada. O objetivo deste trabalho é **treinar modelos que estimem a probabilidade de um cliente contratar o depósito a prazo**, permitindo que a equipe comercial priorize contatos com maior propensão de conversão.

A pergunta central do problema é:

> Dado o perfil do cliente e o histórico da campanha, este cliente vai contratar o depósito? (`sim` ou `não`)

Como apenas cerca de **11,24%** dos clientes contratam o produto, a base apresenta **desbalanceamento de classes**. Por isso, a acurácia isolada não é suficiente para avaliar o desempenho, e a análise combina **Precisão, Recall, F1-Score e ROC-AUC**.

---

## 📊 Os dados

| Item | Detalhe |
|---|---|
| Origem | *Predicting Bank Telemarketing* (Kaggle) |
| Amostra utilizada | **10.000 registros** (`amostra_treino_10000.csv`) |
| Variável alvo | `y`: `yes` (contratou) ou `no` (não contratou) |
| Distribuição do alvo | 8.876 não · 1.124 sim (**11,24%**) |
| Variáveis originais | 20 atributos (demográficos, de contato, de campanha e indicadores econômicos) |

### Variáveis removidas e justificativa

| Variável | Motivo da remoção |
|---|---|
| `id` | Apenas identificador único, sem poder preditivo |
| `duration` | A duração da ligação só é conhecida **após** o encerramento da chamada. Mantê-la causaria *vazamento de dados* (*data leakage*) e métricas irreais |
| `emp.var.rate` e `euribor3m` | Multicolinearidade severa (correlação de `0,97` entre elas). Foi mantida a variável `nr.employed`, que sintetiza o mesmo cenário macroeconômico |

---

## 🔄 Fluxo do projeto

```mermaid
flowchart LR
    A[📂 Dados brutos<br/>10.000 linhas] --> B[🧹 Limpeza<br/>remove id e duration]
    B --> C[🛠️ Engenharia de variáveis<br/>contatado_antes, pdays]
    C --> D[🔢 One-Hot Encoding<br/>49 variáveis]
    D --> E[✂️ Divisão 70/30<br/>estratificada]
    E --> F[📏 Padronização<br/>StandardScaler]
    F --> G[🤖 Sete modelos]
    G --> H[📈 Métricas e matriz<br/>de confusão]
    H --> I[🖥️ Dashboard Streamlit]
```

---
##  Estrutura do Repositório
```text
    projeto-ml-classificacao-bancaria/
│
├── 📁 app/
│   └── dashboard.py                  # Dashboard interativo em Streamlit
│
├── 📁 data/
│   └── amostra_treino_10000.csv      # Amostra estratificada de 10.000 registros
│
├── 📁 notebooks/
│   └── 01_eda.ipynb                  # EDA, pré-processamento, modelos e experimentos
│
├── 📁 relatorio/
│   └── Relatorio_Classificacao_Bancaria_Grupo03.pdf
│
├── 📁 .streamlit/
│   └── config.toml                   # Tema visual do Streamlit
│
├── .gitignore                        # Arquivos ignorados pelo Git (ex.: .venv/)
├── requirements.txt                  # Dependências do projeto
└── README.md                         # Documentação principal
```
---
##  Como Executar
Pré-requisitos: Python 3.10+ e Git.
```text
# 1. Criar o ambiente virtual
python -m venv .venv

# 2. Ativar o ambiente virtual
.\.venv\Scripts\Activate.ps1

# 3. Instalar as dependências
python -m pip install -r requirements.txt

# 4. Rodar o dashboard
python -m streamlit run app/dashboard.py
```
Após o passo 4, o navegador abrirá em http://localhost:8501.

Para reproduzir o notebook: 
Abra notebooks/01_eda.ipynb no VS Code ou Jupyter.

Selecione o kernel do ambiente .venv.

Execute todas as células de cima para baixo (Run All).

---
##  🖥️ Dashboard
O dashboard possui quatro páginas na barra lateral:
```text
flowchart TD
    M[🖥️ Dashboard] --> V[📊 Visão geral]
    M --> C[⚖️ Comparação]
    M --> P[🧩 Matriz de confusão]
    M --> S[🎯 Simulador]
    V --> V1[Distribuição do alvo<br/>e principais padrões]
    C --> C1[Tabela de métricas<br/>F1 por modelo<br/>escolha do k no KNN]
    P --> P1[Matriz de confusão<br/>de cada modelo]
    S --> S1[Probabilidade de contratação<br/>para um cliente informado]
```
---
## 🧠 Modelos e métricas

### Resultados comparativos no conjunto de teste

> 💡 Um classificador ingênuo que sempre prevê "não" atinge **88,8%** de acurácia. Por isso, **F1-Score**, **Recall** e **ROC-AUC** são os indicadores principais de comparação.

| Modelo | Configuração | Padronização | Acurácia | Precisão | Recall | F1-Score | ROC-AUC |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **SVM Linear** | `LinearSVC` | ✅ | 0,901 | 0,704 | 0,205 | 0,317 | **0,785** |
| **Regressão Logística** | *Baseline* | ✅ | **0,902** | 0,706 | 0,214 | 0,328 | 0,782 |
| **Random Forest** | `n_estimators = 200` | ❌ | 0,894 | 0,570 | 0,240 | 0,338 | 0,766 |
| **Árvore de Decisão** | `max_depth = 5` | ❌ | 0,900 | 0,721 | 0,184 | 0,293 | 0,761 |
| **Naive Bayes** | `GaussianNB` | ❌ | 0,878 | 0,448 | **0,368** | **0,404** | 0,738 |
| **SVM RBF** | `kernel = rbf` | ✅ | 0,901 | **0,738** | 0,184 | 0,295 | 0,726 |
| **KNN** | `k = 13` | ✅ | **0,902** | 0,681 | 0,240 | 0,355 | 0,712 |

---
### Métricas utilizadas

| Métrica | Pergunta que responde |
|---|---|
| **Acurácia** | Qual a fração de previsões certas no total? |
| **Precisão** | Dos clientes indicados, quantos realmente contrataram? |
| **Recall** | Dos clientes que contrataram, quantos o modelo encontrou? |
| **F1-Score** | Qual o equilíbrio harmônico entre precisão e recall? |
| **ROC-AUC** | Qual a capacidade de separar as duas classes, independente do limiar? |

---
### 🔬 Análise complementar de sensibilidade (KNN: `k = 5` vs. `k = 13`)

Para validar o equilíbrio entre viés e variância no algoritmo baseado em distância, foi conduzido um experimento adicional no notebook `01_eda.ipynb`:

| Vizinhos (`k`) | Acurácia | Precisão | Recall | F1-Score | ROC-AUC |
|:---:|:---:|:---:|:---:|:---:|:---:|
| `k = 5` | 0,892 | 0,541 | 0,237 | 0,330 | 0,689 |
| `k = 13` | **0,902** | **0,681** | **0,240** | **0,355** | **0,712** |

O aumento para `k = 13` suaviza a fronteira de decisão na base desbalanceada, elevando a **Precisão em +14 pontos percentuais** e melhorando o **F1-Score** e a **ROC-AUC**.

---
## 🧭 Decisões técnicas

| Decisão | Motivo |
|---|---|
| Remover `duration` | Só é conhecida após o término da ligação; mantê-la invalidaria o uso preditivo em produção |
| Criar `contatado_antes` | O código `999` em `pdays` indica cliente nunca contatado anteriormente; a variável binária explicita esse sinal |
| Divisão estratificada (70/30) | Preserva a proporção original de contratações (`11,24%`) nos conjuntos de treino e teste |
| Padronização seletiva | Aplicada apenas aos modelos sensíveis à escala (KNN, SVM e Regressão Logística); Árvores e Naive Bayes operam nos dados originais |
| Ajustar o `StandardScaler` apenas no treino | Evita vazamento estatístico de informações do conjunto de teste durante o pré-processamento |

---
## 🛠️ Tecnologias

| Ferramenta | Uso |
|---|---|
| **Python 3.10+** | Linguagem principal |
| **pandas** e **NumPy** | Manipulação e transformação de dados |
| **scikit-learn** | Modelagem, pipelines, métricas e validação |
| **matplotlib** e **seaborn** | Visualizações estatísticas |
| **Streamlit** | Aplicação e dashboard interativo |
| **Jupyter** | Ambiente de análise exploratória e experimentação |
| **Git** e **GitHub** | Versionamento do código |

---
## 👥 Autoria
Projeto acadêmico desenvolvido pelo **Grupo 03** na disciplina de *Aprendizagem de Máquina* do Curso **Desenvolvimento de Software Multiplataforma (FATEC Indaiatuba)**.
