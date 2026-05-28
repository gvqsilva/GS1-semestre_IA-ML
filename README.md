# 🛰️ SPACE CONNECT — SatAlert

> **Sistema de Previsão de Risco de Desastres Climáticos via Dados Orbitais**  
> Global Solution FIAP · Machine Learning & Inteligência Artificial

---

## 📑 Índice

- [📡 Sobre o Projeto](#-sobre-o-projeto)
- [🎯 Problema](#-problema)
- [🗂️ Estrutura do Projeto](#️-estrutura-do-projeto)
- [📚 Técnicas Utilizadas](#-técnicas-utilizadas-conteúdo-programático)
- [🛸 Dataset](#-dataset)
- [⚙️ Pipeline Completo](#️-pipeline-completo)
- [📊 Avaliação dos Modelos](#-avaliação-dos-modelos)
- [🚀 Como Executar](#-como-executar)
- [🌍 Alinhamento ODS e SPACE CONNECT](#-alinhamento-ods-e-space-connect)
- [📦 Dependências](#-dependências)
- [📚 Referências](#-referências)
- [👥 Equipe](#-equipe)

---

## 📡 Sobre o Projeto

O **SatAlert** é um sistema de classificação inteligente que simula a ingestão de telemetria de satélites de observação terrestre (como os da constelação **Sentinel/ESA** e **Landsat/NASA**) e classifica regiões geográficas em **4 níveis de risco climático**, permitindo alertas precoces para enchentes, secas, ondas de calor e incêndios.

O projeto está alinhado ao tema **SPACE CONNECT** da FIAP — que propõe o uso de tecnologia espacial para resolver problemas reais na Terra — e ao **ODS 13 da ONU: Ação contra a Mudança Global do Clima**.

---

## 🎯 Problema

Desastres climáticos causam bilhões em prejuízos e milhares de mortes anualmente. A identificação **precoce** de zonas de risco é um desafio crítico de engenharia de dados e IA. Satélites coletam continuamente dados atmosféricos e ambientais que, quando processados por modelos de ML, podem antecipar eventos extremos com alta precisão.

### Níveis de Risco Classificados

| Classe | Nível | Ação Recomendada |
|:------:|-------|-----------------|
| `0` | 🟢 Sem Risco | Condições normais, monitoramento padrão |
| `1` | 🔵 Risco Baixo | Monitoramento preventivo ativado |
| `2` | 🟡 Risco Médio | Alerta ativo, preparação civil |
| `3` | 🔴 Risco Alto | Evacuação e resposta emergencial |

---

## 🗂️ Estrutura do Projeto

```
📦 space-connect-satalert/
├── 📓 SPACE_CONNECT_Global_Solution.ipynb   ← Notebook principal (Google Colab)
├── 📄 README.md                              ← Este arquivo
```

---

## 📚 Técnicas Utilizadas (Conteúdo Programático)

| Técnica | Aplicação no Projeto |
|---------|---------------------|
| **Rede Neural MLP** + Normalização ZScore | Modelo principal de classificação de risco |
| **XGBoost** para Classificação | Modelo comparativo de alto desempenho |
| **KMeans** (Clustering) | Análise exploratória — valida separabilidade dos dados |
| **Feature Importance** | Identifica variáveis mais influentes no risco |
| **AutoML** com PyCaret | Comparação automática de múltiplos algoritmos |

---

## 🛸 Dataset

### Origem: Criado de Forma Sintética ✅

O dataset foi **criado de forma sintética** usando `numpy` com distribuições estatísticas fisicamente coerentes com dados reais de sensoriamento remoto orbital.

#### Por que sintético?

Dados orbitais reais da ESA (Copernicus/Sentinel) e da NASA (Earthdata/MODIS) exigem:
- Autenticação e credenciais de acesso às APIs
- Download de grandes volumes de imagens raster (GB por cena)
- Pré-processamento geoespacial especializado (reprojeção, recorte, correção atmosférica)

Para este protótipo acadêmico, optamos pela geração sintética pois:

| Critério | Dataset Sintético | Dataset Real |
|----------|:-----------------:|:------------:|
| Acessibilidade imediata | ✅ | ❌ (requer API key) |
| Reprodutibilidade total | ✅ | ⚠️ (depende de versão) |
| Controle do balanceamento | ✅ | ❌ (classes naturalmente desbalanceadas) |
| Volume configurável | ✅ | ❌ (fixo por região/data) |
| Coerência física | ✅ (distribuições baseadas em literatura) | ✅ |

> 💡 Em produção, as 10 features brutas podem ser extraídas diretamente das APIs **Copernicus Open Access Hub** (ESA) e **NASA Earthdata**, substituindo o gerador sintético sem alterar o restante do pipeline.

### Como o Dataset foi Gerado

O label `nivel_risco` é calculado a partir de um **score de risco acumulado** baseado em regras físicas atmosféricas:

```python
score_risco = (
    calor_extremo          # temp > 35°C contribui até 30 pts
  + anomalia_positiva      # desvio histórico contribui até 25 pts
  + chuva_intensa          # precipitação > 300mm contribui até 25 pts
  + seca_extrema           # umidade baixa contribui até 15 pts
  + ventos_fortes          # vento > 50km/h contribui até 20 pts
  + queda_de_pressao       # pressão < 1013hPa contribui até 15 pts
  + ruido_aleatorio        # variação natural (0–5 pts)
)
# Score → classe: [0-12] Sem Risco | [12-25] Baixo | [25-42] Médio | [42+] Alto
```

### Features do Dataset

| Feature | Tipo | Descrição | Unidade | Distribuição |
|---------|------|-----------|---------|-------------|
| `temp_superficial` | Bruta | Temperatura média da superfície terrestre | °C | Normal(25, 10) |
| `umidade_relativa` | Bruta | Umidade relativa estimada por microondas | % | Beta(5, 3) × 100 |
| `precipitacao_mm` | Bruta | Precipitação estimada nas últimas 72h | mm | Exponencial(20) |
| `ndvi` | Bruta | Índice de Vegetação por Diferença Normalizada | [-1, 1] | Normal(0.4, 0.25) |
| `anomalia_termica` | Bruta | Desvio da temperatura em relação à média histórica | °C | Normal(0, 3) |
| `vento_velocidade` | Bruta | Velocidade média do vento | km/h | Weibull(2) × 30 |
| `pressao_atmosferica` | Bruta | Pressão atmosférica ao nível do mar | hPa | Normal(1013, 15) |
| `cobertura_nuvem` | Bruta | Percentual de cobertura de nuvens | % | Beta(2, 2) × 100 |
| `solo_umidade` | Bruta | Umidade do solo estimada via sensor SAR | % | Beta(3, 3) × 100 |
| `radiacao_solar` | Bruta | Irradiância solar média | W/m² | Normal(500, 150) |
| `stress_hidrico` | ⚙️ Derivada | Índice de seca ou enchente | adim. | Calculada |
| `risco_incendio` | ⚙️ Derivada | Índice de risco de incêndio (similar ao FFWI) | adim. | Calculada |
| `instabilidade_atm` | ⚙️ Derivada | Índice de instabilidade atmosférica | adim. | Calculada |

> ⚙️ Features criadas por engenharia de features no pré-processamento

**Resumo:**
- **Total de amostras:** 5.000
- **Total de features:** 13 (10 brutas + 3 derivadas)
- **Target:** `nivel_risco` — 4 classes
- **Semente:** `seed=42` (garante reprodutibilidade total)

---

## ⚙️ Pipeline Completo

```
Satélite (Telemetria)
        │
        ▼
┌─────────────────┐
│  Ingestão &     │  → Geração do dataset sintético
│  EDA            │    Análise exploratória, correlações
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  KMeans         │  → Validação de separabilidade
│  (Aula 8)       │    Método do Cotovelo + visualização 2D
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  ZScore +       │  → StandardScaler (fit no treino, transform no teste)
│  Feature Eng.   │    Evita data leakage
└────────┬────────┘
         │
    ┌────┴────┐
    ▼         ▼
┌────────┐ ┌────────┐
│  MLP   │ │XGBoost │   → Treinamento dos modelos
│Aula2-5 │ │ Aula 7 │     Avaliação: Acurácia, F1, ROC-AUC
└────────┘ └────────┘
         │
         ▼
┌─────────────────┐
│ Feature         │  → Gain (XGBoost) + Permutation Importance
│ Importance      │    (Aula 9)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   AutoML        │  → PyCaret compara automaticamente
│   PyCaret       │    múltiplos algoritmos (Aula 12)
└────────┬────────┘
         │
         ▼
 Classificação de Risco → Alerta Civil
```

---

## 📊 Avaliação dos Modelos

### Métricas utilizadas

- **Acurácia** — proporção de predições corretas
- **F1-Score ponderado** — equilíbrio entre precisão e recall (ideal para multiclasse)
- **Matriz de Confusão** — análise de erros por classe
- **Curva ROC / AUC** — capacidade discriminativa por classe (One-vs-Rest)
- **Feature Importance** — interpretabilidade do modelo

### Avaliações visuais geradas

| Visualização | Descrição |
|---|---|
| Curvas de Aprendizado (MLP) | Monitoramento de loss e acurácia por época |
| Método do Cotovelo (KMeans) | Escolha do k ideal |
| KMeans vs Classes Reais | Separabilidade dos dados em 2D |
| Matriz de Confusão normalizada | Erros por classe — MLP e XGBoost |
| Curvas ROC multiclasse | AUC por nível de risco — MLP e XGBoost |
| Feature Importance dupla | Gain (XGBoost) + Permutation Importance |
| Comparação MLP vs XGBoost | Ranking visual de desempenho |
| AutoML ranking (PyCaret) | Top 5 modelos comparados automaticamente |

---

## 🚀 Como Executar

### No Google Colab (recomendado)

1. Faça o download do arquivo `SPACE_CONNECT_Global_Solution.ipynb`
2. Acesse [colab.research.google.com](https://colab.research.google.com)
3. Clique em **Arquivo → Fazer upload de notebook**
4. Selecione o arquivo `.ipynb` baixado
5. Execute tudo: **Ctrl + F9** ou **Runtime → Run all**

### Dependências instaladas automaticamente pela 1ª célula

```bash
pip install xgboost pycaret
```

> As demais bibliotecas (`tensorflow`, `scikit-learn`, `pandas`, `matplotlib`, `seaborn`) já estão disponíveis no ambiente padrão do Google Colab.

> ⚠️ A célula do **PyCaret (AutoML)** pode levar alguns minutos — ele treina e compara múltiplos modelos automaticamente.

---

## 🌍 Alinhamento ODS e SPACE CONNECT

| Critério | Detalhe |
|----------|---------|
| **ODS 13** | Ação contra a Mudança Global do Clima |
| **Vertente** | Para a Terra — tecnologia espacial aplicada a problemas terrestres |
| **Inspiração técnica** | Engenharia resiliente do Projeto Apollo (Margaret Hamilton) — priorização de alertas críticos |
| **Aplicação real** | Dados da ESA (Copernicus/Sentinel) e NASA (Earthdata/MODIS) podem substituir o dataset sintético em produção |

---

## 📦 Dependências

```python
numpy
pandas
matplotlib
seaborn
scikit-learn
tensorflow >= 2.x
xgboost
pycaret
```

---

## 📚 Referências

- Agência Espacial Europeia (ESA). *Copernicus Programme*. https://www.copernicus.eu
- NASA. *Earthdata — Remote Sensing Data*. https://earthdata.nasa.gov
- Chen, T. & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD 2016.
- Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR, 12, 2825–2830.
- PyCaret. *Low-code Machine Learning Library*. https://pycaret.org
- Hamilton, M. (1971). *Computer Got Loaded*. Datamation Magazine.

---

## 👥 Equipe

| Aluno | RM |
|-------|----|
| Augusto Mendonça | RM 558371 |
| Gabriel Vasquez | RM 557056 |
| Gustavo Oliveira | RM 559163 |

---

*Global Solution FIAP · SPACE CONNECT · ODS 13 · 2025*
