# Tech Challenge Fase 3 — Triagem de textos médicos

Sistema acadêmico de MLOps para classificar textos médicos em `normal`, `atencao` ou
`urgente`, servir predição em tempo real e observar o serviço com Prometheus e Grafana.

> **Aviso:** este projeto é acadêmico e não deve ser utilizado para diagnóstico médico ou
> decisão clínica real. O modelo demonstra engenharia/MLOps e não é um dispositivo médico validado.

## Problema e arquitetura

O protótipo cobre dados públicos, treino reproduzível, API FastAPI, ONNX, benchmark, testes, CI,
DAG de retreino, containers e observabilidade. A inferência é real-time porque o consumidor precisa
de resposta imediata; treino e retreino permanecem assíncronos.

```mermaid
flowchart LR
  C[Cliente] --> ALB[ALB / API Gateway] --> ECS[FastAPI em ECS Fargate]
  ECS --> M[TF-IDF + ONNX em memória]
  GH[GitHub Actions] --> ECR[ECR] --> ECS
  D[S3: dataset] --> A[Airflow / MWAA] --> T[Treino, avaliação, ONNX]
  T --> AR[S3: artefatos versionados] --> ECS
  ECS --> P[Prometheus] --> G[Grafana]
```

### Decisão de cloud

A referência é AWS ECS Fargate atrás de um ALB, com imagens no ECR e artefatos versionados no S3.
Fargate evita operar Kubernetes para um serviço pequeno, mantém containers portáveis e permite
escala horizontal por CPU/latência. O ALB usa `/health` e `/ready`; uma revisão nova carrega o modelo,
passa readiness e é liberada gradualmente. Reverter a task definition restaura imagem e artefato.
Uma task mínima controla cold start; Prometheus/Grafana podem usar os serviços gerenciados da AWS.
O retreino mensal pode rodar no MWAA, com promoção condicionada a métricas e revisão humana.

## Estrutura

```text
app/             API, schemas, configuração e métricas
src/             dados, treino, export e backends de inferência
airflow/dags/    DAG mensal de retreino
monitoring/      Prometheus e provisioning Grafana
scripts/         benchmark, carga e smoke test
tests/           API, modelo, ONNX, dados e DAG
data/raw/        corpus público original
models/          baseline e artefatos ONNX
reports/         métricas e benchmark em JSON
docs/            roteiro STAR
```

## Dataset

Usa o [Medical Abstracts TC Corpus](https://github.com/sebischair/Medical-Abstracts-TC-Corpus),
de Schopf, Braun e Matthes: 14.438 linhas publicadas, cinco classes e texto em inglês. Após remoção
de vazios/duplicatas, 14.281 exemplos foram usados. Hashes SHA-256:

- treino: `ad53aebc682d6b87a5647f619a079bb446d286fdc93bf0159b812418f5758609`;
- teste: `1eecea73c9ecad292c55e10403bd139fab9580545d6878482997c5564d51ac05`;
- labels: `8a27ae03339c798103678efa8012f744a723ff71a80f2b2c1355ee249564adc5`.

O corpus **não contém urgência clínica**. O proxy acadêmico aplicado é:

| Classe original | Classe derivada |
|---|---|
| neoplasms; cardiovascular diseases | urgente |
| digestive system; nervous system diseases | atencao |
| general pathological conditions | normal |

Distribuição: `normal=4.805`, `atencao=3.363`, `urgente=6.113`. Isso não transforma o corpus em
ground truth de triagem e é a maior limitação do protótipo.

```bash
mkdir -p data/raw
curl -L https://raw.githubusercontent.com/sebischair/Medical-Abstracts-TC-Corpus/main/medical_tc_train.csv -o data/raw/medical_tc_train.csv
curl -L https://raw.githubusercontent.com/sebischair/Medical-Abstracts-TC-Corpus/main/medical_tc_test.csv -o data/raw/medical_tc_test.csv
curl -L https://raw.githubusercontent.com/sebischair/Medical-Abstracts-TC-Corpus/main/medical_tc_labels.csv -o data/raw/medical_tc_labels.csv
```

## Modelo, treino e otimização

O baseline usa normalização mínima, TF-IDF de caracteres `char_wb` 3–5 (máximo 30.000 features) e
Logistic Regression com `class_weight="balanced"` e `C=0.5`. O split 80/20 é estratificado, com
`random_state=42`. Essa configuração melhorou o F1 macro em 0,0480 absoluto sobre o word TF-IDF
inicial no mesmo split; o comparativo está em `reports/metrics/model_comparison.json`.

```bash
make install
make train
make optimize
make benchmark
```

O baseline fica em `models/baseline/pipeline.joblib` (1,7 MiB). O backend otimizado reutiliza o
vectorizer e executa o classificador ONNX (440 KiB) no ONNX Runtime. O teste de paridade exige mesma
classe e probabilidade com tolerância `1e-5`. Configure `MODEL_BACKEND=sklearn|onnx`, `MODEL_PATH`,
`MODEL_VERSION` e `LOG_LEVEL` por ambiente.

### Resultados reais do modelo

Valores de `reports/metrics/model_metrics.json`, gerados em 30/08/2026:

| Métrica | Valor |
|---|---:|
| Accuracy | 0,6405 |
| Precision macro | 0,6213 |
| Recall macro | 0,6282 |
| F1 macro | 0,6221 |

Foram 11.424 exemplos no treino e 2.857 no teste. Matriz de confusão e relatório por classe estão no
JSON. A qualidade modesta é coerente com rótulos derivados de categorias de doença.

## Benchmark

Medição single-request neste ambiente com 50 warm-ups e 1.000 inferências, incluindo normalização,
TF-IDF e classificação. Fonte: `reports/benchmarks/latency_comparison.json`.

| Backend | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | req/s |
|---|---:|---:|---:|---:|---:|
| sklearn | 0,4187 | 0,3965 | 0,5314 | 0,7835 | 2.388,2 |
| ONNX Runtime | 0,4799 | 0,4508 | 0,6821 | 0,9043 | 2.083,8 |

Melhoria `(baseline - optimized) / baseline`: **-14,61%**. ONNX foi 14,61% mais lento no benchmark
vigente, embora reduza o classificador e desacople o runtime. Antes da melhoria de F1, o modelo
anterior também já mostrava ONNX 7,56% mais lento; esse histórico está preservado no comparativo.
TF-IDF e overhead unitário dominam o modelo linear pequeno; batch, concorrência e hardware alvo
devem ser medidos antes de promover o backend.

## API

O modelo é carregado uma vez no lifespan. Texto vazio/ausente ou acima de 10.000 caracteres retorna
422; exceções não expõem stack trace.

```bash
make api
curl http://localhost:8000/health
curl http://localhost:8000/ready
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"Patient with acute chest pain and shortness of breath."}'
curl http://localhost:8000/metrics
```

A resposta contém `prediction`, `confidence`, `model_version` e `inference_time_ms`.

## Docker, Prometheus e Grafana

```bash
make compose-up
make smoke
make load-test
docker compose ps
make compose-down
```

- API/Swagger: <http://localhost:8000> / <http://localhost:8000/docs>
- Prometheus: <http://localhost:9090>
- Grafana: <http://localhost:3000> (`admin` / `admin`, somente desenvolvimento)

Métricas: `http_requests_total`, `http_request_duration_seconds`, `http_request_errors_total`,
`model_predictions_total` e `model_inference_duration_seconds`. O dashboard provisionado mostra
requests/s, p95 HTTP, erros/s, classes e p95 de inferência.

Na validação local, os três containers ficaram ativos, a API healthy, o target Prometheus `up` sem
erro, e a API do Grafana encontrou `medical-triage` na pasta MLOps. A carga teve 95 sucessos e cinco
erros 422 controlados; o smoke test terminou `PASS`.

## Airflow

`medical_triage_retraining` executa mensalmente, sem catchup:

```text
load_data → validate_data → preprocess_data → train_model → evaluate_model → optimize_model
```

A DAG reutiliza `src`, não treina na importação e tem um retry após cinco minutos.

```bash
python -m venv .venv-airflow
.venv-airflow/bin/pip install -r requirements-airflow.txt -r requirements.txt
export AIRFLOW_HOME=/tmp/medical-triage-airflow
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/airflow/dags"
export PYTHONPATH="$PWD"
.venv-airflow/bin/airflow db migrate
.venv-airflow/bin/airflow dags list-import-errors
```

O `DagBag` real do Airflow 2.10.5 carregou as seis tarefas sem import errors e `check_cycle` passou.
`airflow dags show` exige Graphviz opcional; isso não impede executar a DAG.

## Testes e CI/CD

```bash
make lint
make test
```

Execução final: **12 passed**, zero falhas, cobertura global **67%**. Há testes de API, validação,
métricas, modelos, formato, paridade ONNX, preprocessamento e DAG.

O GitHub Actions roda em push/pull request: Python 3.11, instalação, treino, quality gate de F1,
ONNX, `ruff format --check`, Ruff lint, pytest e Docker build. Airflow usa requirements separado para
manter o CI enxuto; a estrutura é testada no CI e a importação real é reproduzível pelos comandos acima.

## Limitações e próximos passos

- rótulos de urgência são proxies; abstracts não são laudos;
- corpus em inglês, sem validação externa, calibração ou análise de viés;
- ONNX não reduziu a latência single-request medida;
- sem autenticação/PHI: nenhum dado real de paciente deve entrar neste protótipo;
- uso clínico exigiria dados rotulados por especialistas, LGPD, auditoria, drift e validação regulatória.

Próximos passos: corpus anonimizado de triagem, threshold de abstenção, calibração, benchmark
concorrente e promoção automática somente após quality gates e revisão humana.

## Vídeo

Roteiro STAR: [`docs/video_script.md`](docs/video_script.md).
