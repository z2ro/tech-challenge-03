# Revisão final pela rubrica — Tech Challenge Fase 3

Revisão executada em 30/08/2026 contra o enunciado fornecido. `Sim` significa que há implementação
e evidência local; `Parcial` identifica entrega existente com risco de pontuação. Este sistema é
acadêmico, não possui validade clínica e não deve apoiar diagnóstico ou decisão médica real.

## Checklist completo

| Requisito | Implementado | Evidência | Arquivo |
|---|---|---|---|
| Dataset tabular médico com aproximadamente 2.000+ amostras | Sim | Corpus público com 14.438 linhas originais e 14.281 válidas; hashes documentados | `data/raw/*.csv`, `README.md` |
| Colunas de texto e target validadas | Sim | Loader exige `medical_abstract` e `condition_label`; mínimo de 2.000 registros | `src/data/load.py` |
| Mapeamento para normal/atencao/urgente documentado | Sim | Mapeamento explícito de cinco doenças para três proxies | `src/data/preprocess.py`, `README.md` |
| Limitação clínica do proxy explícita | Sim | README afirma que não existe urgência clínica no corpus e que o proxy não é ground truth | `README.md`, `docs/video_script.md` |
| Modelo NLP funcional e leve | Sim | TF-IDF `char_wb` 3–5 + Logistic Regression | `src/training/train.py` |
| Split estratificado e reprodução | Sim | Split 80/20, `random_state=42`, estratificação | `src/training/train.py` |
| Tratamento de desbalanceamento | Sim | `class_weight="balanced"` e métricas macro | `src/training/train.py` |
| Accuracy, precision/recall/F1 macro | Sim | JSON final contém as quatro métricas | `reports/metrics/model_metrics.json` |
| Matriz de confusão e classification report | Sim | Ambos persistidos em formato machine-readable | `reports/metrics/model_metrics.json` |
| Pipeline de treino/re-treino | Sim | Carga, preparação, treino, avaliação e persistência | `src/data/`, `src/training/` |
| Artefato baseline separado | Sim | Pipeline sklearn serializado | `models/baseline/pipeline.joblib` |
| Técnica de otimização real | Sim | Classificador convertido e executado por ONNX Runtime | `src/training/optimize.py`, `models/optimized/classifier.onnx` |
| Artefato otimizado separado | Sim | ONNX, vectorizer e classes separados | `models/optimized/` |
| Backend otimizado usado pelo serviço | Sim | `MODEL_BACKEND=onnx` é default e está configurado no Compose | `app/settings.py`, `docker-compose.yml` |
| Equivalência baseline/ONNX | Sim | Mesma classe e probabilidade com `atol=1e-5`; teste passou | `tests/test_model.py` |
| Benchmark com warm-up | Sim | 50 warm-ups e 1.000 inferências | `scripts/benchmark.py` |
| Média, mediana/P50, P95, P99, min, max e throughput | Sim | Todos persistidos no JSON | `reports/benchmarks/latency_comparison.json` |
| Comparação e melhoria calculada automaticamente | Sim | Fórmula aplicada pelo script; resultado vigente -14,61% | `scripts/benchmark.py` |
| Resultado negativo do ONNX informado honestamente | Sim | README e roteiro dizem que ONNX foi mais lento; histórico de -7,56% preservado | `README.md`, `docs/video_script.md`, `reports/metrics/model_comparison.json` |
| FastAPI para inferência | Sim | Aplicação com lifespan e modelo carregado uma vez | `app/main.py` |
| `GET /health` | Sim | Teste e smoke retornaram 200 | `app/main.py`, `tests/test_api.py` |
| `GET /ready` verifica modelo | Sim | Retorna 200/503 conforme predictor carregado | `app/main.py`, `tests/test_api.py` |
| `POST /predict` e contrato completo | Sim | Classe, confiança, versão e tempo em ms | `app/schemas.py`, `app/main.py` |
| Payload vazio/inválido/excessivo | Sim | Validação Pydantic; testes para vazio e ausente; limite de 10.000 | `app/schemas.py`, `tests/test_api.py` |
| Erros sem stack trace ao cliente | Sim | Middleware registra internamente e retorna mensagem genérica | `app/main.py` |
| `GET /metrics` | Sim | Endpoint exposto e testado | `app/main.py`, `tests/test_api.py` |
| Métricas Prometheus obrigatórias | Sim | Requests, duração, erros, predições e inferência | `app/metrics.py` |
| Labels de baixa cardinalidade | Sim | Apenas método, endpoint, status, backend e classe; texto nunca é label | `app/metrics.py` |
| Prometheus configurado | Sim | Scrape da API a cada cinco segundos; target confirmado `up` | `monitoring/prometheus.yml` |
| Grafana provisionado automaticamente | Sim | Datasource e provider carregados sem configuração manual | `monitoring/grafana/provisioning/` |
| Dashboard versionado | Sim | Dashboard encontrado pela API do Grafana com UID `medical-triage` | `monitoring/grafana/dashboards/medical-triage.json` |
| Painel requests/taxa | Sim | `rate(http_requests_total[1m])` | `monitoring/grafana/dashboards/medical-triage.json` |
| Painel latência | Sim | Histograma HTTP p95 | `monitoring/grafana/dashboards/medical-triage.json` |
| Painel erros | Sim | `rate(http_request_errors_total[1m])` | `monitoring/grafana/dashboards/medical-triage.json` |
| Painéis adicionais | Sim | Predições por classe e inferência p95 | `monitoring/grafana/dashboards/medical-triage.json` |
| Dockerfile funcional | Sim | Build final aprovado; Python slim, cache, usuário não-root e healthcheck | `Dockerfile` |
| Docker Compose com API/Prometheus/Grafana | Sim | Três containers ativos; API healthy | `docker-compose.yml` |
| Smoke test automatizado | Sim | Health, ready, predict e metrics: `PASS` | `scripts/smoke_test.py` |
| Gerador de carga | Sim | Textos variados e erros 422 opcionais/controlados | `scripts/generate_load.py` |
| DAG Airflow funcional | Sim | DagBag 2.10.5: seis tarefas, zero import errors, `check_cycle` passou | `airflow/dags/retraining_pipeline.py` |
| DAG reutiliza código de `src` | Sim | PythonOperators e CLIs chamam funções/comandos compartilhados | `airflow/dags/retraining_pipeline.py` |
| DAG não treina na importação | Sim | Definição apenas; execução ocorre nos operators | `airflow/dags/retraining_pipeline.py` |
| Retries e agenda coerentes | Sim | Mensal, sem catchup, um retry após cinco minutos | `airflow/dags/retraining_pipeline.py` |
| Avaliação como quality gate | Sim | F1 macro mínimo de 0,5, chamado pela DAG e pelo CI | `src/training/evaluate.py`, `.github/workflows/ci.yml` |
| GitHub Actions em push e pull request | Sim | Gatilhos configurados | `.github/workflows/ci.yml` |
| CI com lint e testes | Sim | `ruff format --check`, `ruff check` e pytest | `.github/workflows/ci.yml` |
| CI com Docker build | Sim | Build usa SHA como tag | `.github/workflows/ci.yml` |
| Testes automatizados reais | Sim | 12 testes aprovados, zero falhas, cobertura 67% | `tests/`, `pyproject.toml` |
| Testes de API e métricas | Sim | Health, ready, predict, inválidos e métricas | `tests/test_api.py` |
| Testes de modelo/ONNX | Sim | Carregamento, formato e paridade | `tests/test_model.py` |
| Testes de treino/dados | Sim | Mapeamento, mínimo do dataset e quality gate | `tests/test_training.py` |
| Teste da DAG | Sim | Estrutura em pytest e validação real com DagBag executada localmente | `tests/test_airflow_dag.py` |
| Configuração por ambiente | Sim | Backend, path, versão e log level | `app/settings.py` |
| Makefile para demonstração | Sim | Instalação, lint, teste, treino, export, benchmark, stack, smoke e carga | `Makefile` |
| Resultados machine-readable | Sim | Métricas, comparação e benchmark em JSON | `reports/` |
| README reproduzível | Sim | Dataset, modelo, API, Docker, Airflow, CI, observabilidade, resultados e limitações | `README.md` |
| Decisão arquitetural de cloud | Sim | ECS Fargate/ALB/ECR/S3/MWAA com escala, rollback, custo e health checks | `README.md` |
| Diagrama de arquitetura | Sim | Mermaid versionado no README | `README.md` |
| Aviso médico | Sim | Uso acadêmico e ausência de validade clínica em destaque | `README.md` |
| Roteiro STAR de até cinco minutos | Sim | Situation, Task, Action e Result com números finais | `docs/video_script.md` |
| Histórico semântico de commits | Parcial | Arquivos estão prontos, mas esta revisão não criou commits | histórico Git |
| CD/deploy automático | Parcial | CI treina, testa e constrói; não publica imagem nem faz deploy | `.github/workflows/ci.yml` |

## Revisão dos itens de maior peso

### Modelagem e otimização — 20%

O modelo final continua simples e exportável. Uma busca controlada no mesmo split comparou word
TF-IDF e `char_wb`, 20–40 mil features, `C` 0,5–4,0 e pesos balanceado/sem peso. A seleção foi feita
somente após resultado reproduzível:

| Modelo | Accuracy | F1 macro | Decisão |
|---|---:|---:|---|
| Word TF-IDF (1,2), 20k, C=1, balanced | 0,595380 | 0,574116 | anterior |
| Word unigram, 30k, C=0,5, balanced | 0,624081 | 0,602581 | não selecionado |
| Char-wb (3,5), 30k, C=0,5, balanced | 0,640532 | 0,622147 | selecionado |

Ganho absoluto final de F1 macro: `0,048031`. A compatibilidade ONNX foi mantida e os testes de
paridade passaram. O risco é que a técnica ONNX não gerou ganho de latência: no modelo anterior era
7,56% mais lenta e, no benchmark final após a melhoria de F1, ficou 14,61% mais lenta.

### Monitoramento — 20%

Prometheus confirmou target `up`, Grafana confirmou o dashboard pela API e os cinco painéis usam
consultas coerentes. O dashboard é provisionado automaticamente. Para o vídeo, gere carga antes de
abrir os painéis para evitar séries vazias.

### CI/CD — 15%

O workflow cobre treino, quality gate, ONNX, formatação, lint, testes e Docker build. Risco residual:
ele foi revisado e seus comandos foram executados localmente, mas o job não foi observado rodando nos
servidores do GitHub nesta sessão. Também não existe publicação/deploy, portanto a entrega é CI com
artefato construído, não CD completo.

### Airflow — 15%

A DAG foi importada pelo Airflow real, ordenada e verificada sem ciclos. A etapa de avaliação agora
executa um quality gate de F1, em vez de somente verificar existência de arquivo. Risco residual: foi
validada por DagBag, mas não foi disparada integralmente por scheduler/executor nesta revisão; as CLIs
que ela orquestra foram executadas diretamente.

### README — 15%

Os números arredondados foram cruzados com os JSONs vigentes. O README diz explicitamente que as
classes são proxies de doença sem validade clínica. Nenhum trecho atribui ganho de velocidade ao ONNX.

### Vídeo STAR — 15%

O roteiro segue os quatro blocos e usa os resultados finais. A apresentação deve enfatizar o ganho
de F1, mas informar sem ambiguidade que ONNX piorou a latência e que o dataset não representa triagem
clínica real.

## Resultados finais

### Modelo

- amostras válidas: 14.281;
- treino/teste: 11.424 / 2.857;
- accuracy: 0,640532;
- precision macro: 0,621332;
- recall macro: 0,628214;
- F1 macro: 0,622147.

### Benchmark final

Configuração: 50 warm-ups e 1.000 inferências single-request.

| Backend | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Throughput |
|---|---:|---:|---:|---:|---:|
| sklearn | 0,4187 | 0,3965 | 0,5314 | 0,7835 | 2.388,2 req/s |
| ONNX Runtime | 0,4799 | 0,4508 | 0,6821 | 0,9043 | 2.083,8 req/s |

Melhoria calculada: **-14,61%**. ONNX foi mais lento. O resultado histórico do modelo anterior,
**-7,56%**, não foi apagado e está em `reports/metrics/model_comparison.json`.

### Qualidade e operação

- Ruff format: aprovado;
- Ruff lint: aprovado;
- pytest: 12 aprovados, zero falhas;
- cobertura: 67%;
- Docker build: aprovado;
- API: healthy;
- smoke: PASS;
- Prometheus: target `up`, sem last error;
- Grafana: dashboard `medical-triage` provisionado;
- Airflow: importação aprovada, seis tarefas, sem ciclos.

## Riscos de perda de pontos

1. **Validade do dataset:** categorias de doença são proxies de urgência. É o maior risco conceitual;
   deve ser assumido no vídeo, nunca apresentado como modelo clínico.
2. **ONNX mais lento:** satisfaz a técnica e a comparação, mas não demonstra otimização de latência.
   O avaliador pode descontar pontos se interpretar “otimização” exclusivamente como speedup.
3. **CD ausente:** GitHub Actions não publica imagem nem realiza deploy; o requisito mínimo de CI está
   atendido, mas a expressão CI/CD pode gerar desconto.
4. **Execução remota do Actions não observada:** comandos passaram localmente, porém não há badge ou
   run do GitHub registrado nesta revisão.
5. **Airflow sem execução completa pelo scheduler:** DagBag e grafo foram validados; o pipeline foi
   executado via CLIs, não como DAG run end-to-end.
6. **Cobertura de 67%:** suficiente para os fluxos críticos, mas CLIs de treino/export têm cobertura
   unitária baixa, embora tenham sido executadas operacionalmente.
7. **Histórico de commits:** não foi organizado em commits Conventional Commits nesta sessão.
8. **Dashboard:** provisioning e consultas foram validados; a evidência visual deve ser capturada no
   vídeo depois de gerar carga.

## Comandos para a demonstração

Prepare os artefatos antes de gravar para evitar gastar o vídeo com instalação:

```bash
make lint
make test
make train
.venv/bin/python -m src.training.evaluate --min-f1 0.5
make optimize
make benchmark
make compose-up
make smoke
make load-test
docker compose ps
```

Chamadas rápidas:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"Patient with acute chest pain and shortness of breath."}'
curl http://localhost:8000/metrics
```

Ao terminar:

```bash
make compose-down
```

## Telas para o vídeo de cinco minutos

1. **README — diagrama Mermaid e aviso médico:** contexto, fluxo real-time e limite clínico.
2. **Dataset/mapeamento no README:** mostrar claramente que urgência é proxy acadêmico.
3. **Swagger `/docs`:** executar `/health`, `/ready` e um `/predict`.
4. **GitHub Actions:** mostrar as etapas treino → quality gate → ONNX → lint/teste → Docker build.
5. **Airflow:** mostrar o grafo com as seis tarefas ou o código da cadeia, mencionando DagBag sem ciclos.
6. **Prometheus `/targets`:** target `medical-triage-api` em estado `UP`.
7. **Grafana:** requests/s, p95 e erros após `make load-test`; se houver tempo, classes e inferência.
8. **JSON de métricas:** destacar F1 macro 0,622147 e o ganho de 0,048031 sobre o baseline anterior.
9. **JSON/tabela do benchmark:** mostrar ONNX 14,61% mais lento e mencionar o histórico de 7,56% sem
   tentar enquadrá-lo como ganho.
10. **Terminal final:** 12 testes aprovados, smoke PASS e três containers ativos.
