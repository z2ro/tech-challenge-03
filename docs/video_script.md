# Roteiro STAR — até 5 minutos

## 0:00–1:00 — Situation

Um hospital precisa encaminhar textos médicos com baixa latência, mas produção exige API disponível,
rastreabilidade, observabilidade e retreino. Este protótipo é acadêmico e não toma decisões clínicas.
O corpus público tem 14.438 abstracts e categorias de doença; o proxy de urgência é uma limitação.

## 1:00–2:00 — Task

Entregar o ciclo MLOps: NLP leve, REST, baseline e ONNX, benchmark real, Docker, CI, Airflow,
Prometheus e Grafana, mantendo uma demonstração simples de cinco minutos.

## 2:00–4:00 — Action

Mostre o diagrama. O pipeline usa TF-IDF `char_wb` 3–5 com 30 mil features e Logistic Regression
balanceada com `C=0.5`, split estratificado e seed 42. Mostre `make train`, o quality gate,
artefatos e o teste de equivalência ONNX.

Suba Compose e demonstre `/health`, `/ready`, `/predict` e `/metrics`. Abra o dashboard provisionado:
requests, p95, erros, classes e inferência. Gere carga. Mostre o workflow com treino, avaliação,
ONNX, Ruff, testes e Docker build. Mostre a DAG mensal de seis tarefas, importada sem ciclos.

## 4:00–5:00 — Result

Após limpeza: 14.281 exemplos, 11.424 no treino e 2.857 no teste. Accuracy 0,6405, precision macro
0,6213, recall macro 0,6282 e F1 macro 0,6221. A suíte terminou com 12 testes, zero falhas e 67%.

Em 1.000 inferências após 50 warm-ups, sklearn teve média 0,4187 ms, p50 0,3965, p95 0,5314 e p99
0,7835. ONNX teve média 0,4799 ms, p50 0,4508, p95 0,6821 e p99 0,9043: melhoria de -14,61%,
portanto mais lento neste cenário. O modelo anterior já tinha ONNX 7,56% mais lento. O overhead
supera o ganho no classificador pequeno; nenhum dos dois resultados foi escondido.

API, Prometheus e Grafana subiram; API healthy, target `up`, dashboard provisionado e smoke PASS.
A conclusão é uma base MLOps reproduzível, não um dispositivo médico. O próximo passo é substituir
o proxy por dados de triagem rotulados por especialistas.
