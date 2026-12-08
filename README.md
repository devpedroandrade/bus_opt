# bus_opt: Otimização Multiobjetivo de Rotas de Ônibus com Substituto Neural

Framework em Python para otimização biobjetivo de ativação de rotas e alocação de frota em nível de `<transitRoute>` no transporte público urbano integrado ao MATSim (`transitSchedule_v2.dtd`), comparando quatro algoritmos: **NSGA-II** e **MOEA/D** (com restrições e decomposição normalizada, avaliação exata no MATSim) e suas versões assistidas por modelo substituto, **SG-NSGA-II** e **SG-MOEA/D** (comitê de redes neurais MLP).

## Estrutura do Repositório

```text
src/
  individual.py      Cromossomo matricial M de dimensões R × (1 + H), fenótipo ativo, chave MD5 e validação
  decoder.py         Leitura de <transitRoute>, metadados determinísticos e decodificação válida no DTD MATSim
  evaluator.py       Execução do MATSim, extração de events/scorestats, Z2 exato, headway por rota/itinerário, cache e dataset.jsonl
  operators.py       Espaço de busca por rotas, inicialização, cruzamento por rota, mutação escalável e reparo
  optimizers.py      Integração pymoo (NSGA-II e ConstrainedMOEAD normalizado e em lote), registro dos 4 algoritmos
  surrogate.py       Comitê de MLPRegressor com features por itinerário físico, incerteza bootstrap, GroupKFold e SG-NSGA-II / SG-MOEA/D
  metrics.py         Fronteira não-dominada, normalização, Hipervolume 2D exato, IGD e CV
  protocol.py        Protocolo de comparação: SimLedger, sementes do MATSim, referência FIXA (HV/IGD), curvas de HV e revalidação paralela
  stats.py           Inferência: Mann–Whitney, Wilcoxon pareado, A12 / probabilidade pareada de vitória, correção de Holm e IC bootstrap
  p1_analysis.py     Análises P1: ruído entre sementes (quantis t), convergência de replanejamento, CVw e determinismo

tools/
  extract_link_lengths.py   Extrai o comprimento (m) dos links da rede viária para cálculo exato de Z2
  run_baseline.py           Calibração e verificação da baseline regularizada no MATSim
  run_p1.py                 Estudo P1 retomável (validação de cenário, demanda, ruído, determinismo e convergência)
  run_optimization.py       CLI para rodar NSGA-II, MOEA/D, SG-NSGA-II e SG-MOEA/D (--mock ou MATSim real) em N sementes
  validate_fronts.py        Reavalia as fronteiras finais em paralelo (--workers) com sementes do MATSim independentes
  plot_results.py           Métricas com referência fixa, testes estatísticos e 4 figuras em estilo científico (PDF + PNG 300 DPI)

tests/                      Suíte automatizada completa (pytest tests -v)
scenario/                   Arquivos baseline (schedule.xml, vehicles.xml, network.xml.gz, plans.xml, config.xml, STM_INFO/)
runs/                       Saídas das execuções, cache, dataset.jsonl e figuras geradas (ignorado pelo Git)
```

## Algoritmos Comparados

| `--algo` | Exibição | Avaliação no MATSim | Descrição |
| --- | --- | --- | --- |
| `nsga2` | NSGA-II | 100% das soluções | NSGA-II clássico (pymoo) com operadores do domínio |
| `moead` | MOEA/D | 100% das soluções | MOEA/D com dominância restrita de Deb (`ConstrainedMOEAD`) |
| `sg-nsga2` | SG-NSGA-II | orçamento reduzido | NSGA-II assistido: pool ampliado de filhos, pré-seleção por ranking restrito de não-dominância sobre a aquisição LCB do substituto |
| `sg-moead` | SG-MOEA/D | orçamento reduzido | MOEA/D assistido: pool de filhos na vizinhança de cada subproblema, pré-seleção pelo ganho previsto de substituição (pesos, vizinhança, função escalar e regra de Deb do MOEA/D) |

Atalhos: `exact` roda `nsga2` e `moead`; `sg` roda `sg-nsga2` e `sg-moead`; `all` roda os quatro. O padrão é `exact`.

`SG-NSGA-II` e `SG-MOEA/D` compartilham o mesmo `SurrogateEnsemble`, a mesma aquisição (`--sg-beta`) e o mesmo controle de orçamento de simulações reais (`--sg-max-evals`, `--sg-init-evals`, `--sg-evals-per-gen`, `--sg-retrain-every`). Por padrão o orçamento é metade do `--budget` (que por sua vez vale `pop_size * n_gen`), sempre medido em **simulações reais distintas** (ver "Protocolo de comparação"). A fronteira final reportada contém **somente** soluções viáveis confirmadas no simulador (`measured=True`), o que torna a comparação com `NSGA-II` e `MOEA/D` justa. Cada execução grava `runs/.../opt_<algo>_seed<seed>.json` (`opt_nsga2_`, `opt_moead_`, `opt_sg-nsga2_`, `opt_sg-moead_`) e um `comparison_summary.json`.

## Formulação Implementada

- **Representação e fenótipo:** matriz bidimensional `M` de dimensões `R × (1 + |H|)`, onde cada linha `i` representa um `<transitRoute>` extraído do `schedule.xml` (`R = 1463` rotas em 737 `<transitLine>` e 13 itinerários físicos no cenário atual). A coluna `0` (`y = M[:, 0]`) é binária `{0, 1}` (ativa/desativa a rota) e as colunas `1..|H|` (`n = M[:, 1:]`) são inteiros `>= 0` com a frota/viagens alocadas por faixa horária. O fenótipo aplica a máscara de ativação `n_eff[i, h] = mask[i, h] * y[i] * n[i, h]`. Se todas as rotas de um `<transitLine>` forem desativadas, o `<transitLine>` vazio é omitido do XML de saída (integridade do `transitSchedule_v2.dtd`).
- **Objetivos (minimização):**
  - **Z1 (min):** tempo médio de espera por embarque no transporte público, extraído dos eventos `waitingForPt` -> `PersonEntersVehicle` em `output_events.xml.gz` (com contabilização explícita de `unserved` e penalidade opcional `EvalConfig.unserved_wait_penalty_s`).
  - **Z2 (km):** quilometragem total da frota, calculada de forma exata e determinística a partir das partidas decodificadas e de `link_lengths.csv`.
- **Restrições (`g_i(z) <= 0`):**
  - **Estáticas (avaliadas antes de rodar o MATSim):** limites de rotas ativas (`R_min <= soma(y) <= R_max`), frota global opcional (`max_fleet`) e *headway* máximo por `(rota, faixa)` e por **itinerário físico** (`itinerary_headways`).
  - **Dinâmicas (extraídas da simulação):** tolerância relativa sobre o *score* médio da baseline (`score >= score_base - tol * |score_base|`) e cobertura relativa mínima de usuários de transporte público (`pt_users / pt_users_base >= cov_min`).

## Instalação e Uso

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Validar toda a suíte de testes
pytest tests -v

# 2. Rodar benchmark multi-semente em modo analítico leve (--mock) com os 4 algoritmos
python tools/run_optimization.py --mock --algo all --pop-size 20 --n-gen 10 --seeds 1 2 3 4 5

#    Só os exatos (--algo exact), só os assistidos (--algo sg) ou um algoritmo isolado
python tools/run_optimization.py --mock --algo sg-moead --sg-max-evals 60 --sg-beta 0.5 --n-neighbors 15

# 3. Rodar com o MATSim real
python tools/run_optimization.py \
  --classpath "projeto.jar:libs/*" \
  --algo all --pop-size 40 --n-gen 25 --seeds 1 2 3 4 5 --workers 2

# 4. Campanha para comparar algoritmos: use >= 20 sementes (o script avisa se forem menos)
python tools/run_optimization.py --classpath "projeto.jar:libs/*" --algo all --pop-size 40 --n-gen 25 \
  --budget 1000 --seeds $(seq 1 20) --workers 2

# 5. Reavaliar as fronteiras finais com sementes do MATSim novas (baseline medida nas mesmas)
python tools/validate_fronts.py --classpath "projeto.jar:libs/*" --runs runs --n-seeds 5

# 6. Ao fim da campanha: congelar a fronteira de referência do IGD (uma vez), gerar tabelas, testes e figuras
python tools/plot_results.py --runs runs --scenario scenario --freeze-ref-front
python tools/plot_results.py --runs runs --scenario scenario --validated      # mesmas análises sobre as fronteiras revalidadas
```

## Protocolo de comparação entre algoritmos

Foi desenhado para que as diferenças medidas entre NSGA-II, MOEA/D, SG-NSGA-II e SG-MOEA/D não venham do protocolo
(item 5 da auditoria técnica). Cada regra elimina um viés específico:

| Viés | O que o protocolo faz | Onde |
| --- | --- | --- |
| Cache compartilhado entre algoritmos e sementes: quem roda depois herda simulações, e `runtime_s` e a contagem não são comparáveis | Cada execução tem um **livro-caixa lógico** (`SimLedger`): uma simulação é uma chave (fenótipo + semente do MATSim) pedida pela primeira vez *por aquela execução*, esteja ou não no disco. Contagem (`n_sim`) e custo (`sim_cost_s`, o tempo **original** das simulações) não dependem da ordem. O cache continua poupando tempo real. As sementes são o laço externo da CLI | `protocol.py`, `run_optimization.py` |
| Orçamento contado em resultados (inclui acertos de cache e duplicatas) | O orçamento (`--budget`; `--sg-max-evals` nos SG-) é em **simulações reais distintas**. NSGA-II e MOEA/D terminam por `SimBudgetTermination` (com guardas `--max-gen-factor` e `--patience`). Como o pymoo só checa o fim a cada geração, as métricas usam o prefixo com `n_sim <= orçamento`: o excesso é descartado | `optimizers.py`, `surrogate.py` |
| Referência de HV/IGD dependente do conjunto comparado | `reference.json`, criado **uma vez** a partir do cenário: Z2 exato em `n_min`/`n_max`, Z1 em `[0, fator × Z1 da baseline]` (ou `--z1-bounds`, ou `--ref-measure-z1`). A fronteira de referência do IGD é **congelada** (`plot_results.py --freeze-ref-front`) e depois só reutilizada. Um `reference.json` de outro cenário é recusado | `protocol.py`, `plot_results.py` |
| Uma semente do MATSim para tudo | A semente do MATSim deriva da semente evolutiva (igual para todos os algoritmos numa mesma semente: números aleatórios comuns). `--matsim-seed-mode fixed` reproduz o comportamento antigo | `protocol.matsim_seed_for_run` |
| Seleção sobre o ruído de uma semente; baseline (média de R) × candidato (1 observação) | `validate_fronts.py` reavalia cada ponto da fronteira em `--n-seeds` sementes novas, nunca vistas pela busca, com a **baseline medida nas mesmas sementes e na mesma quantidade**. `plot_results.py --validated` usa essas fronteiras | `validate_fronts.py` |
| Sem inferência estatística | Mann–Whitney U (ou `--paired`: Wilcoxon por semente), A12 de Vargha–Delaney e correção de Holm por métrica, em cada orçamento de `--budgets` (`own`, `common` = menor orçamento entre as execuções, ou um número). O script avisa quando o menor p possível com *n* sementes já excede 0,05 | `stats.py`, `plot_results.py` |
| Convergência medida por um escalar (melhor Z1) e eixo impreciso | Figura 2: **HV × simulações reais** (mediana e IQR entre sementes), com a referência fixa | `plot_results.py` |
| Taxa de viabilidade ambígua; status não salvo | Cada `opt_*.json` guarda `status` (feasible, sim_infeasible, unmeasured, static_infeasible, failed), `feasible_given_simulated` e um `eval_log` com uma linha por avaliação | `protocol.py`, `optimizers.py` |

Leitura dos resultados: compare **a igual número de simulações** (`common`) e também cada algoritmo no seu orçamento
(`own`, a pergunta "o SG alcança a mesma qualidade com metade das simulações?"). A viabilidade dos SG- não é comparável
à dos exatos, porque a pré-seleção do substituto já filtra candidatos; use `feasible_given_simulated` só dentro da mesma classe.
O limite inferior de Z1 da caixa de normalização padrão é 0 (conservador); se a fronteira ocupar uma faixa estreita, fixe
`--z1-bounds` antes da campanha (nunca depois de ver os resultados) ou use `--ref-measure-z1`.

## Decisões de Modelagem Consolidadas

- **Faixas horárias e limites:** três faixas padrão (`0-9h`, `9-16h`, `16-24h`) e teto `n_max[r] = max(min_n_max=3, ceil(1.5 * max_h(n_base[r, h])))`.
- **Frota independente por rota e faixa (`r{i}_h{h}_b{k}`):** cada faixa instancia veículos dedicados à rota, evitando sobreposição de viagens entre faixas sem alterar Z2 nem a oferta simulada.
- **Tipo de veículo por rota:** cada `<transitRoute>` herda o tipo dominante observado nas suas partidas originais em `vehicles.xml`.
- **Decomposição normalizada no MOEA/D e SG-MOEA/D:** objetivos são normalizados por `(ideal, nadir)` (atualizados apenas sobre soluções viáveis) antes da função de Tchebicheff, evitando colapso de escala entre $Z_1$ (min) e $Z_2$ (km).
- **Papel do substituto neural (SG-NSGA-II e SG-MOEA/D):** o comitê de MLPs estima `(Z1, avg_score, coverage)` e sua incerteza `(média, desvio-padrão)` sobre features projetadas por itinerário físico quando `K < R` (evitando sobreajuste em alta dimensionalidade). O objetivo Z2 e as restrições estáticas são sempre calculados de forma exata, e toda solução da fronteira final é confirmada no simulador real.