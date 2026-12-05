# bus_opt: Otimização Multiobjetivo de Linhas de Ônibus com Substituto Neural

Framework em Python para otimização biobjetivo de frequência e alocação de frota no transporte público urbano integrado ao MATSim, comparando quatro algoritmos: **NSGA-II** e **MOEA/D** (com restrições, avaliação exata no MATSim) e suas versões assistidas por modelo substituto, **SG-NSGA-II** e **SG-MOEA/D** (comitê de redes neurais MLP).

## Estrutura do Repositório

```text
src/
  individual.py      Cromossomo z = (y | n), fenótipo ativo (y, n_eff), chave de cache e validação
  decoder.py         Leitura do schedule baseline e decodificação determinística para XML do MATSim
  evaluator.py       Execução do MATSim, extração de events/scorestats, Z2 exato, cache e dataset.jsonl
  operators.py       Espaço de busca, inicialização, cruzamento por linha, mutação composta e reparo
  optimizers.py      Integração pymoo (NSGA-II e ConstrainedMOEAD com dominância restrita de Deb), registro dos 4 algoritmos e componentes do MOEA/D
  surrogate.py       Comitê de MLPRegressor (scikit-learn) com incerteza (bootstrap) e otimizadores SG-NSGA-II e SG-MOEA/D
  metrics.py         Fronteira não-dominada, normalização, Hipervolume 2D exato, IGD e CV

tools/
  extract_link_lengths.py   Extrai o comprimento (m) dos links da rede viária para cálculo exato de Z2
  run_optimization.py       CLI para rodar NSGA-II, MOEA/D, SG-NSGA-II e SG-MOEA/D (--mock ou MATSim real) em N sementes
  plot_results.py           Agregação estatística (média ± DP) e 4 figuras em estilo de artigo científico (PDF + PNG 300 DPI)

tests/                      Suíte automatizada com 168 testes (pytest tests -v)
scenario/                   Arquivos baseline (schedule.xml, vehicles.xml, network.xml.gz, plans.xml, config.xml)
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

`SG-NSGA-II` e `SG-MOEA/D` compartilham o mesmo `SurrogateEnsemble`, a mesma aquisição (`--sg-beta`) e o mesmo controle de orçamento de simulações reais (`--sg-max-evals`, `--sg-init-evals`, `--sg-evals-per-gen`, `--sg-retrain-every`). Por padrão o orçamento é metade de `pop_size * n_gen`. A fronteira final reportada contém **somente** soluções viáveis confirmadas no simulador (`measured=True`), o que torna a comparação com `NSGA-II` e `MOEA/D` justa. Cada execução grava `runs/.../opt_<algo>_seed<seed>.json` (`opt_nsga2_`, `opt_moead_`, `opt_sg-nsga2_`, `opt_sg-moead_`) e um `comparison_summary.json`.

## Formulação Implementada

- **Representação e fenótipo:** `z = (y | n)`, onde `y` (vetor binário de tamanho `L`) indica quais linhas estão ativas e `n` (matriz inteira `L x H`) define o número de ônibus por linha e faixa horária. O fenótipo ativo é `n_eff[l, h] = M[l, h] * y[l] * n[l, h]`, onde `M[l, h]` indica se a linha opera na faixa `h`. Genes de linhas desativadas (`y[l] = 0`) ficam dormentes sem afetar a simulação.
- **Objetivos (minimização):**
  - **Z1 (min):** tempo médio de espera por embarque no transporte público, extraído dos eventos `waitingForPt` -> `PersonEntersVehicle` em `output_events.xml.gz`.
  - **Z2 (km):** quilometragem total da frota, calculada de forma exata e determinística a partir das partidas decodificadas e de `link_lengths.csv`.
- **Restrições (`g_i(z) <= 0`):**
  - **Estáticas (avaliadas antes de rodar o MATSim):** limites de linhas ativas (`R_min <= soma(y) <= R_max`) e *headway* máximo específico por linha e faixa horária (`hw[l, h] <= hw_max[l, h]`).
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

# 4. Gerar tabela estatística (CSV/JSON) e as 4 figuras (PDF vetorial + PNG 300 DPI)
python tools/plot_results.py --runs runs/mock_opt --scenario scenario
```

## Decisões de Modelagem Consolidadas

- **Faixas horárias e limites:** três faixas padrão (`0-9h`, `9-16h`, `16-24h`) e teto `n_max[l] = ceil(1.5 * max_h(n_base[l, h]))`.
- **Frota independente por faixa (`linha_h_b`):** cada faixa instancia veículos dedicados à linha, evitando sobreposição de viagens entre faixas sem alterar Z2 nem a oferta simulada.
- **Tipo de veículo único por linha:** cada linha usa o tipo dominante observado na baseline, com capacidade fixa por veículo.
- **Papel do substituto neural (SG-NSGA-II e SG-MOEA/D):** o comitê de MLPs estima apenas `(Z1, avg_score, coverage)` e sua incerteza `(média, desvio-padrão)` para triagem via aquisição LCB. O objetivo Z2 e as restrições estáticas são sempre calculados de forma exata, e toda solução da fronteira final é confirmada no simulador real.