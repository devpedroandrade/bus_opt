# P1 — Validar o cenário e medir o ruído

Gerado em 2026-12-05T08:36:04. **MOCK: simulador sintético, os números não valem nada.**

## Portões e riscos

| Item | Resultado | Evidência |
|---|---|---|
| G1 ruído < tolerâncias | ❌ falha | razão ruído/tolerância máxima = 2.19 (solução sem_forte) com R=1 semente(s) por candidato e referência de 3 sementes; < 0,6 passa, 0,6–1 limítrofe, >= 1 falha |
| G3 custo viável | ✅ passa | 0.2s de relógio por simulação (1 em paralelo) -> plano realista ≈ 1 h contra o orçamento de 168 h (--budget-h) |
| R01 genes sem efeito | ❌ confirmado | 12 de 19 genes sem embarque médio >= 1 na baseline (só mexem em Z2); reduzi-los ao mínimo corta Z2 em 32.8% |
| R20 determinismo | ✅ passa | mesmo indivíduo e semente reproduzem métricas e eventos |
| R04 convergência | 📏 medido | variante recomendada: as_is; estabiliza na iteração 26; ρ=1.09 |

## Checklist da P1

- [x] Estudo de demanda por faixa (R01) (feito)
- [x] Validação estática do cenário (feito)
- [x] Tempo por simulação (mediana, P90) e custo (G3) (feito)
- [x] Determinismo: mesmo indivíduo, mesma semente (R20) (feito)
- [x] Desvio de Z1, score e usuários, 5 soluções x sementes (G1) (feito)
- [x] δ, κ, R calculados com o ruído medido (R02, R03) (feito)
- [x] População-alvo N com CVw medido (R02) (feito)
- [x] Convergência do replanejamento (R04) (feito)

## 1. Cenário (validação estática)

30 agentes ({'non-student': 15, 'student': 15}), saídas de casa entre 5.35 h e 6.95 h; saídas por faixa [30, 0, 0]; 53% vão ao mesmo destino (13 destinos distintos). Genes por faixa: [7, 6, 6]; em faixas sem nenhuma saída: 12 de 19.

| Verificação | OK? | Detalhe |
|---|---|---|
| agentes no plans | ✅ | 30 agentes |
| subpopulações têm estratégia no config | ✅ | plans ['non-student', 'student'] / config ['non-student', 'student'] |
| atividades têm parâmetros de score | ✅ | plans ['home', 'school'] / config ['flex', 'home', 'other', 'school', 'shop', 'work'] |
| links de casa/destino existem na rede | ✅ | todos |
| STM_INFO com dados | ✅ | {'stm_stop_routes.csv': 109, 'stm_stop_loading.csv': 18836} em scenario/STM_INFO |
| só modo pt nos legs | ✅ | {'pt': 30} |

## 2. Demanda por faixa, genes sem efeito (R01) e população-alvo (R02)

Embarques médios por faixa (baseline, 3 sementes): [30.0, 0.0, 0.0]; sem atendimento: 0.0 por execução.

| Linha | Embarques (média) | por faixa |
|---|---|---|
| line_0116 | 4.0 | [4.0, 0.0, 0.0] |
| line_0117 | 2.0 | [2.0, 0.0, 0.0] |
| line_0136 | 3.0 | [3.0, 0.0, 0.0] |
| line_0137 | 6.0 | [6.0, 0.0, 0.0] |
| line_013701 | 1.0 | [1.0, 0.0, 0.0] |
| line_0138 | 10.0 | [10.0, 0.0, 0.0] |
| line_0708 | 4.0 | [4.0, 0.0, 0.0] |

Genes sem efeito (linha, faixa): [['line_0116', 1], ['line_0116', 2], ['line_0117', 1], ['line_0117', 2], ['line_0136', 1], ['line_0136', 2], ['line_0137', 1], ['line_0137', 2], ['line_0138', 1], ['line_0138', 2], ['line_0708', 1], ['line_0708', 2]]. Com eles no mínimo viável, Z2 vai de 7592.7 km para 5103.3 km (32.8%) sem mexer em Z1.

CVw (desvio/média da espera por embarque) = 1.07. Para erro relativo de 5% na espera média com 95% de confiança: **N >= 1750 embarques**; hoje há 30 (erro relativo atual ≈ 38%). O cálculo mede a representatividade da amostra, não o ruído do simulador (seção 3).

## 3. Ruído entre sementes (G1)

| Solução | n | Z1 (min) | score | usuários | razão score | razão cobertura | R p/ score | R p/ cobertura |
|---|---|---|---|---|---|---|---|---|
| baseline | 10 | 2.55 ± 0.42 | -10.31 ± 0.44 | 30.0 ± 0.00 | 1.63 | 0.00 | 6 | 1 |
| n_max | 10 | 1.90 ± 0.20 | -9.72 ± 0.26 | 30.0 ± 0.00 | 1.16 | 0.00 | 3 | 1 |
| n_min | 10 | 5.29 ± 0.49 | -12.77 ± 0.58 | 30.0 ± 0.00 | 2.01 | 0.00 | 11 | 1 |
| sem_forte | 10 | 3.20 ± 0.62 | -14.89 ± 0.64 | 26.0 ± 0.00 | 2.19 | 0.00 | 13 | 1 |
| sem_fraca | 10 | 2.54 ± 0.41 | -10.30 ± 0.41 | 30.0 ± 0.00 | 1.55 | 0.00 | 6 | 1 |

Margens: score 0.52 (δ=0.05·|-10.31|); cobertura 1.50 usuário(s) (κ=0.95; resolução de 3.3 p.p. por usuário, tolera perder 1).

Tolerâncias mínimas para a baseline não ser rejeitada só por ruído (pior solução), com referência de 3 sementes:

| R (sementes por candidato) | δ mínimo | κ máximo | falsa rejeição da baseline (empírica) |
|---|---|---|---|
| 1 | 11.0% | 100.0% | 19.9% |
| 3 | 7.2% | 100.0% | 8.6% |
| 5 | 6.1% | 100.0% | 6.3% |

Resolução de Z1: com o sd agrupado de 0.45 min, a menor diferença detectável entre duas soluções é 1.78 min com R=1, 1.03 com R=3 e 0.80 com R=5 (poder 80%).
Números aleatórios comuns: correlação média da semente entre soluções 0.15 em Z1 (razão de variâncias da diferença 0.81; < 1 e correlação alta = comparar na mesma semente reduz o ruído).

## 4. Convergência do replanejamento (R04)

| variante | métrica | sd entre sementes (última it.) | (média 3 últimas) | (média 5 últimas) | sd dentro da execução (5 últimas) | ρ | estabiliza na it. |
|---|---|---|---|---|---|---|---|
| as_is | z1 | 0.285 | 0.226 | 0.263 | 0.262 | 0.92 | 26 |
| as_is | score | 0.348 | 0.327 | 0.321 | 0.379 | 1.09 | 10 |
| as_is | users | 0.000 | 0.000 | 0.000 | 0.000 | — | 2 |
| cut80 | z1 | 0.176 | 0.164 | 0.225 | 0.210 | 1.19 | 24 |
| cut80 | score | 0.514 | 0.270 | 0.222 | 0.330 | 0.64 | 2 |
| cut80 | users | 0.000 | 0.000 | 0.000 | 0.000 | — | 2 |

Regra: escolhe-se o corte de inovação se reduz o sd entre sementes a <= 80% do original; lastIteration = 1,2 × iteração de estabilização; média das últimas 5 iterações se ρ >= 0,5. Resultado: variante **as_is**, lastIteration ≈ 31 (o template usa 10; o estudo rodou 31 iterações), média das últimas 5.

⚠ a série não estabiliza com folga dentro das 31 iterações estudadas: aumente --conv-iterations antes de fixar lastIteration.

Parâmetro de inovação confirmado no output_config.xml.

## 5. Tempo e custo (G3)

Por simulação (relógio, sob o paralelismo usado): mediana 0.2 s, P90 0.2 s, máximo 0.2 s (50 simulações). Custo efetivo (relógio ÷ simulações novas): 0.2 s.

| Plano | Horas de relógio |
|---|---|
| completo (3 alg × 30 exec × 1000 sim) | 4 |
| realista (3 alg × 10 exec × 400 sim) | 1 |

Cada JVM usa ~8 GB (-Xmx): confirme a memória antes de subir --workers.

## 6. Valores calculados para fixar na P2

- Sementes por candidato (R): 13 (média de 13 sementes por candidato).
- Com R=1 e referência de 3 sementes: δ >= 11.0% (hoje 5.0%) e κ <= 100.0% (hoje 95.0%).
- População-alvo: N >= 1750 embarques com CVw=1.07 (hoje 30).
- Convergência: variante as_is, lastIteration ≈ 31, média das últimas 5.

## 7. O que fazer agora

1. G1 falha: ou R=13 sementes por candidato, ou δ >= 11.0% e κ <= 100.0% com R=1, ou mais agentes (N acima). Decida e fixe no EvalConfig.
2. R01 confirmado: decida (a) demanda de dia inteiro ou (b) escopo restrito à faixa com demanda, e declare no texto.
3. Se tudo estiver decidido: fechar o portão G1 e seguir para a P2 (R01, R05, R06, R07, R08, R13).
