# bus_opt: otimização multiobjetivo de linhas de ônibus com substituto neural

Código de apoio ao artigo. Estado atual: representação do indivíduo, decodificador
(genótipo -> XML do MATSim) e peças do avaliador. O MATSim ainda NÃO é chamado.

## Estrutura

```
src/individual.py   cromossomo (y, n): fenótipo, chave de cache (phenotype_key), validação
src/decoder.py      lê o schedule real; traduz (y, n) em transitSchedule.xml + transitVehicles.xml
src/evaluator.py    config por indivíduo, Z2 (distância da frota); reexporta phenotype_key
tools/extract_link_lengths.py   gera link_lengths.csv a partir da rede grande
tests/              testes (python -m pytest tests -q); make_scenario.py gera um cenário
                    sintético para os casos de borda (test_decoder_sintetico, test_evaluator)
scenario/           schedule.xml, vehicles.xml, config.xml da baseline
runs/               saídas geradas (uma pasta por indivíduo)
```

## Conceitos

* **Cromossomo** z = (y | n): `y` são L bits (linha ativa?), `n` é uma tabela L x H
  com o nº de ônibus por linha e faixa horária.
* **Genótipo x fenótipo**: o fenótipo é (y, n_eff) com `n_eff = y * n`. Linhas
  desativadas têm genes dormentes, que não afetam a simulação mas são preservados.
* **Semântica de n**: ônibus em operação. Frequência ∝ n, ciclo constante.
* **Regularização**: o decodificador espaça as partidas igualmente; a baseline de
  comparação deve ser `decode(encode(real))`, não o schedule real.
* **Z2** (distância da frota) é calculada exatamente a partir do schedule decodificado;
  só espera, score e passageiros sem PT precisam do MATSim (e do substituto).

## Uso mínimo

```python
from decoder import Baseline, decode, plan
from individual import Individual

base = Baseline("scenario/schedule.xml", "scenario/vehicles.xml")
y, n = base.encode_baseline()                 # genótipo equivalente à rede atual
ind = Individual(y, n); ind.validate(n_max=base.n_max)

decode(base, *ind.phenotype(), "runs/exemplo")   # escreve os dois XML
base.key(y, n, seed=4711)                        # chave de cache (ignora dormentes e genes sem máscara)
```

## Decisões de modelagem em aberto (ver Config em decoder.py)

* Faixas horárias (padrão 0-9h, 9-16h, 16-24h) e fator de n_max (1,5x o observado).
* Tipo de veículo único por linha (o dominante), apesar de haver `onibus` e `carrinho`.
* Veículos compartilhados entre linhas na realidade são independentes por linha aqui.
* Linhas sem serviço numa faixa (ex.: 013701 após 9h) não têm gene (`mask`).
* Sentido sem viagens numa faixa (ex.: só ida das 9h às 16h): o decodificador não gera partidas
  nesse sentido (`Baseline.dirs_h`); `c0` e a janela usam só os sentidos que operam.
* Os veículos são independentes por faixa (`linha_h_b`): a frota decodificada é a SOMA dos `n`
  nas faixas, não o máximo. Isso não muda Z2 nem a simulação, mas muda a leitura de "n = frota"
  e da mutação de transferência. Decidir antes de fechar o artigo.
* Chave de cache: `Baseline.key(y, n, seed)` inclui a máscara e o `fingerprint` do cenário
  (schedule + veículos + Config); use sempre ela (ou `phenotype_key` com `mask` e `tag`) em cache de disco.
* `write_config(..., overwrite_files="deleteDirectoryIfExists")` permite reexecutar um indivíduo
  na mesma pasta; confira o nome do parâmetro na sua versão do MATSim.
