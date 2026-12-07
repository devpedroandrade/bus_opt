#!/usr/bin/env bash
# Apaga todos os resultados, menos runs_mock/. Mantém runs/ (vazia) e o código.
set -e
cd "$(dirname "$0")"
find . -maxdepth 1 -type d -name 'run*' ! -name runs ! -name runs_mock -exec rm -rf {} +
mkdir -p runs && find runs -mindepth 1 -delete
git ls-files -z -- 'run*' | xargs -0 -r git rm --cached -q    # tira do Git; runs_mock continua no disco
grep -qxF '/run*/' .gitignore || printf '/run*/\n' >> .gitignore
echo "limpo. Falta só: git add -A && git commit -m 'Limpa resultados' && git push"
