#!/usr/bin/env bash
# Apaga resultados acumulados em runs/ (e opcionalmente outras pastas run* com --all).
# Uso:
#   ./limpar_resultados.sh --yes          # limpa apenas runs/
#   ./limpar_resultados.sh --yes --all    # limpa runs/ e demais pastas run* (exceto runs_mock/)
set -euo pipefail
cd "$(dirname "$0")"

YES=0
ALL=0
for arg in "$@"; do
  case "$arg" in
    -y|--yes) YES=1 ;;
    --all)    ALL=1 ;;
    -h|--help)
      sed -n '2,6p' "$0"
      exit 0
      ;;
    *) echo "Opção desconhecida: $arg (use --yes, --all ou --help)" >&2; exit 2 ;;
  esac
done

if [ "$YES" -ne 1 ]; then
  echo "ATENÇÃO: esta ação removerá resultados em runs/$([ "$ALL" -eq 1 ] && echo ' e pastas run* (exceto runs_mock/)')."
  read -r -p "Confirmar limpeza? [s/N] " resp
  case "$resp" in
    s|S|sim|SIM|y|Y) ;;
    *) echo "Cancelado."; exit 0 ;;
  esac
fi

if [ "$ALL" -eq 1 ]; then
  find . -maxdepth 1 -type d -name 'run*' ! -name runs ! -name runs_mock -exec rm -rf {} +
fi
mkdir -p runs && find runs -mindepth 1 -delete
git ls-files -z -- 'run*' | xargs -0 -r git rm --cached -q
grep -qxF '/run*/' .gitignore || printf '/run*/\n' >> .gitignore
echo "Limpeza concluída."
