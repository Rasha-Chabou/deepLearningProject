# Chronos corregido

Versión corregida del pipeline de Chronos de Elsa (`scripts/chronos_experiments.py`, que se deja intacto).

## Qué se corrige
1. **Contexto alineado por fecha.** `pairs["i"]` es el número de TLE del objeto, no la fila de la serie diaria. El original cortaba el contexto por fila, así que acababa hasta ~2 semanas antes del TLE de partida. Ahora: días anteriores al día del TLE ancla + el residuo del propio TLE ancla.
2. **Sin fuga a validación.** Al entrenar, la ventana objetivo de 64 días se corta en el último día de train (20 dic 2024); lo posterior va como NaN y Chronos lo ignora en la loss.
3. **Del pronóstico al error de Δt días.** Chronos pronostica los 7 residuos diarios siguientes (mediana de 20 muestras) y una regresión ridge por componente y horizonte, ajustada solo con train, los convierte en el error a Δt días. También se da el mapeo original (valor en el paso Δt × y_std) como referencia.

## Ficheros
- `chronos_fixed.py`: script (zero-shot, LoRA o full fine-tuning). Ejemplos:
  - `python chronos_corregido/chronos_fixed.py --model amazon/chronos-t5-small`
  - `python chronos_corregido/chronos_fixed.py --model amazon/chronos-t5-small --lora 64 --data-frac 0.1 --epochs 3`
- `chronos_fixed_kaggle.ipynb`: lo ejecuta en Kaggle (GPU T4) y compara con el LLM y el Transformer en el mismo test.
- `resultados_zeroshot_cpu.csv`: zero-shot Chronos-T5 small calculado en CPU (1 500 anclas de train para el mapeo).

## Resultado (test, 20 objetos, RMSE 3D)
| Modelo | 3D (km) | sin 56755 | N (km) |
|---|---|---|---|
| SGP4 sin corregir | 62.52 | 38.73 | 0.37 |
| Chronos zero-shot, mapeo original | 64.32 | 39.54 | 0.35 |
| Chronos zero-shot, corregido | 63.22 | 39.17 | 0.18 |
| (pipeline original de Elsa, contexto desfasado) | 61.47 | – | 0.35 |
