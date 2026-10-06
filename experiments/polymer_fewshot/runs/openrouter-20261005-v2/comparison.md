# OpenRouter: оценивание полимеров

Одинаковый тест, 21 структура; accuracy усреднена по пяти вопросам. Ничьи экспертов исключены из hard metrics.
Размеры few-shot используют три вложенных порядка; zero-shot вычислен один раз.

| Модель | Примеров | Порядков | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| deepseek/deepseek-v4.1-flash | 0 | 1 | 28.4% | 0.267 |
| deepseek/deepseek-v4.1-flash | 1 | 3 | 38.6% | 0.312 |
| deepseek/deepseek-v4.1-flash | 2 | 3 | 42.1% | 0.334 |
| deepseek/deepseek-v4.1-flash | 4 | 3 | 41.8% | 0.348 |
| deepseek/deepseek-v4.1-flash | 8 | 3 | 32.3% | 0.265 |
| deepseek/deepseek-v4.1-flash | 16 | 3 | 40.7% | 0.280 |
| deepseek/deepseek-v4.1-flash | 21 | 3 | 43.2% | 0.270 |
| qwen/qwen3.8-max-0902 | 0 | 1 | 35.8% | 0.309 |
| qwen/qwen3.8-max-0902 | 1 | 3 | 28.8% | 0.224 |
| qwen/qwen3.8-max-0902 | 2 | 3 | 29.1% | 0.260 |
| qwen/qwen3.8-max-0902 | 4 | 3 | 30.5% | 0.242 |
| qwen/qwen3.8-max-0902 | 8 | 3 | 44.2% | 0.337 |
| qwen/qwen3.8-max-0902 | 16 | 3 | 37.9% | 0.316 |
| qwen/qwen3.8-max-0902 | 21 | 3 | 38.6% | 0.278 |
| qwen/qwen3.8-flash | 0 | 1 | 20.0% | 0.173 |
| qwen/qwen3.8-flash | 1 | 3 | 22.8% | 0.190 |
| qwen/qwen3.8-flash | 2 | 3 | 30.2% | 0.282 |
| qwen/qwen3.8-flash | 4 | 3 | 33.3% | 0.282 |
| qwen/qwen3.8-flash | 8 | 3 | 37.5% | 0.337 |
| qwen/qwen3.8-flash | 16 | 3 | 40.4% | 0.355 |
| qwen/qwen3.8-flash | 21 | 3 | 37.5% | 0.344 |

Статус покрытия: [{"model": "deepseek/deepseek-v4.1-flash", "status": "complete", "valid": 399}, {"model": "qwen/qwen3.8-max-0902", "status": "complete", "valid": 399}, {"model": "qwen/qwen3.8-flash", "status": "complete", "valid": 399}]

Расход токенов и стоимость сохранены в usage.json по каждой модели. Бюджет reasoning задаётся через low для DeepSeek/Qwen Max и через 1024 токена для Qwen Flash; эти режимы не гарантированно эквивалентны.
