# PolySAS

Полимерный генератор PoGE/GPT-2, экспертные оценки синтетической реалистичности
и эксперименты с LLM-as-judge.

## Эксперименты

- [Награда, обучение и протокол оценки](docs/llm_judge_experiments.md):
  GRPO/PPO/DPO, четыре полезности, веса 20/35/20/25%, независимый аудит Qwen.
- [Итоговый пилот](experiments/polymer_rl_judge/pilot_results/REPORT.md):
  13 условий и исходный prior, по 64 структуры, seed обучения 42.
- [Исходная и архивные модели](experiments/polymer_rl_judge/model_comparison_seed424242/REPORT.md):
  свежая генерация с общим seed 424242, оценки и разнообразие.
- [Few-shot](experiments/polymer_fewshot/README.md):
  экспертный тест, exact match и допуски ±1/±2, три порядка демонстраций.
- [Дистилляция и grouped cross-validation](experiments/polymer_distillation/README.md):
  2000 LLM-меток, лёгкие классификаторы, признаки и кривая обучения.

Метрики LLM-судей не подтверждают лабораторный синтез. Основной пилот
выполнен с одним seed; у нового weighted GRPO Qwen score снизился с 0,611
до 0,302 на свежей генерации. Устойчивый победитель пока не установлен.

## Подготовка

```sh
git submodule update --init --recursive
python -m pip install -r requirements_experiments.txt
python -m unittest discover -s experiments/polymer_rl_judge -p 'test_reward.py'
```

PoGE tokenizer и prior нужны в `poge/data/`; их веса и большие наборы данных
не добавлены в эту ветку. Настройте пути серверов/SSH/file queue под свою
среду. API-ключи задаются переменными окружения.

В результатах RL сохранены итоговые SMILES, структурированные оценки судей,
метрики, конфигурации и журналы шагов без секретов. Для дистилляции приложены
2000 успешных структурированных меток без исходных API-ответов. Служебные
очереди, логи запросов, веса и кэши исключены из Git.
