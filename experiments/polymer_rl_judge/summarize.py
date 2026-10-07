"""Readable comparison of completed generator arms, including independent judge."""
import csv
import json
import sys
from pathlib import Path


def summarize(base):
    status=json.loads((base/'status.json').read_text());rows=[]
    config=json.loads((base/'config.json').read_text()) if (base/'config.json').exists() else {}
    training=config.get('train_judge','deepseek/deepseek-v4.1-flash')
    auditor=config.get('audit_judge','qwen/qwen3.8-flash')
    prior=status.get('prior_baseline',{}).get('metrics',{}).get('audit',{})
    for name,result in status.items():
        if result['status']!='complete':continue
        metrics=result['metrics'];row={'arm':name,'n':metrics['n'],'valid':metrics['valid_fraction'],'unique':metrics['unique_fraction']}
        for role in ['train','audit']:
            r=metrics[role]
            for key in ['mean_reward','sum_reward','weighted_reward','strict_feasibility_rate']:row[role+'_'+key]=r[key]
            for i,value in enumerate(r['per_question_utility'],1):row[role+'_q'+str(i)]=value
        if prior:row['audit_strict_delta_vs_prior']=row['audit_strict_feasibility_rate']-prior['strict_feasibility_rate']
        rows.append(row)
    rows.sort(key=lambda r:r['audit_strict_feasibility_rate'],reverse=True)
    if rows:
        with (base/'comparison.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    text=['# PoGE: GRPO / PPO / DPO с LLM-as-judge','',
          f'{training} задаёт награду обучения; {auditor} оценивает те же итоговые структуры, не видя метода или профиля. Веса Q1/Q2/Q3/Q4: 20%/35%/20%/25%; Q5 — только категориальная причина отказа.',
          'Метрики награды и строгой реалистичности включают все генерации: недопустимые SMILES дают 0. Строгое условие: Q1/Q2/Q4 ≤2, Q3 ≤3, Q5=1.', '',
          f'| Условие | N | Валидные | Уникальные | {training} взвешенная | {auditor} взвешенная | Аудитор: строгое условие |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        text.append('| '+r['arm']+' | '+str(r['n'])+' | '+' | '.join(f'{r[k]:.1%}' for k in ['valid','unique','train_weighted_reward','audit_weighted_reward','audit_strict_feasibility_rate'])+' |')
    text+=['','## Проверка критериев отдельно','',
           'GRPO q1/q2/q3/q4 показывает, как максимизация одного критерия меняет независимые оценки остальных. В таблице средняя полезность, включая нули за недопустимые генерации.', '',
           '| Условие | Аудитор Q1 | Аудитор Q2 | Аудитор Q3 | Аудитор Q4 |',
           '|---|---:|---:|---:|---:|']
    for r in rows:
        if r['arm'].startswith('grpo_q') or r['arm']=='prior_baseline':
            text.append('| '+r['arm']+' | '+' | '.join(f'{r["audit_q"+str(i)]:.1%}' for i in range(1,5))+' |')
    text+=['','Это пилот одного seed и небольших выборок. Различия не являются статистически подтверждённым превосходством метода или доказательством оптимальности весов.',
           'Оценка вторым LLM не подтверждает лабораторный синтез. Чтобы говорить о синтетической значимости, нужна новая экспертная проверка сэмплов, затем повторные seeds для выбранных условий.',
           'Сумма и среднее имеют одинаковое ранжирование; их различие проверяет масштаб награды. Все пять ответов, включая Q5 и неуверенность, находятся в audited_sample.jsonl и audit_metrics.json каждого условия.']
    (base/'REPORT.md').write_text('\n'.join(text)+'\n')
    print('REPORT_READY',base/'REPORT.md',flush=True)


if __name__=='__main__':summarize(Path(sys.argv[1]))
