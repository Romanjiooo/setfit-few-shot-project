# Efficient Few-Shot Learning Without Prompts (SetFit)

Учебный проект по дисциплине NN второго семестра программы VK Education посвящён разбору статьи [Efficient Few-Shot Learning Without Prompts](https://arxiv.org/abs/2209.11055).
В статье представлен метод SetFit, позволяющий обучать классификатор текстов по небольшому количеству размеченных примеров каждого класса без использования промптов.
Обучение состоит из контрастивного дообучения Sentence Transformer на парах текстов и последующего обучения классификатора на полученных векторных представлениях.

## Вклад участников

| Участник | Часть работы | Материалы |
| --- | --- | --- |
| Мурысев Р.В. | Реализация SetFit на AG News, сравнение AdamW и Muon | [Baseline](murysev/setfit_baseline.ipynb), [Muon](murysev/setfit_muon.ipynb) |
| Чернев Н. | Классификация по центрам классов, сравнение с логистической регрессией | [Центры классов](chernev/setfit_centroids.ipynb) |
| Кравченко А. | Обучение на названиях рубрик и слияние весов SLERP | [Ветвь рубрик](kravchenko/setfit_label_branch_report.ipynb) |
