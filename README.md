# 🏪 Store Sales — Time Series Forecasting

## Описание проекта
Проект по прогнозированию продаж магазинов (Store Sales) на основе данных Corporación Favorita (Kaggle).

**Задача:** предсказать продажи на 2–3 недели вперёд для 54 магазинов и 33 товарных категорий.

## 📊 Данные
- **train.csv** — основной датасет (~3 млн строк)
- **test.csv** — данные для предсказания (~1 млн строк)
- **stores.csv** — информация о магазинах
- **oil.csv** — цены на нефть
- **holidays_events.csv** — календарь праздников

## 🧠 Признаки
- Временные: год, месяц, день, день недели, квартал
- Лаги: продажи за 1, 7, 14, 28 дней
- Скользящие средние: за 7, 14, 30 дней
- Новые признаки: разница продаж, отношение продаж, стандартное отклонение
- Категориальные: family, city, state, type

## 🛠️ Модели
| Модель | RMSE (валидация) |
|--------|------------------|
| LightGBM | 0.5376 🏆 |
| Voting (XGB + LGB) | 0.5534 |
| XGBoost | 0.6052 |

## 📁 Структура проекта
📁 store-sales/
├── store_sales.py # основной код
├── train.csv # данные (Kaggle)
├── test.csv # данные (Kaggle)
├── stores.csv # данные (Kaggle)
├── oil.csv # данные (Kaggle)
├── holidays_events.csv # данные (Kaggle)
├── README.md # описание проекта
└── requirements.txt # зависимости


## 🚀 Запуск проекта
```bash
pip install -r requirements.txt
python store_sales.py


👤 Автор
Abdulla - https://github.com/Arthos761