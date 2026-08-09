# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "marimo>=0.23.3",
#     "matplotlib>=3.11.1",
#     "pandas>=3.0.3",
#     "scikit-learn>=1.9.0",
# ]
# ///

import marimo

__generated_with = "0.23.16"
app = marimo.App()


@app.cell
def _():
    # Импортируем модуль os — он нужен для работы с операционной системой:
    # создание папок, проверка существования файлов, объединение путей.
    import os

    # Импортируем модуль tarfile — он позволяет распаковывать архивы .tgz (сжатые tar-файлы).
    import tarfile

    # Импортируем подмодуль request из модуля urllib — он нужен для скачивания файлов из интернета.
    import urllib.request

    # Это корневой URL, откуда будут скачиваться данные. 
    # Обратите внимание: в конце стоит слеш, чтобы правильно объединять с путями.
    DOWNLOAD_ROOT = "https://raw.githubusercontent.com/ageron/handson-ml/master/"

    # PROJECT_ROOT — это абсолютный путь к папке вашего проекта.
    # r перед строкой означает "сырая" строка (raw) — тогда обратные слеши не нужно экранировать.
    PROJECT_ROOT = r"D:\Университет\Data Science\projects\ML_Project_Housing_California"

    # HOUSING_PATH — это полный путь к папке, куда будут сохраняться данные о жилье.
    # os.path.join() объединяет части пути с правильными разделителями для вашей ОС (Windows — \).
    HOUSING_PATH = os.path.join(PROJECT_ROOT, 'datasets', 'housing')

    # HOUSING_URL — это полный интернет-адрес архива с данными.
    # Мы склеиваем корневой URL и относительный путь к архиву внутри репозитория.
    HOUSING_URL = DOWNLOAD_ROOT + 'datasets/housing/housing.tgz'

    # Определяем функцию для скачивания и распаковки данных.
    # Параметры имеют значения по умолчанию — если не указать свои, будут использоваться глобальные.
    def fetch_housing_data(housing_url=HOUSING_URL, housing_path=HOUSING_PATH):
        # Проверяем, существует ли папка, куда будем сохранять данные.
        # os.path.isdir() возвращает True, если папка существует.
        if not os.path.isdir(housing_path):
            # Если папки нет — создаём её вместе со всеми промежуточными папками (parents).
            # os.makedirs() создаёт все недостающие папки по указанному пути.
            os.makedirs(housing_path)

        # Формируем полный путь к файлу архива .tgz внутри папки housing_path.
        tgz_path = os.path.join(housing_path, 'housing.tgz')

        # Скачиваем файл из интернета (по адресу housing_url) и сохраняем его в tgz_path.
        # urllib.request.urlretrieve() делает HTTP-запрос и сохраняет ответ в файл.
        urllib.request.urlretrieve(housing_url, tgz_path)

        # Открываем скачанный tar-архив для чтения.
        # Конструкция with ... as ... гарантирует, что файл будет правильно закрыт после выхода из блока.
        with tarfile.open(tgz_path) as housing_tgz:
            # Извлекаем все файлы из архива в указанную папку (path=housing_path).
            # Если не указать path, распакуется в текущую директорию.
            housing_tgz.extractall(path=housing_path)
        # Здесь архив автоматически закрывается (благодаря with).
    return HOUSING_PATH, fetch_housing_data, os


@app.cell
def _(HOUSING_PATH, fetch_housing_data, os):
    import pandas as pd

    # Вызываем нашу функцию, чтобы скачать и распаковать данные.
    # Без этого вызова файл housing.csv не появится на диске, и следующий шаг выдаст ошибку.
    fetch_housing_data()

    # Определяем функцию для загрузки данных из CSV-файла в объект DataFrame (таблицу pandas).
    def load_housing_data(housing_path=HOUSING_PATH):

        # Формируем полный путь к CSV-файлу, который лежит внутри папки housing_path.
        csv_path = os.path.join(housing_path, 'housing.csv')

        # Читаем CSV-файл с помощью pandas.read_csv() и возвращаем полученный DataFrame.
        return pd.read_csv(csv_path)

    # Вызываем функцию загрузки, результат (DataFrame) сохраняем в переменную housing.
    housing = load_housing_data()

    # Метод head() показывает первые 5 строк таблицы — это удобно, чтобы быстро посмотреть на данные.
    # Если не передать число, по умолчанию покажет 5 строк.
    housing.head()
    return housing, pd


@app.cell
def _(housing):
    housing.info()
    return


@app.cell
def _(housing):
    housing['ocean_proximity'].value_counts()
    return


@app.cell
def _(housing):
    housing.describe()
    return


@app.cell
def _(housing):
    import matplotlib.pyplot as plt
    housing.hist(bins=50, figsize=(20,15))
    plt.show() 
    return


@app.cell
def _(housing, pd):
    import numpy as np

    housing['income_cat'] = pd.cut(housing['median_income'],
    bins=[0., 1.5, 3.0, 4.5, 6., np.inf], 
    labels=[1, 2, 3, 4, 5])

    housing['income_cat'].hist()
    return


@app.cell
def _(housing):
    # ШАГ 1: Импорт инструмента
    from sklearn.model_selection import StratifiedShuffleSplit
    # StratifiedShuffleSplit - умное разбиение, которое сохраняет пропорции групп

    # ШАГ 2: Настройка параметров разбиения
    split = StratifiedShuffleSplit(
        n_splits=1,          # Сколько раз создавать разбиение (1 = один раз)
        test_size=0.2,       # Доля тестовой выборки (20%)
        random_state=42      # Зерно для генератора случайных чисел (чтобы результат был всегда одинаковым)
    )

    # ШАГ 3: Выполнение разбиения
    for train_index, test_index in split.split(
        housing,              # Данные для разбиения
        housing['income_cat'] # Признак, по которому группируем для стратификации
    ):
        # train_index - номера строк, которые попадут в обучающую выборку
        # test_index - номера строк, которые попадут в тестовую выборку
    
        # Создаем обучающий набор: берем строки из housing по индексам train_index
        strat_train_set = housing.loc[train_index]
    
        # Создаем тестовый набор: берем строки из housing по индексам test_index
        strat_test_set = housing.loc[test_index]

    # ШАГ 4: Проверка результата
    # Считаем, сколько объектов каждой категории попало в тест
    counts = strat_test_set['income_cat'].value_counts()
    # Например: категория 3 - 3505 объектов, категория 2 - 3188 и т.д.

    # Делим на общее количество в тестовой выборке, чтобы получить доли
    proportions = counts / len(strat_test_set)
    # Например: категория 3 - 35.05%, категория 2 - 31.88% и т.д.

    # Выводим результат на экран
    proportions
    return strat_test_set, strat_train_set


@app.cell
def _(strat_test_set, strat_train_set):
    # Теперь нужно удалить атрибут income_cat, 
    # чтобы возвратить данные в первоначальное состояние

    for set_ in (strat_train_set, strat_test_set):
        set_.drop('income_cat', axis=1, inplace=True)
    return


@app.cell
def _(strat_train_set):
    housing_train= strat_train_set.copy()
    return (housing_train,)


@app.cell
def _(housing_train):
    housing_train.plot(kind='scatter', x='longitude', y='latitude')
    return


if __name__ == "__main__":
    app.run()
