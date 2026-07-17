# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "marimo>=0.23.3",
#     "pandas>=3.0.3",
# ]
# ///

import marimo

__generated_with = "0.23.9"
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
    return


@app.cell
def _():
    # 92
    return


if __name__ == "__main__":
    app.run()
