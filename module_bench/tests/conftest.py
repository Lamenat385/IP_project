"""Общие фикстуры офлайн-тестов ``module_bench``."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

DATASET_PATH = MODULE_ROOT / "data" / "tasks.jsonl"

SAMPLE_CLEANED_MD = """# практикум_0002

<!-- source: практикум_по_высшей_математике__0002__abc.pdf -->

## 1.1. Множества и операции над ними

Множество — совокупность различимых объектов. Операции над множествами: объединение A ∪ B, пересечение A ∩ B, разность A ∖ B. Объединение содержит все элементы, входящие хотя бы в одно множество. Пересечение содержит общие элементы. Разность A ∖ B содержит элементы A, не входящие в B. Законы де Моргана связывают дополнение объединения и пересечения.

## 1.4. Предел и непрерывность

Предел функции в точке определяется по Коши через ε и δ. При вычислении пределов встречаются неопределённости 0/0, ∞/∞, 0·∞, ∞−∞ и 1^∞. Неопределённость 0/0 раскрывается разложением числителя и знаменателя на множители и сокращением. Правило Лопиталя применяется к неопределённостям 0/0 и ∞/∞. Второй замечательный предел раскрывает неопределённость 1^∞. Функция непрерывна в точке, если её предел равен значению функции.

# практикум_0005

<!-- source: практикум_по_высшей_математике__0005__def.pdf -->

## 3.4.1. Эллипс

Эллипс — кривая второго порядка, множество точек, для которых сумма расстояний до двух фокусов постоянна. Каноническое уравнение эллипса x²/a² + y²/b² = 1, где a > b > 0. Фокусы расположены на оси Ox в точках (±c; 0), c² = a² − b². Эксцентриситет эллипса ε = c/a < 1. Директрисы эллипса имеют уравнения x = ±a/ε.

## 3.4.2. Гипербола

Гипербола — кривая второго порядка, модуль разности расстояний до фокусов постоянен. Каноническое уравнение x²/a² − y²/b² = 1. Фокусы (±c; 0), c² = a² + b². Асимптоты гиперболы y = ±(b/a)x. Эксцентриситет гиперболы ε = c/a > 1.

## 3.5. Прямая и плоскость в пространстве

Плоскость задаётся общим уравнением Ax + By + Cz + D = 0 с нормальным вектором n = (A; B; C). Расстояние от точки до плоскости вычисляется по формуле |Ax0 + By0 + Cz0 + D|/|n|. Прямая в пространстве задаётся каноническими уравнениями с направляющим вектором s. Угол между прямой и плоскостью находится через sin φ = |s·n|/(|s||n|).
"""


@pytest.fixture()
def dataset_path() -> Path:
    return DATASET_PATH


@pytest.fixture()
def sample_cleaned(tmp_path: Path) -> Path:
    path = tmp_path / "cleaned.md"
    path.write_text(SAMPLE_CLEANED_MD, encoding="utf-8")
    return path


@pytest.fixture()
def sample_db(tmp_path: Path) -> Path:
    path = tmp_path / "knowledge.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE records(uid TEXT PRIMARY KEY, label TEXT NOT NULL, summary TEXT NOT NULL, text TEXT NOT NULL);
        CREATE TABLE nodes(node_id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL);
        CREATE TABLE node_records(node_id INTEGER NOT NULL, uid TEXT NOT NULL);
        CREATE VIRTUAL TABLE records_fts USING fts5(
            uid UNINDEXED, summary, text,
            tokenize='unicode61 remove_diacritics 2'
        );
        """
    )
    records = [
        (
            "uid-ellipse",
            "факт",
            "Каноническое уравнение эллипса",
            "Эллипс x²/a² + y²/b² = 1, фокусы (±c; 0), c² = a² − b², эксцентриситет ε = c/a < 1.",
        ),
        (
            "uid-limit",
            "умение",
            "Раскрытие неопределённости 0/0",
            "Разложить числитель и знаменатель на множители, сократить общий множитель и подставить предел.",
        ),
        (
            "uid-plane",
            "закон",
            "Расстояние от точки до плоскости",
            "Расстояние от точки M до плоскости Ax + By + Cz + D = 0 равно |Ax0 + By0 + Cz0 + D|/√(A²+B²+C²).",
        ),
    ]
    for uid, label, summary, text in records:
        conn.execute("INSERT INTO records(uid, label, summary, text) VALUES(?, ?, ?, ?)", (uid, label, summary, text))
        conn.execute("INSERT INTO records_fts(uid, summary, text) VALUES(?, ?, ?)", (uid, summary, text))
    conn.execute("INSERT INTO nodes(title) VALUES('Эллипс, гипербола и парабола')")
    conn.execute("INSERT INTO node_records(node_id, uid) VALUES(1, 'uid-ellipse')")
    conn.execute("INSERT INTO nodes(title) VALUES('Пределы')")
    conn.execute("INSERT INTO node_records(node_id, uid) VALUES(2, 'uid-limit')")
    conn.execute("INSERT INTO nodes(title) VALUES('Плоскость в пространстве')")
    conn.execute("INSERT INTO node_records(node_id, uid) VALUES(3, 'uid-plane')")
    conn.commit()
    conn.close()
    return path
