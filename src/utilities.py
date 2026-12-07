import json
from typing import Any
from pathlib import Path


def read_json(file_path: str) -> Any:
    # add error throwing
    with open(file_path, 'r', encoding='utf-8') as file:
        return json.load(file)


def check_directory(file_path: str | Path) -> None:
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)


def write_json(data: Any, file_path: str | Path) -> str:
    check_directory(file_path)

    print(data)
    with open(file_path, 'w', encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.write('\n')
