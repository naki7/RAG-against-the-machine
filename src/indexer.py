from pathlib import Path
from typing import Any
import json
from tqdm import tqdm


def check_directory(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def write_index(chunks: Any, path: str | Path) -> None:
    check_directory(path)
    final_chunk = chunks[-1][-1]

    with open(path, 'w', encoding="utf-8") as file:
        file.write('[\n')
        for file_type in chunks:
            for doc in file_type:
                json.dump(doc, file, indent=2)
                if doc != final_chunk:
                    file.write(',\n')
                else:
                    file.write('\n')
        file.write(']')


def file_organizer(files: list[Any], file_type: str) -> dict[str, str]:
    stringafied = [str(file) for file in files]
    result = {}

    for file in tqdm(stringafied, f"Ingesting {file_type} files"):
        with open(file, 'r', encoding='utf-8') as text:
            temp = text.read()
        result[file] = temp

    return result


def ingest() -> dict[str, Any]:
    results = {}
    source: Path = Path('./data/raw/')
    md_files = list(source.glob('**/*.md'))
    py_files = list(source.glob('**/*.py'))
    txt_files = list(source.glob('**/*.txt'))

    results['md'] = file_organizer(md_files, "md")
    results['py'] = file_organizer(py_files, "py")
    results['txt'] = file_organizer(txt_files, "txt")

    return results


def md_chunker(content: str, size: int) -> int:
    in_section = False
    section_levels = {}
    curr_level = 0
    i = 0

    for char in content:
        if in_section is True:
            if char == '#':
                curr_level += 1
            else:
                if section_levels.get(curr_level) is None:
                    section_levels[curr_level] = [0, 0]
                elif section_levels[curr_level][0] == 1:
                    section_levels[curr_level][1] = i - curr_level
                section_levels[curr_level][0] += 1
                in_section = False
                curr_level = 0
        elif char == '#':
            in_section = True
            curr_level = 1
        i += 1

    if len(section_levels) == 0:
        return size
    elif section_levels.get(1) is not None:
        if section_levels[1][0] > 1:
            return section_levels[1][1]

    return size


def py_chunker(content: str, size: int) -> int:
    type_levels = {}
    state = []
    end_positions = {}
    i = 0

    for char in content:
        if char == 'c':
            if content[i: i + 5] == 'class':
                if type_levels.get('class') is None:
                    type_levels['class'] = [0, 0]
                type_levels['class'][0] += 1
                state.append('class')
        elif char == 'd':
            if content[i: i + 3] == 'def':
                if type_levels.get('func') is None:
                    type_levels['func'] = [0, 0]
                type_levels['func'][0] += 1
                state.append('func')
        elif char == '{':
            if len(state) == 0:
                state.append('inline')
                type_levels['inline'] = [1, 0]
            type_levels[state[-1]][1] += 1
        elif char == '}':
            if len(state) > 0:
                type_levels[state[-1]][1] -= 1
                if type_levels[state[-1]][1] == 0:
                    if type_levels[state[-1]][0] == 1:
                        end_positions[state[-1]] = i
                    state.pop()
        i += 1

    if end_positions.get('class') is not None:
        return i
    elif end_positions.get('func') is not None:
        return i

    return size


def txt_chunker(raw_data: str, size: int) -> int:
    i = size - 1

    while raw_data[i - 1: i] != '\n' and i > 1:
        i -= 1
    if raw_data[i - 1: i] == '\n':
        return i
    else:
        return len(raw_data)


def main_chunker(file_type: str, raw_data: list[str, str],
            size: int) -> dict[str, Any]:
    results = []
    path = raw_data[0]
    remaining_content = raw_data[1]
    start_i = 0
    if len(remaining_content) < size:
        size = len(remaining_content)
    chunk_len = size

    while len(remaining_content) > 0:
        window = remaining_content[: size]
        chunk_len = 0
        if file_type == 'md':
            chunk_len = md_chunker(window, size)
        elif file_type == 'py':
            chunk_len = py_chunker(window, size)
        elif file_type == 'txt':
            chunk_len = txt_chunker(window, size)
        if len(remaining_content) < size and size <= chunk_len:
            chunk_len = len(remaining_content)
        buffer_i = 0
        if start_i > 0:
            buffer_i = 1
        results.append({
                'path': path,
                'content': window[:chunk_len],
                'start_i': start_i + buffer_i,
                'end_i': start_i + chunk_len
            })
        remaining_content = remaining_content[chunk_len:]
        start_i += chunk_len

    return results


def indexer(size: int) -> None:
    raw_data = ingest()
    chunks = []
    if raw_data.get('md') is not None:
        for file in tqdm(raw_data['md'], "chunking md files"):
            chunks.append(main_chunker('md', [file, raw_data['md'][file]], size))
    if raw_data.get('py') is not None:
        for file in tqdm(raw_data['py'], "chunking py files"):
            chunks.append(main_chunker('py', [file, raw_data['py'][file]], size))
    if raw_data.get('txt') is not None:
        for file in tqdm(raw_data['txt'], "chunking txt files"):
            chunks.append(main_chunker('txt', [file, raw_data['txt'][file]], size))
    write_index(chunks, './data/processed/index.json')
