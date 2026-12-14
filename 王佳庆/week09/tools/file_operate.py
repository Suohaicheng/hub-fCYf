import os
from pathlib import Path
from typing import Optional, Dict, Any


def list_files(
    # directory: str = ".agent_operate_dir",
    recursive: bool = False,
    include_hidden: bool = False,
    max_depth: Optional[int] = None
) -> Dict[str, Any]:
    """
    查看指定目录下的文件列表。

    Args:
        recursive: 是否递归列出子目录，默认False
        include_hidden: 是否包含隐藏文件，默认False
        max_depth: 递归最大深度，None表示无限制

    Returns:
        {"ok": bool, "content": str}
    """
    result = {"ok": False, "content": ""}

    directory = "agent_operate_dir"
    try:
        base_path = Path(directory).resolve()

        if not base_path.exists():
            result.update(
                ok=False,
                content=f"目录不存在: {directory}"
            )
            return result

        if not base_path.is_dir():
            result.update(
                ok=False,
                content=f"路径不是目录: {directory}"
            )
            return result

        files = []
        dirs = []

        def _scan(path: Path, current_depth: int = 0):
            if max_depth is not None and current_depth > max_depth:
                return

            try:
                entries = sorted(path.iterdir(), key=lambda x: x.name)
            except PermissionError:
                return

            for entry in entries:
                if not include_hidden and entry.name.startswith('.'):
                    continue

                rel_path = str(entry.relative_to(base_path))

                if entry.is_dir():
                    dirs.append(rel_path)
                    if recursive:
                        _scan(entry, current_depth + 1)
                else:
                    try:
                        size = entry.stat().st_size
                    except OSError:
                        size = 0
                    files.append({
                        "path": rel_path,
                        "size": size,
                        "name": entry.name
                    })

        _scan(base_path)
        content_str = f"扫描目录 {directory} 成功，共找到 {len(files)} 个文件，{len(dirs)} 个目录。"
        if len(files) > 0:
            content_str += f"\n文件列表：\n{files}"
        if len(dirs) > 0:
            content_str += f"\n目录列表：\n{dirs}"

        result.update(
            ok=True,
            content=content_str
        )
        return result

    except Exception as e:
        result.update(
            ok=False,
            content=f"扫描目录时出错: {str(e)}"
        )
        return result


def read_file(
    file_path: str,
    max_size: int = 1024 * 1024,  # 默认最大1MB
    encoding: str = "utf-8",
    start_line: Optional[int] = None,
    end_line: Optional[int] = None
) -> Dict[str, Any]:
    """
    读取指定文件的内容。

    Args:
        file_path: 文件路径
        max_size: 最大读取字节数，防止读取过大文件
        encoding: 文件编码
        start_line: 起始行号（从1开始），None表示从头读取
        end_line: 结束行号（包含），None表示读到末尾

    Returns:
        {"ok": bool, "content": str, "data": dict | None}
    """
    result = {"ok": False, "content": "", "data": None}

    try:
        path = Path(file_path).resolve()

        if not path.exists():
            result.update(
                ok=False,
                content=f"文件不存在: {file_path}"
            )
            return result

        if not path.is_file():
            result.update(
                ok=False,
                content=f"路径不是文件: {file_path}"
            )
            return result

        file_size = path.stat().st_size

        if file_size > max_size:
            result.update(
                ok=False,
                content=f"文件过大 ({file_size} 字节), 超过限制 {max_size} 字节",
                data={"file_size": file_size}
            )
            return result

        # 二进制文件检测（简单判断）
        with open(path, 'rb') as f:
            head = f.read(1024)
            if b'\x00' in head:
                result.update(
                    ok=False,
                    content="文件似乎是二进制文件，无法作为文本读取",
                    data={"file_size": file_size}
                )
                return result

        with open(path, 'r', encoding=encoding, errors='replace') as f:
            lines = f.readlines()

        total_lines = len(lines)

        # 行范围过滤
        if start_line is not None or end_line is not None:
            s = (start_line - 1) if start_line else 0
            e = end_line if end_line else total_lines
            selected_lines = lines[s:e]
        else:
            selected_lines = lines

        content = ''.join(selected_lines)

        result.update(
            ok=True,
            content=content,
            data={
                "file_path": str(path),
                "file_size": file_size,
                "total_lines": total_lines,
                "returned_lines": len(selected_lines),
                "encoding": encoding
            }
        )
        return result

    except UnicodeDecodeError as e:
        result.update(
            ok=False,
            content=f"编码错误，无法使用 {encoding} 解码: {str(e)}"
        )
        return result
    except Exception as e:
        result.update(
            ok=False,
            content=f"读取文件时出错: {str(e)}"
        )
        return result


if __name__ == "__main__":
    result = list_files()
    print(result)
