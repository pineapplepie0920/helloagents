import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from hello_agents.tools.base import Tool, ToolParameter


class TerminalTool(Tool):
    """命令行工具

    提供受限的只读命令行执行能力，支持常用的文件系统和文本处理命令。

    安全限制：
    - 只允许白名单中的命令
    - 限制在指定工作目录内
    - 超时控制（默认30秒）
    - 输出大小限制（默认10MB）

    用法示例：
    ```python
    # 自动检测操作系统
    terminal = TerminalTool(workspace="./project", os_type="auto")

    # 手动指定Windows
    terminal = TerminalTool(workspace="./project", os_type="windows")

    # 列出文件
    result = terminal.run({"command": "ls -la"})  # Linux/Mac
    # Windows 上仅开放 PATH 中真实存在的可执行命令（例如 where/findstr）

    # 查看文件内容
    result = terminal.run({"command": "cat README.md"})

    # 搜索文件
    result = terminal.run({"command": "grep -n 'TODO' src/main.py"})

    # 查看文件前10行
    result = terminal.run({"command": "head -n 10 data.csv"})
    ```
    """

    MAX_COMMAND_LENGTH = 8192

    # Only commands for which this class defines an explicit read-only grammar
    # are exposed.  Shell builtins and executable lookup helpers are omitted:
    # with shell=False they are either unavailable or disclose paths outside the
    # workspace without providing useful workspace inspection functionality.
    ALLOWED_COMMANDS = {
        'ls', 'tree',
        'cat', 'head', 'tail',
        'find', 'grep', 'egrep', 'fgrep',
        'wc', 'sort', 'uniq', 'cut',
        'pwd', 'cd',
        'file', 'stat', 'du',
        'echo',
    }

    def __init__(
            self,
            workspace: str = ".",
            timeout: int = 30,
            max_output_size: int = 10 * 1024 * 1024,  # 10MB
            allow_cd: bool = True,
            os_type: str = "auto",  # "auto", "windows", "linux", "mac"
            env: Dict[str, str] | None = None,
    ):
        super().__init__(
            tool_name="terminal",
            description="跨平台命令行工具 - 在指定工作区内执行受限的只读文件和文本命令"
        )

        self.workspace = Path(workspace).resolve()
        if timeout <= 0:
            raise ValueError("timeout 必须大于 0")
        if max_output_size <= 0:
            raise ValueError("max_output_size 必须大于 0")
        self.timeout = timeout
        self.max_output_size = max_output_size
        self.allow_cd = allow_cd
        self.env = self._build_environment(env)
        self._state_lock = threading.RLock()

        # 检测或设置操作系统类型
        if os_type == "auto":
            self.os_type = self._detect_os()
        else:
            self.os_type = os_type.lower()
        if self.os_type not in {"windows", "linux", "mac"}:
            raise ValueError("os_type 必须是 auto/windows/linux/mac")
        self.command_paths = {}
        for command in self.ALLOWED_COMMANDS:
            if command == "cd":
                continue
            executable = shutil.which(command, path=self.env.get("PATH"))
            if executable:
                self.command_paths[command] = str(Path(executable).resolve())
        self.allowed_commands = set(self.command_paths) | {"cd"}

        # 当前工作目录（相对于workspace）
        self.current_dir = self.workspace

        # 确保工作目录存在
        self.workspace.mkdir(parents=True, exist_ok=True)

    def _detect_os(self) -> str:
        """检测操作系统类型"""
        system = platform.system().lower()
        if system == "windows":
            return "windows"
        elif system == "darwin":
            return "mac"
        else:
            return "linux"

    def run(self, parameters: Dict[str, Any]) -> str:
        """执行一个通过 schema 校验的只读命令。"""
        with self._state_lock:
            return self._run_locked(parameters)

    def _run_locked(self, parameters: Dict[str, Any]) -> str:
        """Validate and execute while keeping the mutable cwd consistent."""
        if not self.validate_parameters(parameters):
            return "❌ 参数验证失败：command 必须是非空字符串"

        command = parameters["command"].strip()

        if not command:
            return "❌ 命令不能为空"
        if len(command) > self.MAX_COMMAND_LENGTH:
            return f"❌ 命令过长（最多 {self.MAX_COMMAND_LENGTH} 个字符）"

        # 解析命令
        try:
            parts = shlex.split(command, posix=self.os_type != "windows")
            if self.os_type == "windows":
                parts = [
                    part[1:-1]
                    if len(part) >= 2 and part[0] == part[-1] and part[0] in {'"', "'"}
                    else part
                    for part in parts
                ]
        except ValueError as e:
            return f"❌ 命令解析失败: {e}"

        if not parts:
            return "❌ 命令不能为空"

        base_command = parts[0]

        # 检查命令是否在白名单中
        if base_command not in self.allowed_commands:
            return f"❌ 不允许或当前系统不可用的命令: {base_command}\n允许的命令: {', '.join(sorted(self.allowed_commands))}"

        # 特殊处理 cd 命令
        if base_command == 'cd':
            return self._handle_cd(parts)

        argument_error, path_arguments = self._validate_command_arguments(parts)
        if argument_error:
            return argument_error

        path_error = self._validate_paths(path_arguments)
        if path_error:
            return path_error

        # 执行命令
        return self._execute_command(parts)

    def get_parameters(self) -> List[ToolParameter]:
        """获取工具参数定义"""
        return [
            ToolParameter(
                name="command",
                type="string",
                description=(
                    f"要执行的命令（白名单: {', '.join(sorted(self.allowed_commands)[:10])}...）\n"
                    "示例: 'ls -la', 'cat file.txt', 'grep pattern *.py', 'head -n 20 data.csv'"
                ),
                required=True
            ),
        ]

    def _handle_cd(self, parts: List[str]) -> str:
        """处理 cd 命令"""
        if not self.allow_cd:
            return "❌ cd 命令已禁用"

        if len(parts) < 2:
            # cd 无参数，返回当前目录
            return f"当前目录: {self.current_dir}"
        if len(parts) > 2:
            return "❌ cd 只允许一个目标目录"

        target_dir = parts[1]

        # 处理相对路径
        if target_dir == "..":
            new_dir = self.current_dir.parent
        elif target_dir == ".":
            new_dir = self.current_dir
        elif target_dir == "~":
            new_dir = self.workspace
        else:
            new_dir = (self.current_dir / target_dir).resolve()

        # 检查是否在工作目录内
        try:
            new_dir.relative_to(self.workspace)
        except ValueError:
            return f"❌ 不允许访问工作目录外的路径: {new_dir}"

        # 检查目录是否存在
        if not new_dir.exists():
            return f"❌ 目录不存在: {new_dir}"

        if not new_dir.is_dir():
            return f"❌ 不是目录: {new_dir}"

        # 更新当前目录
        self.current_dir = new_dir
        return f"✅ 切换到目录: {self.current_dir}"

    def _build_environment(self, extra_env: Dict[str, str] | None) -> Dict[str, str]:
        """Use a minimal environment so API keys are not inherited by commands."""
        safe_names = ("PATH", "LANG", "LC_ALL", "SYSTEMROOT", "WINDIR", "PATHEXT", "TMP", "TEMP")
        environment = {name: os.environ[name] for name in safe_names if name in os.environ}
        environment["HOME"] = str(self.workspace)
        if extra_env:
            environment.update({str(key): str(value) for key, value in extra_env.items()})
        return environment

    def _validate_command_arguments(self, parts: List[str]) -> Tuple[Optional[str], List[str]]:
        """Return the exact filesystem operands for a strict read-only grammar.

        A command name allowlist alone is insufficient: common utilities accept
        attached options such as ``file -fPATH`` and ``sort -oPATH``.  Every
        enabled command therefore has an allowlist for its complete argument
        grammar.  Unknown options fail closed.
        """
        command, args = parts[0], parts[1:]

        if command == "echo":
            return None, []
        if command == "pwd":
            error, operands = self._parse_simple_options(command, args, set("LP"))
            if error:
                return error, []
            if operands:
                return "❌ pwd 不接受路径参数", []
            return None, []
        if command == "ls":
            return self._parse_simple_options(command, args, set("1AaFhldRG"))
        if command == "cat":
            return self._require_paths(command, self._parse_simple_options(command, args, set("benstuvET")))
        if command == "wc":
            return self._require_paths(command, self._parse_simple_options(command, args, set("clmwL")))
        if command == "sort":
            # Deliberately omit -o/-T/-S and all long options.  In particular,
            # --compress-program can launch a helper executable.
            return self._require_paths(
                command,
                self._parse_simple_options(command, args, set("bcCdfgiMmnrsuz")),
            )
        if command == "file":
            # -f reads a filename list and can echo arbitrary out-of-workspace
            # file contents; decompression/helper options are also excluded.
            return self._require_paths(command, self._parse_simple_options(command, args, set("bIi")))
        if command == "stat":
            return self._require_paths(command, self._parse_simple_options(command, args, set()))
        if command == "du":
            return self._parse_simple_options(command, args, set("achkmsx"))
        if command in {"head", "tail"}:
            return self._parse_head_tail(command, args)
        if command in {"grep", "egrep", "fgrep"}:
            return self._parse_grep(command, args)
        if command == "uniq":
            return self._parse_uniq(args)
        if command == "cut":
            return self._parse_cut(args)
        if command == "tree":
            return self._parse_tree(args)
        if command == "find":
            return self._parse_find(args)
        return f"❌ 未定义安全语法的命令: {command}", []

    def _parse_simple_options(
            self,
            command: str,
            args: List[str],
            allowed_short_flags: set,
    ) -> Tuple[Optional[str], List[str]]:
        operands: List[str] = []
        options_ended = False
        for argument in args:
            if not options_ended and argument == "--":
                options_ended = True
                continue
            if not options_ended and argument.startswith("-") and argument != "-":
                if argument.startswith("--"):
                    return self._option_error(command, argument), []
                flags = argument[1:]
                if not flags or any(flag not in allowed_short_flags for flag in flags):
                    return self._option_error(command, argument), []
                continue
            operands.append(argument)
        return None, operands

    @staticmethod
    def _require_paths(
            command: str,
            parsed: Tuple[Optional[str], List[str]],
    ) -> Tuple[Optional[str], List[str]]:
        error, paths = parsed
        if error:
            return error, []
        if not paths:
            return f"❌ {command} 必须指定工作区内的输入文件", []
        return None, paths

    @staticmethod
    def _option_error(command: str, option: str) -> str:
        return f"❌ 不允许的 {command} 命令选项: {option}"

    @staticmethod
    def _bounded_integer(value: str, *, maximum: int = 1_000_000) -> bool:
        if not isinstance(value, str) or not re.fullmatch(r"[+-]?\d+", value):
            return False
        try:
            return abs(int(value)) <= maximum
        except ValueError:
            return False

    def _parse_head_tail(self, command: str, args: List[str]) -> Tuple[Optional[str], List[str]]:
        paths: List[str] = []
        options_ended = False
        index = 0
        while index < len(args):
            argument = args[index]
            if not options_ended and argument == "--":
                options_ended = True
                index += 1
                continue
            if not options_ended and argument.startswith("-") and argument != "-":
                value = None
                if re.fullmatch(r"-\d+", argument):
                    value = argument[1:]
                elif argument in {"-n", "-c", "--lines", "--bytes"}:
                    index += 1
                    if index >= len(args):
                        return f"❌ {command} 选项 {argument} 缺少数值", []
                    value = args[index]
                elif argument.startswith(("-n", "-c")) and len(argument) > 2:
                    value = argument[2:]
                elif argument.startswith(("--lines=", "--bytes=")):
                    value = argument.split("=", 1)[1]
                else:
                    return self._option_error(command, argument), []
                if not self._bounded_integer(value):
                    return f"❌ {command} 行数/字节数参数无效或过大: {value}", []
            else:
                paths.append(argument)
            index += 1
        return self._require_paths(command, (None, paths))

    def _parse_grep(self, command: str, args: List[str]) -> Tuple[Optional[str], List[str]]:
        patterns: List[str] = []
        operands: List[str] = []
        options_ended = False
        no_value_flags = set("EFHhIicLlnoqsUvwxy")
        value_flags = {"e", "m", "A", "B", "C"}
        index = 0

        while index < len(args):
            argument = args[index]
            if not options_ended and argument == "--":
                options_ended = True
                index += 1
                continue
            if not options_ended and argument.startswith("-") and argument != "-":
                if argument.startswith("--"):
                    return self._option_error(command, argument), []
                cluster = argument[1:]
                position = 0
                while position < len(cluster):
                    flag = cluster[position]
                    if flag in no_value_flags:
                        position += 1
                        continue
                    if flag not in value_flags:
                        return self._option_error(command, argument), []
                    value = cluster[position + 1:]
                    if not value:
                        index += 1
                        if index >= len(args):
                            return f"❌ {command} 选项 -{flag} 缺少参数", []
                        value = args[index]
                    if flag == "e":
                        patterns.append(value)
                    elif not self._bounded_integer(value):
                        return f"❌ {command} 选项 -{flag} 数值无效或过大: {value}", []
                    break
            elif not patterns:
                patterns.append(argument)
            else:
                operands.append(argument)
            index += 1

        if not patterns:
            return f"❌ {command} 必须指定搜索模式", []
        if not operands:
            return f"❌ {command} 必须指定工作区内的输入文件", []
        return None, operands

    def _parse_uniq(self, args: List[str]) -> Tuple[Optional[str], List[str]]:
        error, paths = self._parse_simple_options("uniq", args, set("cdiuD"))
        if error:
            return error, []
        if not paths:
            return "❌ uniq 必须指定工作区内的输入文件", []
        if len(paths) != 1:
            return "❌ uniq 只允许一个输入文件，禁止输出文件参数", []
        return None, paths

    def _parse_cut(self, args: List[str]) -> Tuple[Optional[str], List[str]]:
        paths: List[str] = []
        options_ended = False
        selector_seen = False
        index = 0
        while index < len(args):
            argument = args[index]
            if not options_ended and argument == "--":
                options_ended = True
                index += 1
                continue
            if not options_ended and argument.startswith("-") and argument != "-":
                if argument.startswith("--"):
                    return self._option_error("cut", argument), []
                cluster = argument[1:]
                position = 0
                while position < len(cluster):
                    flag = cluster[position]
                    if flag == "s":
                        position += 1
                        continue
                    if flag not in {"b", "c", "f", "d"}:
                        return self._option_error("cut", argument), []
                    value = cluster[position + 1:]
                    if not value:
                        index += 1
                        if index >= len(args):
                            return f"❌ cut 选项 -{flag} 缺少参数", []
                        value = args[index]
                    if flag in {"b", "c", "f"}:
                        if not re.fullmatch(r"[0-9,-]+", value):
                            return f"❌ cut 字段范围无效: {value}", []
                        selector_seen = True
                    elif len(value) != 1:
                        return "❌ cut 分隔符必须是单个字符", []
                    break
            else:
                paths.append(argument)
            index += 1
        if not selector_seen:
            return "❌ cut 必须指定 -b、-c 或 -f", []
        return self._require_paths("cut", (None, paths))

    def _parse_tree(self, args: List[str]) -> Tuple[Optional[str], List[str]]:
        paths: List[str] = []
        options_ended = False
        index = 0
        while index < len(args):
            argument = args[index]
            if not options_ended and argument == "--":
                options_ended = True
                index += 1
                continue
            if not options_ended and argument.startswith("-") and argument != "-":
                if argument in {"-L", "-I"}:
                    index += 1
                    if index >= len(args):
                        return f"❌ tree 选项 {argument} 缺少参数", []
                    value = args[index]
                    if argument == "-L" and not self._bounded_integer(value, maximum=100):
                        return f"❌ tree 层级无效或过大: {value}", []
                elif argument.startswith("-L") and len(argument) > 2:
                    if not self._bounded_integer(argument[2:], maximum=100):
                        return f"❌ tree 层级无效或过大: {argument[2:]}", []
                elif argument.startswith("-I") and len(argument) > 2:
                    pass
                elif not argument.startswith("--") and all(flag in set("adfF") for flag in argument[1:]):
                    pass
                else:
                    return self._option_error("tree", argument), []
            else:
                paths.append(argument)
            index += 1
        if len(paths) > 1:
            return "❌ tree 最多允许一个工作区目录", []
        return None, paths

    def _parse_find(self, args: List[str]) -> Tuple[Optional[str], List[str]]:
        if not args or args[0].startswith("-"):
            return "❌ find 必须以一个工作区路径开始", []
        paths = [args[0]]
        no_value_terms = {
            "-print", "-print0", "-empty", "-depth", "-xdev",
            "-true", "-false", "-prune",
        }
        value_terms = {
            "-name", "-iname", "-path", "-ipath", "-regex", "-iregex",
            "-type", "-maxdepth", "-mindepth", "-size", "-mtime", "-mmin",
        }
        boolean_terms = {"!", "(", ")", "-not", "-a", "-and", "-o", "-or"}
        index = 1
        while index < len(args):
            term = args[index]
            if term in no_value_terms or term in boolean_terms:
                index += 1
                continue
            if term == "-newer":
                index += 1
                if index >= len(args):
                    return "❌ find -newer 缺少参考文件", []
                paths.append(args[index])
                index += 1
                continue
            if term not in value_terms:
                return self._option_error("find", term), []
            index += 1
            if index >= len(args):
                return f"❌ find 条件 {term} 缺少参数", []
            value = args[index]
            if term == "-type" and value not in set("bcdflps"):
                return f"❌ find 文件类型无效: {value}", []
            if term in {"-maxdepth", "-mindepth"}:
                if not self._bounded_integer(value, maximum=1000) or int(value) < 0:
                    return f"❌ find 深度无效或过大: {value}", []
            if term in {"-size", "-mtime", "-mmin"} and not re.fullmatch(r"[+-]?\d+[bcwkMGTP]?", value):
                return f"❌ find 条件 {term} 的数值无效: {value}", []
            index += 1
        return None, paths

    def _validate_paths(self, path_arguments: List[str]) -> Optional[str]:
        """Reject every filesystem operand that resolves outside the workspace."""
        for argument in path_arguments:
            if argument == "-":
                return "❌ 不允许从标准输入读取数据"
            candidate = Path(argument).expanduser()
            resolved = candidate.resolve() if candidate.is_absolute() else (self.current_dir / candidate).resolve()
            try:
                resolved.relative_to(self.workspace)
            except ValueError:
                return f"❌ 不允许访问工作目录外的路径: {resolved}"
        return None

    def _execute_command(self, command: List[str]) -> str:
        """Execute with a hard byte cap instead of buffering unbounded output."""
        executable = self.command_paths.get(command[0])
        if not executable:
            return f"❌ 命令执行文件不可用: {command[0]}"
        argv = [executable, *command[1:]]
        output = bytearray()
        truncated = threading.Event()
        reader_errors: List[Exception] = []
        process = None
        reader = None

        try:
            process = subprocess.Popen(
                argv,
                shell=False,
                cwd=str(self.current_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=self.env,
                start_new_session=self.os_type != "windows",
            )

            def read_output() -> None:
                try:
                    assert process is not None and process.stdout is not None
                    while True:
                        chunk = process.stdout.read1(64 * 1024)
                        if not chunk:
                            break
                        remaining = self.max_output_size - len(output)
                        if remaining > 0:
                            output.extend(chunk[:remaining])
                        if len(chunk) > remaining:
                            truncated.set()
                            self._terminate_process(process)
                            break
                except Exception as exc:  # pragma: no cover - OS pipe failures are rare
                    reader_errors.append(exc)
                    if process is not None:
                        self._terminate_process(process)

            reader = threading.Thread(target=read_output, name="terminal-output-reader", daemon=True)
            reader.start()

            timed_out = False
            try:
                process.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                self._terminate_process(process)
                process.wait(timeout=5)

            reader.join(timeout=5)
            if reader.is_alive() and process.stdout is not None:
                process.stdout.close()
                reader.join(timeout=1)

            if timed_out:
                return f"❌ 命令执行超时（超过 {self.timeout} 秒）"
            if reader_errors:
                return f"❌ 读取命令输出失败: {reader_errors[0]}"

            decoded = bytes(output).decode("utf-8", errors="replace")
            if truncated.is_set():
                decoded += f"\n\n⚠️ 输出被截断（超过 {self.max_output_size} 字节）"
            elif process.returncode != 0:
                decoded = f"⚠️ 命令返回码: {process.returncode}\n\n{decoded}"

            return decoded if decoded else "✅ 命令执行成功（无输出）"

        except Exception as e:
            if process is not None:
                self._terminate_process(process)
            return f"❌ 命令执行失败: {e}"
        finally:
            if process is not None:
                if process.poll() is None:
                    self._terminate_process(process)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:  # pragma: no cover - kill should reap promptly
                        pass
                if reader is not None and reader.is_alive():
                    reader.join(timeout=1)
                if process.stdout is not None:
                    process.stdout.close()

    def _terminate_process(self, process: subprocess.Popen) -> None:
        """Terminate the whole process group when supported."""
        if process.poll() is not None:
            return
        try:
            if self.os_type != "windows":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except (ProcessLookupError, PermissionError):
            pass

    def get_current_dir(self) -> str:
        """获取当前工作目录"""
        with self._state_lock:
            return str(self.current_dir)

    def reset_dir(self):
        """重置到工作目录根"""
        with self._state_lock:
            self.current_dir = self.workspace

    def get_os_type(self) -> str:
        """获取当前操作系统类型"""
        return self.os_type
