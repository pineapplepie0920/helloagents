import ast
from typing import Dict, Any

import math
import operator

from hello_agents.tools.base import Tool, ToolParameter


class CalculatorTool(Tool):
    """Python计算器工具"""

    MAX_EXPRESSION_LENGTH = 1000
    MAX_AST_NODES = 200
    MAX_ABS_VALUE = 1e100
    MAX_EXPONENT = 1000

    # 支持的操作符
    OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.BitXor: operator.xor,
        ast.USub: operator.neg,
    }

    # 支持的函数
    FUNCTIONS = {
        'abs': abs,
        'round': round,
        'max': max,
        'min': min,
        'sum': sum,
        'sqrt': math.sqrt,
        'sin': math.sin,
        'cos': math.cos,
        'tan': math.tan,
        'log': math.log,
        'exp': math.exp,
        'pi': math.pi,
        'e': math.e,
    }

    def __init__(self):
        super().__init__(
            tool_name="python_calculator",
            description="执行数学计算。支持基本运算、数学函数等。例如：2+3*4, sqrt(16), sin(pi/2)等。"
        )

    def run(self, parameters: Dict[str, Any]) -> str:
        """
        执行计算

        Args:
            parameters: 包含input参数的字典

        Returns:
            计算结果
        """
        if not isinstance(parameters, dict):
            return "错误：计算参数必须是字典"

        # 支持两种参数格式：input 和 expression
        expression = parameters.get("input")
        if expression is None or expression == "":
            expression = parameters.get("expression", "")
        if not isinstance(expression, str):
            return "错误：计算表达式必须是字符串"
        expression = expression.strip()
        if not expression:
            return "错误：计算表达式不能为空"
        if len(expression) > self.MAX_EXPRESSION_LENGTH:
            return f"错误：计算表达式过长（最多 {self.MAX_EXPRESSION_LENGTH} 个字符）"

        print(f"🧮 正在计算: {expression}")

        try:
            # 解析表达式
            node = ast.parse(expression, mode='eval')
            if sum(1 for _ in ast.walk(node)) > self.MAX_AST_NODES:
                raise ValueError("表达式过于复杂")
            result = self._eval_node(node.body)
            self._validate_result(result)
            result_str = str(result)
            print(f"✅ 计算结果: {result_str}")
            return result_str
        except Exception as e:
            error_msg = f"计算失败: {str(e)}"
            print(f"❌ {error_msg}")
            return error_msg

    def _eval_node(self, node):
        """递归计算AST节点"""
        if isinstance(node, ast.Constant):  # Python 3.8+
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("只允许数值常量")
            self._validate_result(node.value)
            return node.value
        elif isinstance(node, ast.BinOp):
            operation = self.OPERATORS.get(type(node.op))
            if operation is None:
                raise ValueError(f"不支持的运算符: {type(node.op).__name__}")
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            if not self._is_number(left) or not self._is_number(right):
                raise ValueError("二元运算只允许数值操作数")
            if isinstance(node.op, ast.Pow) and abs(right) > self.MAX_EXPONENT:
                raise ValueError("指数过大")
            result = operation(left, right)
            self._validate_result(result)
            return result
        elif isinstance(node, ast.UnaryOp):
            operation = self.OPERATORS.get(type(node.op))
            if operation is None:
                raise ValueError(f"不支持的一元运算符: {type(node.op).__name__}")
            result = operation(self._eval_node(node.operand))
            self._validate_result(result)
            return result
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise ValueError("不支持的函数调用")
            func_name = node.func.id
            if func_name in self.FUNCTIONS:
                if not callable(self.FUNCTIONS[func_name]):
                    raise ValueError(f"{func_name} 不是函数")
                args = [self._eval_node(arg) for arg in node.args]
                result = self.FUNCTIONS[func_name](*args)
                self._validate_result(result)
                return result
            else:
                raise ValueError(f"不支持的函数: {func_name}")
        elif isinstance(node, (ast.List, ast.Tuple)):
            if len(node.elts) > 100:
                raise ValueError("数值序列过长")
            values = [self._eval_node(element) for element in node.elts]
            if not all(self._is_number(value) for value in values):
                raise ValueError("序列只允许包含数值")
            return values
        elif isinstance(node, ast.Name):
            if node.id in self.FUNCTIONS:
                return self.FUNCTIONS[node.id]
            else:
                raise ValueError(f"未定义的变量: {node.id}")
        else:
            raise ValueError(f"不支持的表达式类型: {type(node)}")

    def _validate_result(self, result: Any) -> None:
        if not self._is_number(result):
            raise ValueError("计算结果必须是数值")
        if not math.isfinite(float(result)) or abs(result) > self.MAX_ABS_VALUE:
            raise ValueError("计算结果超出允许范围")

    @staticmethod
    def _is_number(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    def get_parameters(self):
        """获取工具参数定义"""
        return [
            ToolParameter(
                name="input",
                type="string",
                description="要计算的数学表达式，支持基本运算和数学函数",
                required=True
            )
        ]


# 便捷函数
def calculate(expression: str) -> str:
    """
    执行数学计算

    Args:
        expression: 数学表达式

    Returns:
        计算结果字符串
    """
    tool = CalculatorTool()
    return tool.run({"input": expression})
