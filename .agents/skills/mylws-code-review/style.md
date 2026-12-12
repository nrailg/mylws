# 编码风格

## Python

- 遵循 PEP 8、项目的最低 Python 版本和已有的 ruff 配置。没有配置时行宽以 100 字符为目标。
- 在模块顶部 import，纯类型依赖可放在 `TYPE_CHECKING` 中。避免通过延迟 import 或捕获 `ImportError` 隐藏依赖缺失。
- 函数签名使用 type hints。项目 Python 版本支持时，为重写的方法添加 `@override`。
- 名称表达用途。保留有助理解的中间变量，展开复杂单行表达式和嵌套推导式，按逻辑块留空行。
- 较长的参数列表、函数调用和多值 `return` 使用尾逗号，便于 ruff 多行排版。多值 `return` 外层加括号。

## 注释与文档

- 用中文解释意图和行为，保留 `staging buffer`、`metadata` 等英文代码术语及标识符。
- 公开函数、类和方法使用简短 docstring，补充签名没有表达的约束。内部 helper 和简单 wrapper 可省略。
- 只注释不直观的意图、workaround、引用生命周期、shape、layout 和单位等。避免复述代码，删除调试历史和注释掉的旧代码。
- 测试函数开头用一句中文说明验证目标。直接构造输入、调用并断言结果，只解释不直观的输入、mock 边界和数值容限。
- 背景与运行说明放在对应 README 中。Markdown 只保留理解、运行和评估所需的内容，同一信息只维护一份，其他位置用链接引用。

## TileLang 命名规范

| 对象 | 规则 | 示例 |
| --- | --- | --- |
| 编译期参数 | 使用大写命名 | `HQ`、`HK`、`D`、`BLOCK_Q`、`BLOCK_K` |
| `T.dynamic` 外部 shape 符号 | 按 kernel 外部常量命名，Python 变量名和符号字符串使用相同的大写名称 | `B = T.dynamic('B', torch.int32)`、`LQ`、`LK`、`MAX_OUT_L` |
| Kernel tensor 参数和运行时标量 | 使用小写 `snake_case`，输入和输出遵循同一规则 | `q`、`k`、`v`、`sinks`、`o`、`lse`、`d_q`、`max_seqlen` |
| Shared buffer | 使用小写 `snake_case` 和 `_sh` 后缀 | `q_sh`、`k_sh`、`v_sh`、`lse_sh` |
| Fragment | 使用小写 `snake_case` 和 `_frag` 后缀 | `q_frag`、`acc_o_frag`、`d_q_frag` |

同一 tensor 的局部 tile 保留其基本名称，并按实际分配方式加后缀。比如 `q` 对应 `T.alloc_shared` 分配的 `q_sh`，或 `T.alloc_fragment` 分配的 `q_frag`。
