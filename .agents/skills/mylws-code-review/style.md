# TileLang 命名规范

| 对象 | 规则 | 示例 |
| --- | --- | --- |
| 编译期参数 | 使用大写命名 | `HQ`、`HK`、`D`、`BLOCK_Q`、`BLOCK_K` |
| `T.dynamic` 外部 shape 符号 | 按 kernel 外部常量命名，Python 变量名和符号字符串使用相同的大写名称 | `B = T.dynamic('B', torch.int32)`、`LQ`、`LK`、`MAX_OUT_L` |
| Kernel tensor 参数和运行时标量 | 使用小写 `snake_case`，输入和输出遵循同一规则 | `q`、`k`、`v`、`sinks`、`o`、`lse`、`d_q`、`max_seqlen` |
| Shared buffer | 使用小写 `snake_case` 和 `_sh` 后缀 | `q_sh`、`k_sh`、`v_sh`、`lse_sh` |
| Fragment | 使用小写 `snake_case` 和 `_frag` 后缀 | `q_frag`、`acc_o_frag`、`d_q_frag` |

同一 tensor 的局部 tile 保留其基本名称，并按实际分配方式加后缀。比如 `q` 对应 `T.alloc_shared` 分配的 `q_sh`，或 `T.alloc_fragment` 分配的 `q_frag`。

# Python 风格

- 整体遵循 PEP 8。
- 当函数的 `args`、`kwargs` 或 `return` 返回值较长时，最后一个元素以尾逗号 `,` 结尾（多值 `return` 外层加 `()`），方便 `ruff` 自动按多行排版。
