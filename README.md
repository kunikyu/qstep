# qstep

`qstep` は、Qiskit で作成した量子回路の計算過程をステップごとに可視化する教育・学習用の記号量子シミュレータである。
最終結果だけでなく、ディラック記法における分配法則や内積の展開（途中式）、行列計算、および SymPy による記号パラメータ計算をサポートしている。

## 主な特徴

- **手計算レベルの途中式展開**: 各ゲート適用時の「演算子 × 入力状態 = 途中展開 = 出力状態」を LaTeX 形式で自動生成する。
- **記号パラメータ対応**: Qiskit の `Parameter` / `ParameterExpression` を含んだまま、状態ベクトル・観測確率・累積ユニタリ行列を厳密な数式として計算できる。
- **任意の初期状態指定**: 文字列（`"10"`, `"+0"`）、リスト、SymPy 行列で初期状態を柔軟に設定できる。
- **Jupyter / Google Colab 最適化**: `sim.show()` により、各ステップの数式・各量子ビットの局所状態・観測確率を Markdown と LaTeX で見やすく描画する。

## インストール

GitHub から直接インストールできる（Google Colab でもそのまま実行可能）。

```bash
pip install git+https://github.com/kunikyu/qstep.git
```

ローカルで開発する場合は、リポジトリをクローンして編集可能モードでインストールする。

```bash
git clone https://github.com/kunikyu/qstep.git
cd qstep
pip install -e .
```

## 基本的な使い方

### 1. Bell状態のステップごとの可視化

```python
from qiskit import QuantumCircuit
from qstep import QStep, DIRAC, MATRIX, BOTH, WITH_QUBITS, WITH_PROBS, ALL

qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)

sim = QStep(qc)

# デフォルト表示（全ステップ、ディラック記法の途中式のみ）
sim.show()

# Step 2 のみ、ディラック記法・行列計算・局所状態・観測確率をすべて表示
sim.show(ALL, step=2)
```

### 2. 記号パラメータと任意の初期状態

```python
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qstep import QStep, WITH_PROBS

theta = Parameter("theta")
qc = QuantumCircuit(2)
qc.rx(theta, 0)
qc.cx(0, 1)

# 初期状態を |+0> に設定して実行
sim = QStep(qc, initial_state="+0")
sim.show(WITH_PROBS)

# 累積ユニタリ行列の取得
U = sim.get_unitary()
```

### 3. 回路の更新 (`update`)

```python
qc.z(1)
sim.update()  # 最新の qc の状態で再計算
sim.show()
```
