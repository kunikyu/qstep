import re
import sympy as sp
from sympy.physics.quantum import TensorProduct
from enum import Flag, auto

class ShowOption(Flag):
    DIRAC = auto()
    MATRIX = auto()
    WITH_QUBITS = auto()
    WITH_PROBS = auto()
    BOTH = DIRAC | MATRIX
    ALL = DIRAC | MATRIX | WITH_QUBITS | WITH_PROBS

# モジュールレベルで定数として公開
DIRAC = ShowOption.DIRAC
MATRIX = ShowOption.MATRIX
BOTH = ShowOption.BOTH
WITH_QUBITS = ShowOption.WITH_QUBITS
WITH_PROBS = ShowOption.WITH_PROBS
ALL = ShowOption.ALL

from .dirac_notation import (
    state_to_dirac_latex,
    operator_to_dirac_latex,
    intermediate_dirac_latex
)

# --- 基本行列の定義 ---
I_mat = sp.Matrix([[1, 0], [0, 1]])
X_mat = sp.Matrix([[0, 1], [1, 0]])
Y_mat = sp.Matrix([[0, -sp.I], [sp.I, 0]])
Z_mat = sp.Matrix([[1, 0], [0, -1]])
_INV_SQRT2 = sp.sqrt(2) / 2
H_mat = _INV_SQRT2 * sp.Matrix([[1, 1], [1, -1]])

S_mat = sp.Matrix([[1, 0], [0, sp.I]])
Sdg_mat = sp.Matrix([[1, 0], [0, -sp.I]])
T_mat = sp.Matrix([[1, 0], [0, _INV_SQRT2 * (1 + sp.I)]])
Tdg_mat = sp.Matrix([[1, 0], [0, _INV_SQRT2 * (1 - sp.I)]])

P0 = sp.Matrix([[1, 0], [0, 0]])
P1 = sp.Matrix([[0, 0], [0, 1]])

def Rx_mat(theta):
    return sp.Matrix([
        [sp.cos(theta / 2), -sp.I * sp.sin(theta / 2)],
        [-sp.I * sp.sin(theta / 2), sp.cos(theta / 2)]
    ])

def Ry_mat(theta):
    return sp.Matrix([
        [sp.cos(theta / 2), -sp.sin(theta / 2)],
        [sp.sin(theta / 2), sp.cos(theta / 2)]
    ])

def Rz_mat(theta):
    return sp.Matrix([
        [sp.exp(-sp.I * theta / 2), 0],
        [0, sp.exp(sp.I * theta / 2)]
    ])

SINGLE_QUBIT_GATES = {
    'id': I_mat, 'x': X_mat, 'y': Y_mat, 'z': Z_mat, 'h': H_mat,
    's': S_mat, 'sdg': Sdg_mat, 't': T_mat, 'tdg': Tdg_mat
}

def tensor_product_qiskit(matrices: list) -> sp.Matrix:
    op = matrices[-1]
    for i in range(len(matrices) - 2, -1, -1):
        op = TensorProduct(op, matrices[i])
    return op

def _simp(expr: sp.Expr) -> sp.Expr:
    return sp.simplify(sp.expand_complex(expr))

def _pretty_real(expr: sp.Expr) -> str:
    expr = _simp(expr)
    if expr == 0:
        return '0'
    sign = ''
    if expr.is_negative:
        sign = '-'
        expr = _simp(-expr)
    s = sp.sstr(expr)
    s = re.sub(r'sqrt\((\d+)\)', r'√\1', s)
    s = re.sub(r'sqrt\(([^)]+)\)', r'√(\1)', s)
    s = s.replace('**', '^').replace('*', '')
    return sign + s

def _times_i(i_pos: str) -> str:
    if i_pos == '1':
        return 'i'
    if i_pos.isdigit():
        return f'{i_pos}i'
    return f'({i_pos})i'

def pretty_complex(expr: sp.Expr) -> str:
    expr = _simp(expr)
    if expr == 0:
        return '0'
    re_p, im_p = expr.as_real_imag()
    r, i = _pretty_real(re_p), _pretty_real(im_p)
    if i == '0':
        return r
    sign, iabs = ('-', i[1:]) if i.startswith('-') else ('', i)
    i_term = _times_i(iabs)
    if r == '0':
        return f'{sign}{i_term}'
    if sign:
        return f'{r} - {i_term}'
    return f'{r} + {i_term}'

def dirac_str(state: sp.Matrix, num_qubits: int) -> str:
    terms = []
    dim = 2 ** num_qubits
    for idx in range(dim):
        amp = _simp(state[idx, 0])
        if amp == 0:
            continue
        coeff = pretty_complex(amp)
        ket = f'|{idx:0{num_qubits}b}>'
        if coeff == '1':
            terms.append(ket)
        elif coeff == '-1':
            terms.append(f'- {ket}')
        elif coeff in ('i', '-i'):
            terms.append(f'{coeff}{ket}')
        elif coeff.startswith('-'):
            terms.append(f"- ({coeff[1:]}){ket}")
        elif ' + ' in coeff or ' - ' in coeff:
            terms.append(f'({coeff}){ket}')
        else:
            terms.append(f'{coeff}{ket}')
    if not terms:
        return '0'
    out = terms[0]
    for t in terms[1:]:
        out += f' - {t[2:]}' if t.startswith('- ') else f' + {t}'
    return out

def _is_zero(expr: sp.Expr) -> bool:
    return _simp(expr) == 0

def _norm(vec: list) -> sp.Expr:
    s = sp.Integer(0)
    for x in vec:
        s += _simp(x * sp.conjugate(x))
    return _simp(sp.sqrt(_simp(s)))

def _parallel(v0: list, v1: list) -> bool:
    n = len(v0)
    for j in range(n):
        for k in range(j + 1, n):
            if not _is_zero(v0[j] * v1[k] - v0[k] * v1[j]):
                return False
    return True

def local_qubit_diracs(state: sp.Matrix, num_qubits: int) -> list:
    vec = [_simp(state[i, 0]) for i in range(2 ** num_qubits)]
    result = []
    for q in range(num_qubits):
        v0, v1 = [], []
        for idx, amp in enumerate(vec):
            (v1 if (idx >> q) & 1 else v0).append(amp)
        if not _parallel(v0, v1):
            result.append('ENTANGLED')
            continue
        n0, n1 = _norm(v0), _norm(v1)
        if _is_zero(n0) and _is_zero(n1):
            result.append('0')
            continue
        if _is_zero(n0):
            alpha, beta = sp.Integer(0), sp.Integer(1)
        else:
            j = next(j for j, x in enumerate(v0) if not _is_zero(x))
            alpha = n0
            beta = _simp(n0 * v1[j] / v0[j])
        result.append(dirac_str(sp.Matrix([alpha, beta]), 1))
    return result

def _to_sympy_param(param) -> sp.Expr:
    """QiskitのParameter/ParameterExpressionまたは数値をSymPyの式(実数シンボル)に変換する"""
    if hasattr(param, "sympify"):
        expr = param.sympify()
        # 含まれるシンボルをすべて実数(real=True)として再定義し、共役計算を簡潔にする
        subs_map = {s: sp.Symbol(s.name, real=True) for s in expr.free_symbols}
        return expr.subs(subs_map)
    return sp.sympify(param)

class QStep:
    def __init__(self, qc, initial_state=None):
        self.qc = qc
        self.num_qubits = qc.num_qubits
        self._initial_state_spec = initial_state
        self.current_state = self._get_initial_state(initial_state)
        self.history = []
        self._simulate()

    # --- 全体一括取得用の既存メソッド ---
    def get_history(self) -> list:
        return self.history

    def get_final_state(self) -> sp.Matrix:
        return self.current_state

    def get_quantum_circuit(self):
        return self.qc

    # --- 単体情報取得用のメソッド群 ---
    def get_step_count(self) -> int:
        """適用されたゲートの総ステップ数を返す"""
        return len(self.history) - 1

    def _get_step_data(self, step: int) -> dict:
        """指定ステップのデータを取得する内部ヘルパー"""
        if 0 <= step < len(self.history):
            return self.history[step]
        raise IndexError(f"指定されたステップ {step} は存在しません。0から{self.get_step_count()}の範囲で指定してください。")

    def get_gate_info(self, step: int = None):
        """
        ステップのインデックスを指定した場合は、そのステップのゲート名と対象量子ビットを辞書で返す。
        引数を指定しない(None)場合は、全ステップのインデックス、ゲート名、対象量子ビットのリストを返す。
        """
        if step is None:
            all_info = []
            for item in self.history:
                all_info.append({
                    "step": item["step"],
                    "gate": item["name"],
                    "qubits": item["qargs"]
                })
            return all_info
        else:
            data = self._get_step_data(step)
            return {
                "gate": data["name"],
                "qubits": data["qargs"]
            }

    def get_gate_name(self, step: int) -> str:
        """指定ステップで適用されたゲート名を取得する"""
        return self._get_step_data(step)["name"]

    def get_dirac_equation(self, step: int) -> str:
        """指定ステップのディラック記法による展開式(LaTeX)を取得する"""
        return self._get_step_data(step)["dirac_equation"]

    def get_matrix_equation(self, step: int) -> str:
        """指定ステップの行列表現の数式(LaTeX)を取得する"""
        return self._get_step_data(step)["equation_latex"]

    def get_state_matrix(self, step: int) -> sp.Matrix:
        """指定ステップにおける状態ベクトル(SymPy行列)を取得する"""
        return self._get_step_data(step)["state_matrix"]

    def get_qubit_state(self, step: int, qubit_index: int) -> str:
        """指定ステップにおける特定の量子ビット単体の状態を文字列で取得する"""
        qs = self._get_step_data(step)["qubits_state"]
        if 0 <= qubit_index < len(qs):
            return qs[qubit_index]
        raise IndexError(f"量子ビットのインデックス {qubit_index} が範囲外です。")

    def get_probability(self, step: int, state_str: str) -> float:
        """
        指定ステップにおける特定の基底状態の確率を取得する。
        state_str は "00" や "|00>" のように指定できる。
        """
        probs = self._get_step_data(step)["probabilities"]
        clean_state = state_str.strip("|⟩>")
        target_state = f"|{clean_state}>"
        
        for p in probs:
            if p["state"] == target_state:
                return p["probability"]
        raise ValueError(f"状態 {state_str} が見つかりません。")

    # --- 既存の内部処理メソッド ---
    def _get_initial_state(self, initial_state=None) -> sp.Matrix:
        """初期状態ベクトルを生成する（None / 文字列 / リスト / sp.Matrix に対応）"""
        dim = 2 ** self.num_qubits

        if initial_state is None:
            state = sp.zeros(dim, 1)
            state[0, 0] = 1
            return state

        # 1. 文字列指定 (例: "10", "|10>", "+-")
        if isinstance(initial_state, str):
            clean = initial_state.strip("|⟩>")
            if len(clean) != self.num_qubits:
                raise ValueError(
                    f"初期状態のビット数({len(clean)})が回路の量子ビット数({self.num_qubits})と一致しません。"
                )
            basis_map = {
                '0': sp.Matrix([[1], [0]]),
                '1': sp.Matrix([[0], [1]]),
                '+': _INV_SQRT2 * sp.Matrix([[1], [1]]),
                '-': _INV_SQRT2 * sp.Matrix([[1], [-1]]),
            }
            vecs = []
            for ch in clean:
                if ch not in basis_map:
                    raise ValueError(f"未対応の基底文字です: '{ch}' ('0', '1', '+', '-' が使用可能です)")
                vecs.append(basis_map[ch])

            # 文字列の左端が上位ビット(q_{n-1})になるよう左からテンソル積をとる
            state = vecs[0]
            for v in vecs[1:]:
                state = TensorProduct(state, v)
            return state.applyfunc(_simp)

        # 2. リスト・タプル・sp.Matrix 指定
        if isinstance(initial_state, (list, tuple, sp.Matrix)):
            mat = sp.Matrix(initial_state)
            if mat.shape == (1, dim):
                mat = mat.T
            if mat.shape != (dim, 1):
                raise ValueError(f"状態ベクトルの要素数は {dim} である必要があります（現在: {mat.shape}）。")
            return mat.applyfunc(_simp)

        raise TypeError("initial_state は None、文字列、リスト、または sympy.Matrix で指定してください。")

    def _apply_matrix(self, op: sp.Matrix):
        old = self.current_state
        new = (op * old).applyfunc(_simp)
        self.current_state = new
        return old, new

    def display_state(self):
        return (
            dirac_str(self.current_state, self.num_qubits),
            local_qubit_diracs(self.current_state, self.num_qubits),
        )

    def state_latex(self) -> str:
        return state_to_dirac_latex(
            self.current_state.applyfunc(_simp),
            self.num_qubits,
            wrap_parens=False
        )

    def _simulate(self):
        gate_infos = self._extract_gate_info(self.qc)
        current_unitary = sp.eye(2 ** self.num_qubits)

        self.history.append({
            "step": 0,
            "name": "initial",
            "qargs": [],
            "params": [],
            "equation_latex": sp.latex(self.current_state, fold_short_frac=True),
            "dirac_equation": state_to_dirac_latex(self.current_state, self.num_qubits),
            "probabilities": self._calculate_probabilities(self.current_state),
            "dirac": dirac_str(self.current_state, self.num_qubits),
            "qubits_state": local_qubit_diracs(self.current_state, self.num_qubits),
            "state_matrix": self.current_state,
            "unitary": current_unitary
        })

        for step, info in enumerate(gate_infos, 1):
            global_op = self._build_global_matrix(info)
            current_unitary = (global_op * current_unitary).applyfunc(_simp)
            old_state, new_state = self._apply_matrix(global_op)

            old_state_dirac = state_to_dirac_latex(old_state, self.num_qubits)
            new_state_dirac = state_to_dirac_latex(new_state, self.num_qubits)
            operator_dirac = operator_to_dirac_latex(info, self.num_qubits)
            intermediate_dirac = intermediate_dirac_latex(info, old_state, self.num_qubits)

            dirac_equation = f"{operator_dirac} {old_state_dirac} = {intermediate_dirac} = {new_state_dirac}"

            self.history.append({
                "step": step,
                "name": info["name"],
                "qargs": info["qargs"],
                "params": info.get("params", []),
                "equation_latex": self._generate_equation_latex(global_op, old_state, new_state),
                "dirac_equation": dirac_equation,
                "probabilities": self._calculate_probabilities(new_state),
                "dirac": dirac_str(new_state, self.num_qubits),
                "qubits_state": local_qubit_diracs(new_state, self.num_qubits),
                "state_matrix": new_state,
                "unitary": current_unitary
            })

    def _extract_gate_info(self, qc) -> list:
        gate_infos = []
        for instruction in qc.data:
            op = instruction.operation
            if op.name in ('save_statevector', 'measure', 'barrier'):
                continue
            qargs = [qc.find_bit(q).index for q in instruction.qubits]
            gate_infos.append({
                'name': op.name,
                'qargs': qargs,
                'params': op.params
            })
        return gate_infos

    def _build_global_matrix(self, info: dict) -> sp.Matrix:
        name = info['name']
        qargs = info['qargs']
        params = info.get('params', [])
        num = self.num_qubits

        if name in ('mcx', 'ccx') and len(qargs) >= 2:
            return self._build_n_controlled(num, qargs[:-1], qargs[-1], X_mat)
        if name in ('mcz', 'ccz') and len(qargs) >= 2:
            return self._build_n_controlled(num, qargs[:-1], qargs[-1], Z_mat)

        if len(qargs) == 1:
            target = qargs[0]
            if name in SINGLE_QUBIT_GATES:
                gate_mat = SINGLE_QUBIT_GATES[name]
            elif name == 'rx':
                gate_mat = Rx_mat(_to_sympy_param(params[0]))
            elif name == 'ry':
                gate_mat = Ry_mat(_to_sympy_param(params[0]))
            elif name == 'rz':
                gate_mat = Rz_mat(_to_sympy_param(params[0]))
            else:
                raise NotImplementedError(f"未対応の1量子ビットゲート: {name}")
            matrices = [I_mat] * num
            matrices[target] = gate_mat
            return tensor_product_qiskit(matrices)

        if len(qargs) == 2:
            ctrl, targ = qargs[0], qargs[1]
            if name == 'cx':
                return self._build_n_controlled(num, [ctrl], targ, X_mat)
            if name == 'cz':
                return self._build_n_controlled(num, [ctrl], targ, Z_mat)
            if name == 'swap':
                cx1 = self._build_n_controlled(num, [ctrl], targ, X_mat)
                cx2 = self._build_n_controlled(num, [targ], ctrl, X_mat)
                return cx1 * cx2 * cx1
            raise NotImplementedError(f"未対応の2量子ビットゲート: {name}")

        raise ValueError("サポートされていないビット数のゲートです。")

    def _build_n_controlled(self, num_qubits: int, ctrls: list, targ: int, target_gate: sp.Matrix) -> sp.Matrix:
        nctrl = len(ctrls)
        acc = sp.zeros(2 ** num_qubits, 2 ** num_qubits)
        for bits in range(2 ** nctrl):
            mats = [I_mat] * num_qubits
            all_one = True
            for i, c in enumerate(ctrls):
                bit = (bits >> (nctrl - 1 - i)) & 1
                mats[c] = P1 if bit else P0
                if not bit:
                    all_one = False
            if all_one:
                mats[targ] = target_gate
            acc += tensor_product_qiskit(mats)
        return acc

    def _generate_equation_latex(self, op: sp.Matrix, old: sp.Matrix, new: sp.Matrix) -> str:
        op_s = op.applyfunc(_simp)
        old_s = old.applyfunc(_simp)
        new_s = new.applyfunc(_simp)
        return (
            f"{sp.latex(op_s, fold_short_frac=True)} "
            f"{sp.latex(old_s, fold_short_frac=True)} = "
            f"{sp.latex(new_s, fold_short_frac=True)}"
        )

    def _calculate_probabilities(self, state_matrix: sp.Matrix) -> list:
        probabilities = []
        for i in range(2 ** self.num_qubits):
            amp = state_matrix[i, 0]
            prob_expr = _simp(amp * sp.conjugate(amp))
            # 記号パラメータを含まない場合は float、含む場合は SymPy 式をそのまま保持
            if prob_expr.free_symbols:
                prob_val = prob_expr
            else:
                prob_val = round(float(prob_expr), 4)
            bit_string = format(i, f'0{self.num_qubits}b')
            probabilities.append({
                "state": f"|{bit_string}>",
                "probability": prob_val
            })
        return probabilities

    def get_unitary(self, step: int = None) -> sp.Matrix:
        """
        シミュレーション時点の合成ユニタリ行列 U = U_n ... U_1 を返す。
        step を指定した場合は、Step 1 からそのステップまでの合成行列を返す。
        """
        target_step = self.get_step_count() if step is None else step
        return self._get_step_data(target_step)["unitary"]

    def update(self, qc=None, initial_state=None):
        """
        保持している qc（または新たに渡された qc）の最新状態で再シミュレーションを行う。
        """
        if qc is not None:
            self.qc = qc
        self.num_qubits = self.qc.num_qubits
        if initial_state is not None:
            self._initial_state_spec = initial_state
        self.current_state = self._get_initial_state(self._initial_state_spec)
        self.history = []
        self._simulate()
        return self

    # 以下，表示用
    def _repr_latex_(self) -> str:
        """Jupyter Notebook上でインスタンスをそのまま評価した際、最終状態をLaTeX描画する"""
        return f"$${self.state_latex()}$$"

    def _is_jupyter(self) -> bool:
        """現在の実行環境がJupyter Notebook / Google Colabかどうかを判定する"""
        try:
            from IPython import get_ipython
            shell = get_ipython().__class__.__name__
            return shell in ("ZMQInteractiveShell", "Shell")  # Jupyter / Google Colab
        except Exception:
            return False

    def show(self, *options, step: int = None):
        """
        各ステップの計算過程を表示する。
        デフォルトでは DIRAC の数式のみを表示する。

        Parameters
        ----------
        *options : ShowOption or int
            DIRAC, MATRIX, BOTH, WITH_QUBITS, WITH_PROBS, ALL を任意に組み合わせて指定する。
            整数を渡した場合は step として扱う。
        step : int, optional
            表示するステップ番号。None の場合は全ステップを表示する。
        """
        flags = ShowOption(0)
        for opt in options:
            if isinstance(opt, ShowOption):
                flags |= opt
            elif isinstance(opt, int) and not isinstance(opt, bool):
                if step is not None:
                    raise ValueError("step が重複して指定されています。")
                step = opt
            else:
                raise TypeError(
                    f"未対応のオプションです: {opt!r} (ShowOption 定数またはステップ番号を指定してください)"
                )

        # 数式モード(DIRAC/MATRIX)がどちらも指定されていない場合は、デフォルトで DIRAC を有効にする
        if not (flags & (DIRAC | MATRIX)):
            flags |= DIRAC

        show_dirac = bool(flags & DIRAC)
        show_matrix = bool(flags & MATRIX)
        show_qubits = bool(flags & WITH_QUBITS)
        show_probs = bool(flags & WITH_PROBS)

        if step is None:
            steps_to_show = list(range(len(self.history)))
        else:
            self._get_step_data(step)
            steps_to_show = [step]

        in_jupyter = self._is_jupyter()
        if in_jupyter:
            from IPython.display import display, Markdown, Math

        for s in steps_to_show:
            data = self._get_step_data(s)
            gate_name = data["name"]
            qargs = data["qargs"]

            if s == 0:
                title = "Step 0: Initial State"
            else:
                qargs_str = ", ".join(f"q{q}" for q in qargs)
                title = f"Step {s}: {gate_name.upper()} ({qargs_str})"

            if in_jupyter:
                display(Markdown(f"#### {title}"))

                if show_dirac:
                    display(Math(data["dirac_equation"]))
                if show_matrix:
                    display(Math(data["equation_latex"]))

                if show_qubits:
                    q_items = [
                        f"$q_{i}$: `{st}`" for i, st in enumerate(data["qubits_state"])
                    ]
                    display(Markdown("**Qubit States:** " + " &nbsp;|&nbsp; ".join(q_items)))

                if show_probs:
                    p_items = []
                    for p in data["probabilities"]:
                        val = p["probability"]
                        if isinstance(val, sp.Expr):
                            val_str = f"${sp.latex(val)}$"
                        else:
                            val_str = f"**{val:.4g}**" if val > 0 else f"{val:.4g}"
                        p_items.append(f"`{p['state']}`: {val_str}")
                    display(Markdown("**Probabilities:** " + " &nbsp;|&nbsp; ".join(p_items)))

                if s != steps_to_show[-1]:
                    display(Markdown("---"))
            else:
                print(f"=== {title} ===")
                if show_dirac:
                    print("  Dirac :", data["dirac_equation"])
                if show_matrix:
                    print("  Matrix:", data["equation_latex"])
                if show_qubits:
                    q_str = ", ".join(f"q{i}={st}" for i, st in enumerate(data["qubits_state"]))
                    print(f"  Qubits: {q_str}")
                if show_probs:
                    p_str = ", ".join(f"{p['state']}:{p['probability']}" for p in data["probabilities"])
                    print(f"  Probs : {p_str}")
                print()
