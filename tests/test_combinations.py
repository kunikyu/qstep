import math
import sympy as sp
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import CCZGate, ZGate
import numpy as np
from qiskit.quantum_info import Statevector

from qstep import QStep


def verify_all_getters(sim: QStep, expected_steps: int, has_symbol: bool = False, check_qiskit: bool = True,
):
    """すべての取得系メソッド(全14種)を呼び出し、戻り値の整合性を検証する"""
    num_qubits = sim.get_quantum_circuit().num_qubits
    dim = 2 ** num_qubits

    # 1. 全体・メタ情報取得
    history = sim.get_history()
    assert len(history) == expected_steps + 1
    assert sim.get_step_count() == expected_steps
    assert isinstance(sim.get_quantum_circuit(), QuantumCircuit)

    all_gate_info = sim.get_gate_info()
    assert len(all_gate_info) == expected_steps + 1
    assert all_gate_info[0]["gate"] == "initial"

    final_state = sim.get_final_state()
    assert isinstance(final_state, sp.Matrix)
    assert final_state.shape == (dim, 1)

    state_0 = sim.get_state_matrix(0)

    # 2. ステップ別データ取得 (Step 0 〜 expected_steps)
    for s in range(expected_steps + 1):
        info = sim.get_gate_info(s)
        name = sim.get_gate_name(s)
        assert isinstance(info, dict) and info["gate"] == name

        state_s = sim.get_state_matrix(s)
        assert isinstance(state_s, sp.Matrix) and state_s.shape == (dim, 1)

        dirac_eq = sim.get_dirac_equation(s)
        mat_eq = sim.get_matrix_equation(s)
        assert isinstance(dirac_eq, str) and len(dirac_eq) > 0
        assert isinstance(mat_eq, str) and len(mat_eq) > 0

        # 個別量子ビット状態
        for q in range(num_qubits):
            q_state = sim.get_qubit_state(s, q)
            assert isinstance(q_state, str) and len(q_state) > 0

        # 観測確率 (bit文字列形式・ケット形式の両方 + 総和=1の検証)
        probs = []
        for idx in range(dim):
            bit_str = format(idx, f"0{num_qubits}b")
            p1 = sim.get_probability(s, bit_str)
            p2 = sim.get_probability(s, f"|{bit_str}>")
            assert p1 == p2
            probs.append(p1)

        # if has_symbol:
        #     total_prob = sp.simplify(sum(probs))
        #     assert total_prob == 1, f"Step {s}: 記号確率の総和が1になりません ({total_prob})"
        # else:
        #     total_prob = sum(probs)
        #     assert abs(total_prob - 1.0) < 1e-3, f"Step {s}: 確率の総和が1になりません ({total_prob})"

        # 修正後
        total_prob = sp.simplify(sum(probs))
        if total_prob.free_symbols:
            assert total_prob == 1, f"Step {s}: 記号確率の総和が1になりません ({total_prob})"
        else:
            assert abs(float(total_prob) - 1.0) < 1e-3, f"Step {s}: 確率の総和が1になりません ({total_prob})"

        # ステップ別の合成ユニタリ行列 (U_s * |psi_0> == |psi_s> の検証)
        u_s = sim.get_unitary(s)
        assert isinstance(u_s, sp.Matrix) and u_s.shape == (dim, dim)
        diff = (u_s * state_0 - state_s).applyfunc(sp.simplify)
        assert diff == sp.zeros(dim, 1), f"Step {s}: U_s |psi_0> != |psi_s>"

    # 引数なし get_unitary() が最終ステップと一致することを検証
    assert sim.get_unitary() == sim.get_unitary(expected_steps)
    assert final_state == sim.get_state_matrix(expected_steps)

    # 3. 最終状態整形
    dirac_text, local_states = sim.display_state()
    assert isinstance(dirac_text, str) and len(dirac_text) > 0
    assert isinstance(local_states, list) and len(local_states) == num_qubits

    latex_str = sim.state_latex()
    assert isinstance(latex_str, str) and len(latex_str) > 0

    # 4. Qiskit Statevector との独立比較
    if check_qiskit:
        qc_clean = sim.get_quantum_circuit().remove_final_measurements(inplace=False)
        param_values = {p: 0.7 for p in qc_clean.parameters}
        if param_values:
            qc_clean = qc_clean.assign_parameters(param_values)

        init_vec = np.array([complex(x.evalf()) for x in state_0], dtype=complex)
        expected = Statevector(init_vec).evolve(qc_clean).data

        final_eval = final_state
        if param_values:
            subs_map = {sp.Symbol(p.name, real=True): val for p, val in param_values.items()}
            final_eval = final_eval.subs(subs_map)
        actual = np.array([complex(x.evalf()) for x in final_eval], dtype=complex)

        assert np.allclose(actual, expected, atol=1e-9), (
            f"Qiskit Statevector との不一致:\nactual={actual}\nexpected={expected}"
        )


def build_circuit(gate_type: str, param_type: str):
    """軸B(パラメータ種別) × 軸C(ゲート構成) に応じた回路と期待ステップ数を返す"""
    theta = Parameter("theta")
    angle = theta if param_type == "B2_symbolic" else math.pi / 2

    if gate_type == "C1_1Q":
        qc = QuantumCircuit(1)
        qc.h(0)
        qc.rx(angle, 0)
        return qc, 2

    if gate_type == "C2_2Q":
        qc = QuantumCircuit(2)
        qc.ry(angle, 0)
        qc.cx(0, 1)
        qc.cz(0, 1)
        return qc, 3

    if gate_type == "C3_multi_ctrl":
        qc = QuantumCircuit(3)
        qc.x(0)
        qc.rz(angle, 1)
        qc.ccx(0, 1, 2)
        qc.append(CCZGate(), [0, 1, 2])
        return qc, 4

    if gate_type == "C4_ignored_ops":
        qc = QuantumCircuit(2, 2)
        qc.h(0)
        qc.barrier()
        qc.rx(angle, 1)
        qc.cx(0, 1)
        qc.measure([0, 1], [0, 1])
        return qc, 3

    raise ValueError(f"Unknown gate_type: {gate_type}")


def build_initial_state(init_type: str, num_qubits: int):
    """軸A(初期状態指定) に応じた初期状態オブジェクトを返す"""
    dim = 2 ** num_qubits

    if init_type == "A1_None":
        return None
    if init_type == "A2_str":
        return "+" + "0" * (num_qubits - 1)
    if init_type == "A3_list":
        vec = [0] * dim
        vec[-1] = 1  # |11...1>
        return vec
    if init_type == "A4_matrix":
        mat = sp.zeros(1, dim)  # 横ベクトル形式のテストも兼ねる
        mat[0, 1] = 1  # |0...01>
        return mat

    raise ValueError(f"Unknown init_type: {init_type}")


def test_all_32_combinations():
    """回路・状態の構成パターン 32通りすべてで全取得系メソッドを検証する"""
    print("=== 1. 回路・状態の構成パターン 全32通りのテスト ===")
    init_types = ["A1_None", "A2_str", "A3_list", "A4_matrix"]
    param_types = ["B1_numeric", "B2_symbolic"]
    gate_types = ["C1_1Q", "C2_2Q", "C3_multi_ctrl", "C4_ignored_ops"]

    count = 0
    for a in init_types:
        for b in param_types:
            for c in gate_types:
                count += 1
                qc, expected_steps = build_circuit(c, b)
                init_state = build_initial_state(a, qc.num_qubits)
                has_symbol = (b == "B2_symbolic")

                sim = QStep(qc, initial_state=init_state)
                verify_all_getters(sim, expected_steps, has_symbol=has_symbol)
                print(f"  [{count:02d}/32] {a} x {b} x {c} -> OK")

    print("-> 全32通りすべて通過\n")


def test_all_6_lifecycle_patterns():
    """ライフサイクル操作パターン 6通りすべてを検証する"""
    print("=== 2. ライフサイクル操作パターン 全6通りのテスト ===")

    # 1. 初期化直後の参照
    qc = QuantumCircuit(2)
    qc.h(0)
    sim = QStep(qc)
    verify_all_getters(sim, expected_steps=1)
    print("  [1/6] 初期化直後の参照 -> OK")

    # 2. 外部 qc 更新・update() 前の参照（古い結果を維持）
    u_before = sim.get_unitary()
    qc.cx(0, 1)  # 外部からゲート追加
    verify_all_getters(sim, expected_steps=1, check_qiskit=False)
    assert sim.get_unitary() == u_before
    print("  [2/6] 外部 qc 更新・update() 前の参照 -> OK")

    # 3. 引数なし update()（最新状態へ同期）
    returned = sim.update()
    assert returned is sim
    verify_all_getters(sim, expected_steps=2)
    assert sim.get_unitary() != u_before
    print("  [3/6] 引数なし update() -> OK")

    # 4. qc のみ指定 update(qc=new_qc)（異なるビット数の回路へ差し替え）
    qc_3q = QuantumCircuit(3)
    qc_3q.h(0)
    qc_3q.ccx(0, 1, 2)
    sim.update(qc=qc_3q)
    verify_all_getters(sim, expected_steps=2)
    print("  [4/6] qc のみ指定 update(qc=new_qc) -> OK")

    # 5. initial_state のみ指定 update(initial_state=new_state)
    sim.update(initial_state="110")
    verify_all_getters(sim, expected_steps=2)
    assert sim.get_probability(0, "110") == 1.0
    print("  [5/6] initial_state のみ指定 update(initial_state=new_state) -> OK")

    # 6. qc と initial_state 両方指定 update(qc=new_qc, initial_state=new_state)
    theta = Parameter("theta")
    qc_sym = QuantumCircuit(1)
    qc_sym.rx(theta, 0)
    sim.update(qc=qc_sym, initial_state="+")
    verify_all_getters(sim, expected_steps=1, has_symbol=True)
    print("  [6/6] qc と initial_state 両方指定 update() -> OK")

    print("-> 全6通りすべて通過\n")


if __name__ == "__main__":
    test_all_32_combinations()
    test_all_6_lifecycle_patterns()
    print("すべての組み合わせテストが正常に完了しました。")
