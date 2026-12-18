"""
Light Box Learning: 3-Phase Developmental Curriculum Benchmark
Author: N.K. Williams
License: MIT
"""

import argparse
import os
import numpy as np


class LightBoxEnv:
    """
    3-Phase Developmental Environment:
      Phase 1 (Dark Box):   M = [1, 0, 0], g = 0.0 (proprioceptive mapping)
      Phase 2a (Light Box): M = [1, 1, 1], g = 0.0 (light target + inertia)
      Phase 2b (Floor):     M = [1, 1, 1], g -> 1.0 (friction & inverse control)
    """

    def __init__(self, staged: bool = True):
        self.staged = staged
        if staged:
            self.phase = "1_DARK_BOX"
            self.gate = np.array([1.0, 0.0, 0.0])
            self.gravity = 0.0
            self.friction = 0.0
        else:
            self.phase = "BLACK_BOX_BASELINE"
            self.gate = np.array([1.0, 1.0, 1.0])
            self.gravity = 1.0
            self.friction = 0.8
        self.target_pos = np.array([0.75, 0.75])
        self.reset()

    def reset(self) -> np.ndarray:
        self.pos = np.array([0.2, 0.2])
        self.vel = np.array([0.0, 0.0])
        self.limb_angle = 0.0
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        light_grad = 1.0 - np.linalg.norm(self.pos - np.array([1.0, 1.0])) / 1.42
        target_dx = self.target_pos[0] - self.pos[0]
        raw_state = np.array([self.limb_angle, light_grad, target_dx])
        return self.gate * raw_state

    def step(self, action: np.ndarray) -> np.ndarray:
        torque, push = np.clip(action, -1.0, 1.0)
        self.limb_angle = float(np.clip(self.limb_angle + 0.1 * torque, -1.5, 1.5))

        if self.gravity == 0.0:
            accel = np.array([0.05 * push, 0.05 * torque])
        else:
            ground_reaction = -0.08 * push * self.friction * self.gravity
            lift = 0.06 * torque - 0.03 * self.gravity
            accel = np.array([ground_reaction, lift])

        self.vel = 0.85 * self.vel + accel
        self.pos = np.clip(self.pos + self.vel, 0.0, 1.0)
        return self._get_obs()

    def update_curriculum(self, rolling_pred_error: float, tau: float = 0.008) -> None:
        if not self.staged or rolling_pred_error >= tau:
            return
        if self.phase == "1_DARK_BOX":
            self.phase = "2A_LIGHT_BOX"
            self.gate = np.array([1.0, 1.0, 1.0])
        elif self.phase == "2A_LIGHT_BOX":
            self.phase = "2B_FLOOR_GRAVITY"
            self.gravity = 0.2
            self.friction = 0.8
        elif self.phase == "2B_FLOOR_GRAVITY" and self.gravity < 1.0:
            self.gravity = min(1.0, round(self.gravity + 0.2, 2))


class CuriousForwardLearner:
    """Shared linear forward-dynamics world model updated via prediction error."""

    def __init__(self, obs_dim: int = 3, act_dim: int = 2, lr: float = 0.06):
        self.W = np.zeros((obs_dim, obs_dim + act_dim + 1))
        self.lr = lr

    def predict(self, obs: np.ndarray, action: np.ndarray, gravity: float) -> np.ndarray:
        x = np.concatenate([obs, action, [gravity]])
        return self.W @ x

    def update(self, obs: np.ndarray, action: np.ndarray, gravity: float, next_obs: np.ndarray) -> float:
        x = np.concatenate([obs, action, [gravity]])
        pred = self.W @ x
        err = next_obs - pred
        self.W += self.lr * np.outer(err, x)
        return float(np.mean(err ** 2))


def run_benchmark(seeds: int = 5, steps: int = 600, tau: float = 0.008) -> dict:
    seed_list = [42 + i * 101 for i in range(seeds)]
    lb_curves, bb_curves, grav_curves = [], [], []
    final_lb_mse, final_bb_mse = [], []
    ablation_lb_mse, ablation_bb_mse = [], []
    phase_transitions = []

    for s in seed_list:
        rng = np.random.default_rng(s)
        env_lb = LightBoxEnv(staged=True)
        env_bb = LightBoxEnv(staged=False)
        model_lb = CuriousForwardLearner(lr=0.06)
        model_bb = CuriousForwardLearner(lr=0.06)

        obs_lb = env_lb.reset()
        obs_bb = env_bb.reset()
        rolling_window = []
        c_lb, c_bb, c_g = [], [], []
        t_2a, t_2b = None, None

        for step_idx in range(steps):
            act = rng.uniform(-1.0, 1.0, size=2)
            next_lb = env_lb.step(act)
            mse_lb = model_lb.update(obs_lb, act, env_lb.gravity, next_lb)
            obs_lb = next_lb

            rolling_window.append(mse_lb)
            if len(rolling_window) > 25:
                rolling_window.pop(0)
                prev_phase = env_lb.phase
                env_lb.update_curriculum(float(np.mean(rolling_window)), tau=tau)
                if env_lb.phase != prev_phase:
                    rolling_window.clear()
                    if env_lb.phase == "2A_LIGHT_BOX" and t_2a is None:
                        t_2a = step_idx
                    elif env_lb.phase == "2B_FLOOR_GRAVITY" and t_2b is None:
                        t_2b = step_idx

            next_bb = env_bb.step(act)
            mse_bb = model_bb.update(obs_bb, act, env_bb.gravity, next_bb)
            obs_bb = next_bb

            c_lb.append(mse_lb)
            c_bb.append(mse_bb)
            c_g.append(env_lb.gravity)

        lb_curves.append(c_lb)
        bb_curves.append(c_bb)
        grav_curves.append(c_g)
        phase_transitions.append((t_2a or 0, t_2b or 0))
        final_lb_mse.append(float(np.mean(c_lb[-50:])))
        final_bb_mse.append(float(np.mean(c_bb[-50:])))

        test_angles = rng.uniform(-1.2, 1.2, size=200)
        test_acts = rng.uniform(-1.0, 1.0, size=(200, 2))
        drift_lb, drift_bb = [], []
        for ang, act in zip(test_angles, test_acts):
            true_next_ang = float(np.clip(ang + 0.1 * act[0], -1.5, 1.5))
            blind_obs = np.array([ang, 0.0, 0.0])
            pred_lb = model_lb.predict(blind_obs, act, 0.0)[0]
            pred_bb = model_bb.predict(blind_obs, act, 0.0)[0]
            drift_lb.append((true_next_ang - pred_lb) ** 2)
            drift_bb.append((true_next_ang - pred_bb) ** 2)
        ablation_lb_mse.append(float(np.mean(drift_lb)))
        ablation_bb_mse.append(float(np.mean(drift_bb)))

    return {
        "lb_curves": np.array(lb_curves),
        "bb_curves": np.array(bb_curves),
        "grav_curves": np.array(grav_curves),
        "final_lb": float(np.mean(final_lb_mse)),
        "final_bb": float(np.mean(final_bb_mse)),
        "ablation_lb": float(np.mean(ablation_lb_mse)),
        "ablation_bb": float(np.mean(ablation_bb_mse)),
        "mean_t2a": int(round(np.mean([p[0] for p in phase_transitions]))),
        "mean_t2b": int(round(np.mean([p[1] for p in phase_transitions]))),
    }


def main():
    parser = argparse.ArgumentParser(description="Run Light Box Learning 3-Phase Benchmark.")
    parser.add_argument("--seeds", type=int, default=5, help="Number of random seeds (default: 5)")
    parser.add_argument("--steps", type=int, default=600, help="Environment steps per seed (default: 600)")
    parser.add_argument("--tau", type=float, default=0.008, help="Prediction error graduation threshold")
    args = parser.parse_args()

    res = run_benchmark(seeds=args.seeds, steps=args.steps, tau=args.tau)
    pct_mse = 100.0 * (1.0 - res["final_lb"] / res["final_bb"])
    pct_abl = 100.0 * (1.0 - res["ablation_lb"] / res["ablation_bb"])

    print("=" * 68)
    print(f"LIGHT BOX LEARNING vs. BLACK BOX BASELINE ({args.seeds}-SEED BENCHMARK)")
    print("=" * 68)
    print(f"Final 1.0g Forward MSE  | Light Box: {res['final_lb']:.6f} "
          f"| Black Box: {res['final_bb']:.6f} (-{pct_mse:.1f}%)")
    print(f"Blind Ablation Drift    | Light Box: {res['ablation_lb']:.6f} "
          f"| Black Box: {res['ablation_bb']:.6f} (-{pct_abl:.1f}%)")
    print(f"Mean Phase Graduations  | Phase 2a: step ~{res['mean_t2a']} | Phase 2b: step ~{res['mean_t2b']}")
    print("=" * 68)

    try:
        import matplotlib.pyplot as plt
        script_dir = os.path.dirname(os.path.abspath(__file__))
        out_png = os.path.join(script_dir, "lightbox_results.png")

        steps_arr = np.arange(args.steps)
        mean_lb = np.mean(res["lb_curves"], axis=0)
        std_lb = np.std(res["lb_curves"], axis=0)
        mean_bb = np.mean(res["bb_curves"], axis=0)
        std_bb = np.std(res["bb_curves"], axis=0)
        mean_g = np.mean(res["grav_curves"], axis=0)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.7), dpi=300)
        ax1.plot(steps_arr, mean_bb, "--", color="#64748b", linewidth=1.7, label="Black Box Baseline (1.0g End-to-End)")
        ax1.fill_between(steps_arr, np.maximum(1e-5, mean_bb - std_bb), mean_bb + std_bb, color="#64748b", alpha=0.14)
        ax1.plot(steps_arr, mean_lb, color="#0f766e", linewidth=2.0, label="Light Box Curriculum (Staged)")
        ax1.fill_between(steps_arr, np.maximum(1e-5, mean_lb - std_lb), mean_lb + std_lb, color="#0f766e", alpha=0.18)
        ax1.set_yscale("log")
        ax1.set_title("Forward Prediction Error Over Training", fontsize=10, fontweight="bold", pad=8)
        ax1.set_xlabel("Environment Interaction Steps", fontsize=9)
        ax1.set_ylabel("Prediction MSE (Log Scale)", fontsize=9)
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.legend(frameon=True, fontsize=8, loc="upper right")

        ax2.plot(steps_arr, mean_g, color="#d97706", linewidth=2.1, label="Annealed Gravity g(t)")
        ax2.axvline(res["mean_t2a"], color="#0f766e", linestyle=":", linewidth=1.3,
                    label=f"Phase 2a Unlocked (~step {res['mean_t2a']})")
        ax2.axvline(res["mean_t2b"], color="#0369a1", linestyle="--", linewidth=1.3,
                    label=f"Phase 2b Gravity On (~step {res['mean_t2b']})")
        ax2.set_title("Autonomous Gravity Annealing Schedule", fontsize=10, fontweight="bold", pad=8)
        ax2.set_xlabel("Environment Interaction Steps", fontsize=9)
        ax2.set_ylabel("Effective Gravity (g)", fontsize=9)
        ax2.set_ylim(-0.05, 1.12)
        ax2.grid(True, linestyle=":", alpha=0.5)
        ax2.legend(frameon=True, fontsize=8, loc="lower right")

        plt.tight_layout()
        plt.savefig(out_png, dpi=300)
        plt.close()
        print(f"Saved benchmark plot to: {out_png}")
    except ImportError:
        print("Install matplotlib (pip install matplotlib) to export lightbox_results.png.")


if __name__ == "__main__":
    main()
