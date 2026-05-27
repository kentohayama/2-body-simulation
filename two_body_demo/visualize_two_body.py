import numpy as np
import matplotlib.pyplot as plt

from two_body_data import sample_orbit, sample_orbit_euler, sample_orbit_verlet


def plot_orbit(t, orbit, save_path="orbit.png", title="Two-body orbit"):
    body0 = orbit[:, 0, :]
    body1 = orbit[:, 1, :]

    x0, y0 = body0[:, 1], body0[:, 2]
    x1, y1 = body1[:, 1], body1[:, 2]

    plt.figure(figsize=(6, 6))

    plt.plot(x0, y0, label="body 0")
    plt.plot(x1, y1, label="body 1")

    # 初期位置
    plt.scatter(x0[0], y0[0], marker="o", label="body 0 start")
    plt.scatter(x1[0], y1[0], marker="o", label="body 1 start")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(title)
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(save_path, dpi=200)
    plt.show()


def plot_energy(t, energies, save_path="energy.png", title="Total energy over time"):
    plt.figure(figsize=(7, 4))

    plt.plot(t, energies)
    plt.xlabel("time")
    plt.ylabel("total energy")
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(save_path, dpi=200)
    plt.show()


def main():
    # HNN 原版と同じ積分条件
    t_span = (0, 20)
    t_points = 100
    rtol = 1e-9
    seed = 0
    dt = (t_span[1] - t_span[0]) / (t_points - 1)

    # RK45 (solve_ivp デフォルト: Dormand–Prince 4(5) 次法)
    t, orbit, energies = sample_orbit(
        seed=seed,
        t_span=t_span,
        t_points=t_points,
        rtol=rtol,
    )

    print("=== RK45 (Dormand–Prince 4(5)) ===")
    print("orbit shape:", orbit.shape)
    print("rtol       :", rtol)
    print("energy first:", energies[0])
    print("energy last :", energies[-1])
    print("energy diff :", energies[-1] - energies[0])

    plot_orbit(t, orbit, save_path="orbit.png", title="Two-body orbit (RK45)")
    plot_energy(t, energies, save_path="energy.png", title="Total energy over time (RK45)")

    # オイラー法（同じ t_span, seed, 出力 100 点）
    t_e, orbit_e, energies_e = sample_orbit_euler(
        seed=seed,
        t_span=t_span,
        t_points=t_points,
    )

    print("\n=== Euler ===")
    print("orbit shape:", orbit_e.shape)
    print("dt          :", dt)
    print("energy first:", energies_e[0])
    print("energy last :", energies_e[-1])
    print("energy diff :", energies_e[-1] - energies_e[0])

    plot_orbit(
        t_e, orbit_e, save_path="orbit_euler.png", title="Two-body orbit (Euler)"
    )
    plot_energy(
        t_e, energies_e, save_path="energy_euler.png", title="Total energy over time (Euler)"
    )

    # 速度ベルレ法（同じ t_span, seed, 出力 100 点）
    t_v, orbit_v, energies_v = sample_orbit_verlet(
        seed=seed,
        t_span=t_span,
        t_points=t_points,
    )

    print("\n=== Velocity Verlet ===")
    print("orbit shape:", orbit_v.shape)
    print("dt          :", dt)
    print("energy first:", energies_v[0])
    print("energy last :", energies_v[-1])
    print("energy diff :", energies_v[-1] - energies_v[0])

    plot_orbit(
        t_v, orbit_v, save_path="orbit_verlet.png", title="Two-body orbit (Velocity Verlet)"
    )
    plot_energy(
        t_v,
        energies_v,
        save_path="energy_verlet.png",
        title="Total energy over time (Velocity Verlet)",
    )


if __name__ == "__main__":
    main()
