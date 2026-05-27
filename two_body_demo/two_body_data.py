import numpy as np
from scipy.integrate import solve_ivp


# =========================
# Energy
# =========================

def potential_energy(state):
    m1, x1, y1, _, _ = state[0]
    m2, x2, y2, _, _ = state[1]

    r = np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
    U = - m1 * m2 / r

    return U


def kinetic_energy(state):
    masses = state[:, 0]
    velocities = state[:, 3:5]

    T = 0.5 * masses * np.sum(velocities ** 2, axis=1)

    return np.sum(T)


def total_energy(state):
    return kinetic_energy(state) + potential_energy(state)


# =========================
# Dynamics
# =========================

def get_accelerations(state, epsilon=1e-9):
    accelerations = []

    for i in range(state.shape[0]):
        r_i = state[i, 1:3]

        acc_i = np.zeros(2)

        for j in range(state.shape[0]):
            if i == j:
                continue

            m_j = state[j, 0]
            r_j = state[j, 1:3]

            displacement = r_j - r_i
            distance = np.sqrt(np.sum(displacement ** 2))

            acc_i += m_j * displacement / (distance ** 3 + epsilon)

        accelerations.append(acc_i)

    return np.array(accelerations)


def update(t, flat_state):
    state = flat_state.reshape(2, 5)

    deriv = np.zeros_like(state)

    deriv[:, 1:3] = state[:, 3:5]
    deriv[:, 3:5] = get_accelerations(state)

    return deriv.reshape(-1)


# =========================
# Initial condition
# =========================

def random_config(orbit_noise=5e-2, min_radius=0.5, max_radius=1.5, seed=None):
    if seed is not None:
        np.random.seed(seed)

    state = np.zeros((2, 5))

    state[:, 0] = 1.0

    pos = np.random.rand(2) * (max_radius - min_radius) + min_radius
    r = np.sqrt(np.sum(pos ** 2))

    vel = np.flipud(pos) / (2 * r ** 1.5)
    vel[0] *= -1

    vel *= 1 + orbit_noise * np.random.randn()

    state[0, 1:3] = pos
    state[0, 3:5] = vel

    state[1, 1:3] = -pos
    state[1, 3:5] = -vel

    return state


# =========================
# Integration
# =========================

def get_orbit(state, t_span=(0, 20), t_points=100, rtol=1e-9, max_step=None):
    t_eval = np.linspace(t_span[0], t_span[1], t_points)

    kwargs = dict(
        fun=update,
        t_span=t_span,
        y0=state.reshape(-1),
        t_eval=t_eval,
        rtol=rtol,
    )
    if max_step is not None:
        kwargs["max_step"] = max_step

    solution = solve_ivp(**kwargs)

    orbit = solution.y.T.reshape(t_points, 2, 5)

    return t_eval, orbit


def get_orbit_Verlet(state, t_span=(0, 20), dt=None, t_points=100):
    if dt is not None:
        t0, t1 = t_span
        t_eval = np.arange(t0, t1 + dt * 0.5, dt)
    else:
        t_eval = np.linspace(t_span[0], t_span[1], t_points)

    n = len(t_eval)

    flat_state = state.reshape(-1).astype(float)
    orbit = np.zeros((n, 2, 5))
    orbit[0] = flat_state.reshape(2, 5)

    for i in range(1, n):
        h = t_eval[i] - t_eval[i - 1]
        current = flat_state.reshape(2, 5)
        a_i = get_accelerations(current)

        # x_{i+1} = x_i + h v_i + (h^2/2) a_i
        next_state = current.copy()
        next_state[:, 1:3] = current[:, 1:3] + h * current[:, 3:5] + 0.5 * h**2 * a_i

        a_ip1 = get_accelerations(next_state)

        # v_{i+1} = v_i + (h/2) (a_i + a_{i+1})
        next_state[:, 3:5] = current[:, 3:5] + 0.5 * h * (a_i + a_ip1)

        flat_state = next_state.reshape(-1)
        orbit[i] = next_state

    return t_eval, orbit


def get_orbit_euler(state, t_span=(0, 20), dt=None, t_points=100):
    if dt is not None:
        t0, t1 = t_span
        t_eval = np.arange(t0, t1 + dt * 0.5, dt)
    else:
        t_eval = np.linspace(t_span[0], t_span[1], t_points)

    n = len(t_eval)

    flat_state = state.reshape(-1).astype(float)
    orbit = np.zeros((n, 2, 5))
    orbit[0] = flat_state.reshape(2, 5)

    for i in range(1, n):
        step = t_eval[i] - t_eval[i - 1]
        deriv = update(t_eval[i - 1], flat_state)
        flat_state = flat_state + step * deriv
        orbit[i] = flat_state.reshape(2, 5)

    return t_eval, orbit


def sample_orbit(seed=0, t_span=(0, 20), t_points=100, rtol=1e-9, max_step=None):
    state0 = random_config(seed=seed)
    t, orbit = get_orbit(
        state0, t_span=t_span, t_points=t_points, rtol=rtol, max_step=max_step
    )

    energies = np.array([total_energy(orbit[i]) for i in range(len(t))])

    return t, orbit, energies


def sample_orbit_euler(seed=0, t_span=(0, 20), dt=None, t_points=100):
    state0 = random_config(seed=seed)
    t, orbit = get_orbit_euler(state0, t_span=t_span, dt=dt, t_points=t_points)

    energies = np.array([total_energy(orbit[i]) for i in range(len(t))])

    return t, orbit, energies


def sample_orbit_verlet(seed=0, t_span=(0, 20), dt=None, t_points=100):
    state0 = random_config(seed=seed)
    t, orbit = get_orbit_Verlet(state0, t_span=t_span, dt=dt, t_points=t_points)

    energies = np.array([total_energy(orbit[i]) for i in range(len(t))])

    return t, orbit, energies
