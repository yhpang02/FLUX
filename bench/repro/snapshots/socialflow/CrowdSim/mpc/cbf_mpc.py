"""MPC + Control Barrier Function (CBF) agent for CrowdSim.

Original algorithm from:
    pref_nav/src/rl_planner_stable/src/sac_rgbd/utils/cbf_nav.py

Adapted for CrowdSim:
  - Standalone module (no pref_nav path dependency)
  - ``CBFMPCAgent.act()`` interface mirrors nav_manager conventions:
      inputs  : world-frame robot pose, goal, obstacle list
      output  : normalised action [v_lin, v_ang] ∈ [-1, 1]
  - Supports up to ``n_obs_max`` obstacles (dynamic + static mixed)
  - Automatic warm-start across steps; reset on episode boundary

Dependencies: casadi, numpy
"""

from __future__ import annotations

import logging
import math
import numpy as np

try:
    import casadi as ca
    _CASADI_AVAILABLE = True
except ImportError:
    _CASADI_AVAILABLE = False

_log = logging.getLogger("CrowdSim.CBF")


class CBFMPCAgent:
    """Model Predictive Controller with Control Barrier Function constraints.

    The robot's motion model is a differential-drive unicycle:
        dx/dt = v * cos(θ)
        dy/dt = v * sin(θ)
        dθ/dt = ω

    Obstacles (dynamic and/or static) are represented as point obstacles
    with constant-velocity prediction.  Static obstacles pass vx=vy=0.

    Parameters
    ----------
    max_linear_vel, max_angular_vel :
        Maximum speeds in m/s and rad/s (also used for normalisation).
    robot_radius :
        Physical robot radius in metres.
    safety_margin :
        Extra clearance beyond robot_radius for CBF constraint.
    cbf_gamma :
        CBF decay coefficient γ ∈ (0, 1).
    n_obs_max :
        Maximum number of obstacles the solver handles per step.
    horizon :
        MPC prediction horizon (steps).  Dynamics + stage cost are evaluated
        over the full horizon.
    cbf_horizon :
        Number of leading steps (``k < cbf_horizon``) on which CBF obstacle
        constraints are enforced.  Should be ``<= horizon``.  Keeping this
        small (e.g. 5) avoids over-constraining the NLP with long-horizon
        constant-velocity predictions that would otherwise shrink the
        feasible set to nothing in crowds.
    dt :
        Timestep in seconds for the MPC dynamics integration and
        constant-velocity obstacle prediction.  Should match the calling
        rate of ``act()`` (i.e. the environment step time) so that the
        internal unicycle model and the predicted obstacle positions agree
        with reality.

    Usage
    -----
    >>> agent = CBFMPCAgent(max_linear_vel=1.0, max_angular_vel=1.0)
    >>> v_norm, w_norm = agent.act(
    ...     robot_pose=[x, y, theta],
    ...     goal_pos=[gx, gy],
    ...     obstacles=[[ox, oy, vx, vy], ...],
    ... )
    """

    def __init__(
        self,
        max_linear_vel:  float = 1.0,
        max_angular_vel: float = 1.0,
        robot_radius:    float = 0.3,
        safety_margin:   float = 0.3,
        cbf_gamma:       float = 0.8,
        n_obs_max:       int   = 10,
        horizon:         int   = 20,
        cbf_horizon:     int   = 5,
        dt:              float = 0.1,
    ) -> None:
        if not _CASADI_AVAILABLE:
            raise ImportError(
                "CasADi is required for CBFMPCAgent.  "
                "Install with: pip install casadi"
            )

        self.max_v        = float(max_linear_vel)
        self.max_w        = float(max_angular_vel)
        self.robot_radius = float(robot_radius)
        self.safety_dist  = float(safety_margin)
        self.cbf_gamma    = float(cbf_gamma)
        self.n_obs_max    = int(n_obs_max)
        self.horizon      = int(horizon)
        self.cbf_horizon  = min(int(cbf_horizon), self.horizon)
        self.dt           = float(dt)

        self.obs_dim = 4   # [x, y, vx, vy] per obstacle
        self.n_states   = 3   # [x, y, theta]
        self.n_controls = 2   # [v, omega]

        # Warm-start buffers
        self._prev_u_opt: list | None = None
        self._prev_x_opt: list | None = None
        self.last_solve_success = True

        self._build_solver()

    # ─────────────────────────────────────────────────────────────
    # Solver construction
    # ─────────────────────────────────────────────────────────────

    def _build_solver(self) -> None:
        """Build the CasADi NLP solver (called once in __init__)."""
        n_s = self.n_states
        n_c = self.n_controls
        H   = self.horizon
        K   = self.n_obs_max
        H_cbf = self.cbf_horizon
        dt  = self.dt

        opt_vars, lbx, ubx = [], [], []
        g, lbg, ubg = [], [], []

        # ── Initial state decision variable ──────────────────────
        X0 = ca.SX.sym("X0", n_s)
        opt_vars.append(X0)
        lbx.extend([-ca.inf] * n_s)
        ubx.extend([ ca.inf] * n_s)

        # ── Parameter vector: [x0(3), goal(3), obstacles(K*4)] ───
        P = ca.SX.sym("P", n_s * 2 + K * self.obs_dim)

        # Initial state equality constraint
        g.append(X0 - P[:n_s])
        lbg.extend([0] * n_s)
        ubg.extend([0] * n_s)

        def unicycle(x, u):
            return ca.vertcat(u[0] * ca.cos(x[2]),
                               u[0] * ca.sin(x[2]),
                               u[1])

        X_list = [X0]
        U_list = []
        cost   = 0.0

        for k in range(H):
            # ── Control Uk ─────────────────────────────────────────
            Uk = ca.SX.sym(f"U_{k}", n_c)
            opt_vars.append(Uk)
            U_list.append(Uk)
            lbx.extend([0.0,        -self.max_w])   # v ≥ 0 (forward only)
            ubx.extend([self.max_v,  self.max_w])

            # ── Next state Xk+1 ────────────────────────────────────
            Xk1 = ca.SX.sym(f"X_{k+1}", n_s)
            opt_vars.append(Xk1)
            X_list.append(Xk1)
            lbx.extend([-ca.inf] * n_s)
            ubx.extend([ ca.inf] * n_s)

            # Multiple-shooting dynamics constraint
            g.append(Xk1 - (X_list[k] + unicycle(X_list[k], Uk) * dt))
            lbg.extend([0] * n_s)
            ubg.extend([0] * n_s)

            # ── Stage cost ─────────────────────────────────────────
            cost += 5.0  * ca.sumsqr(X_list[k][:2] - P[n_s:n_s+2])   # goal pos
            cost += 1.0  * (X_list[k][2] - P[n_s+2])**2               # goal heading
            cost += 0.01 * (Uk[0]**2 + Uk[1]**2)                      # control effort
            if k > 0:
                cost += 0.0 * ca.sumsqr(Uk - U_list[k-1])             # smoothness

            # ── CBF obstacle constraints ───────────────────────────
            # Only enforced for the first H_cbf steps.  Beyond that the
            # constant-velocity predictions are too unreliable to justify
            # tightening the feasible set, so we skip them (the MPC cost +
            # dynamics still apply over the full horizon).
            if k >= H_cbf:
                continue

            for obs_i in range(K):
                base  = n_s * 2 + obs_i * self.obs_dim
                ox_k  = P[base]     + k * dt * P[base + 2]   # constant-vel pred
                oy_k  = P[base + 1] + k * dt * P[base + 3]

                safe_r   = self.robot_radius + self.safety_dist
                dist_sq  = ca.sumsqr(X_list[k][:2] - ca.vertcat(ox_k, oy_k))
                h        = dist_sq - safe_r ** 2

                v_rel_x  = Uk[0] * ca.cos(X_list[k][2]) - P[base + 2]
                v_rel_y  = Uk[0] * ca.sin(X_list[k][2]) - P[base + 3]
                h_dot    = (2 * (X_list[k][0] - ox_k) * v_rel_x +
                             2 * (X_list[k][1] - oy_k) * v_rel_y)

                # Empty slots are sent far away (1e4 m) in ``act()``, so
                # ``h >> 0`` and this constraint is trivially satisfied.
                cbf_con  = h_dot + self.cbf_gamma * h
                g.append(cbf_con)
                lbg.append(0.0)
                ubg.append(ca.inf)

        # ── Terminal cost ──────────────────────────────────────────
        cost += 10.0 * (5.0 * ca.sumsqr(X_list[-1][:2] - P[n_s:n_s+2]) +
                         1.0 * (X_list[-1][2] - P[n_s+2])**2)

        nlp = {
            "f": cost,
            "x": ca.vertcat(*opt_vars),
            "g": ca.vertcat(*g),
            "p": P,
        }
        self.solver = ca.nlpsol("cbf_mpc", "ipopt", nlp, {
            "ipopt": {
                "max_iter":       100,
                "print_level":    0,
                "acceptable_tol": 1e-3,
                "linear_solver":  "mumps",
            },
            "print_time": 0,
        })
        self.lbx, self.ubx = lbx, ubx
        self.lbg, self.ubg = lbg, ubg

    # ─────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────

    def act(
        self,
        robot_pose:  "list | np.ndarray",   # [x, y, theta]
        goal_pos:    "list | np.ndarray",   # [gx, gy]
        obstacles:   "list | np.ndarray",   # [[x,y,vx,vy], ...]
        world_pose:  "list | np.ndarray | None" = None,
    ) -> tuple[float, float]:
        """Compute normalised [v_lin, v_ang] ∈ [-1, 1].

        ``world_pose`` (optional, world-frame [x, y, yaw]) is used only for
        warm-start: it tells the solver where the robot actually is so the
        previous solution can be shifted from the old robot frame into the
        new one.  When omitted, the warm-start is used as-is in the current
        robot frame.

        Returns (0.0, 0.0) on solver failure so the robot stops and waits for
        the infeasible region to clear (obstacles move away).
        """
        robot_pose = np.asarray(robot_pose, dtype=float)
        goal_pos   = np.asarray(goal_pos,   dtype=float)

        target_theta = math.atan2(goal_pos[1] - robot_pose[1],
                                  goal_pos[0] - robot_pose[0])
        goal_state = np.array([goal_pos[0], goal_pos[1], target_theta])

        # Pack obstacle parameter vector (pad to n_obs_max).
        # Unused slots are filled with zeros *and* tracked via
        # ``n_obs_actual`` so the solver can disable their constraints.
        # Using a count (rather than position-based has_obs) avoids the bug
        # where a real obstacle at exactly [0, 0] in robot-local frame was
        # mistaken for an empty slot.
        obs_arr  = np.asarray(obstacles, dtype=float) if len(obstacles) > 0 \
                   else np.zeros((0, self.obs_dim))
        n_obs_actual = min(len(obs_arr), self.n_obs_max)

        obs_data = np.zeros(self.n_obs_max * self.obs_dim, dtype=float)
        if n_obs_actual > 0:
            obs_data[:n_obs_actual * self.obs_dim] = \
                obs_arr[:n_obs_actual].flatten()

        # Push invalid (empty) slots far away so their CBF constraints
        # (``h = dist² - safe_r² >> 0``) are trivially satisfied — without
        # relying on a position-based ``has_obs`` check that would wrongly
        # drop a real obstacle sitting at exactly [0, 0] in robot-local frame.
        if n_obs_actual < self.n_obs_max:
            _FAR = 1e4   # metres — effectively "infinity" for the NLP
            empty_sl = slice(n_obs_actual * self.obs_dim,
                             self.n_obs_max * self.obs_dim)
            obs_data[empty_sl][0::4] = _FAR   # x
            obs_data[empty_sl][1::4] = _FAR   # y
            # vx, vy left as 0 (static, won't approach)

        param_vec = np.concatenate([robot_pose, goal_state, obs_data])

        # Warm-start initial guess (shifted into the current robot frame when
        # world_pose is supplied).
        if world_pose is not None:
            world_pose = np.asarray(world_pose, dtype=float)
        x0_guess = self._make_initial_guess(robot_pose, world_pose=world_pose)

        n_obs_in = (np.asarray(obstacles).shape[0]
                    if len(np.asarray(obstacles)) > 0 else 0)

        try:
            sol = self.solver(
                x0=x0_guess,
                p=param_vec,
                lbx=self.lbx,
                ubx=self.ubx,
                lbg=self.lbg,
                ubg=self.ubg,
            )
        except Exception as e:  # noqa: BLE001
            # Solver crashed (CasADi exception) — log + fallback.
            _log.warning(
                "CBF solver crashed: %s | robot=%.2f,%.2f  goal=%.2f,%.2f"
                "  n_obs=%d",
                e, *robot_pose[:2], *goal_pos[:2], n_obs_in,
            )
            self._prev_u_opt = None
            self._prev_x_opt = None
            self._prev_world_pose = None
            self.last_solve_success = False
            return 0.0, 0.0

        stats = self.solver.stats()
        if not stats.get("success", False):
            # IPOPT infeasible — log details for debugging.
            _log.warning(
                "CBF infeasible (return_status=%s) | robot=%.2f,%.2f,%+.2f"
                "  goal=%.2f,%.2f  n_obs=%d  iter=%s",
                stats.get("return_status", "?"),
                *robot_pose[:2], robot_pose[2],
                *goal_pos[:2], n_obs_in, stats.get("iter_count", "?"),
            )
            self._prev_u_opt = None
            self._prev_x_opt = None
            self._prev_world_pose = None
            self.last_solve_success = False
            return 0.0, 0.0

        # Parse solution
        flat = sol["x"].full().flatten()
        u_opt, x_opt = self._parse_solution(flat, robot_pose)
        self._prev_u_opt = u_opt
        self._prev_x_opt = x_opt
        self._prev_world_pose = world_pose   # remember for next warm-start
        self.last_solve_success = True

        v_real, w_real = float(u_opt[0][0]), float(u_opt[0][1])
        v_norm = float(np.clip(v_real / self.max_v,  0.0,  1.0))
        w_norm = float(np.clip(w_real / self.max_w, -1.0,  1.0))
        return v_norm, w_norm

    def reset(self) -> None:
        """Clear warm-start buffers (call at episode boundary)."""
        self._prev_u_opt = None
        self._prev_x_opt = None
        self._prev_world_pose = None

    # ─────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────

    def _make_initial_guess(
        self,
        robot_pose: np.ndarray,
        world_pose: np.ndarray | None = None,
    ) -> list:
        n_s, n_c, H = self.n_states, self.n_controls, self.horizon
        if self._prev_u_opt is None:
            return [0.0] * (n_s + H * (n_c + n_s))

        prev_world = self._prev_world_pose
        if prev_world is not None and world_pose is not None:
            # Transform the previous trajectory from the old robot frame into
            # the new robot frame via world coordinates.  This keeps the
            # warm-start consistent when the robot has moved / turned.
            ox, oy, oyaw = float(prev_world[0]), float(prev_world[1]), \
                float(prev_world[2])
            nx, ny, nyaw = float(world_pose[0]), float(world_pose[1]), \
                float(world_pose[2])
            cy, sy = math.cos(-nyaw), math.sin(-nyaw)   # world → new-robot
            # Convert old robot-frame states to world frame.
            x_opt_world = [np.array([ox, oy, oyaw])]
            for s in self._prev_x_opt[1:]:
                wx = ox + s[0] * math.cos(oyaw) - s[1] * math.sin(oyaw)
                wy = oy + s[0] * math.sin(oyaw) + s[1] * math.cos(oyaw)
                wtheta = s[2] + oyaw
                x_opt_world.append(np.array([wx, wy, wtheta]))
        else:
            x_opt_world = None

        x0 = list(robot_pose)
        for k in range(H):
            # Control (v, ω) is frame-agnostic — reuse directly.
            u = self._prev_u_opt[k + 1] if k + 1 < len(self._prev_u_opt) \
                else self._prev_u_opt[-1]
            x0.extend(u)

            if x_opt_world is not None and k + 1 < len(x_opt_world):
                w = x_opt_world[k + 1]
                dx, dy = w[0] - float(world_pose[0]), \
                    w[1] - float(world_pose[1])
                x0.extend([dx * cy - dy * sy,
                           dx * sy + dy * cy,
                           float(w[2]) - float(world_pose[2])])
            else:
                x0.extend(self._prev_x_opt[k + 1])
        return x0

    def _parse_solution(
        self,
        flat: np.ndarray,
        robot_pose: np.ndarray,
    ) -> tuple[list, list]:
        n_s, n_c, H = self.n_states, self.n_controls, self.horizon
        u_opt = []
        x_opt = [robot_pose.copy()]
        idx = n_s   # skip X0
        for _ in range(H):
            u_opt.append(flat[idx: idx + n_c])
            idx += n_c
            x_opt.append(flat[idx: idx + n_s])
            idx += n_s
        return u_opt, x_opt
