"""Trajectory-tracking MPC implementations shared by CrowdSim policies."""

from __future__ import annotations

import casadi as ca
import numpy as np
from scipy.interpolate import interp1d


class OfficialNavDPMPCController:
    """Faithful implementation of NavDP's official geometric-path MPC.

    Dynamics, reference sampling, constraints, solver settings and warm-start
    behaviour match ``NavDP/utils_tasks/tracking_utils.py::MPC_Controller``.
    """

    def __init__(
        self,
        global_planed_traj,
        N=15,
        desired_v=0.5,
        v_max=0.5,
        w_max=0.5,
        ref_gap=3,
        prediction_dt=0.1,
        interpolation_ratio=50,
        position_weight=10.0,
        heading_weight=0.0,
        linear_control_weight=0.02,
        angular_control_weight=0.15,
        solver_max_iterations=100,
        solver_acceptable_tolerance=1e-8,
        solver_acceptable_objective_change=1e-6,
    ):
        self.N = int(N)
        self.desired_v = float(desired_v)
        self.ref_gap = int(ref_gap)
        self.T = float(prediction_dt)
        self.interpolation_ratio = int(interpolation_ratio)
        self.ref_traj = self.make_ref_denser(
            global_planed_traj, self.interpolation_ratio
        )
        self.ref_traj_len = self.N // self.ref_gap + 1

        opti = ca.Opti()
        controls = opti.variable(self.N, 2)
        linear, angular = controls[:, 0], controls[:, 1]
        states = opti.variable(self.N + 1, 3)
        initial_state = opti.parameter(3)
        reference = opti.parameter(3 * self.ref_traj_len)

        dynamics = lambda state, control: ca.vertcat(
            control[0] * ca.cos(state[2]),
            control[0] * ca.sin(state[2]),
            control[1],
        )
        opti.subject_to(states[0, :] == initial_state.T)
        for index in range(self.N):
            next_state = (
                states[index, :]
                + dynamics(states[index, :], controls[index, :]).T * self.T
            )
            opti.subject_to(states[index + 1, :] == next_state)

        position_cost = np.diag([
            float(position_weight),
            float(position_weight),
            float(heading_weight),
        ])
        control_cost = np.diag(
            [float(linear_control_weight), float(angular_control_weight)]
        )
        objective = 0
        for index in range(self.N):
            objective += ca.mtimes(
                [controls[index, :], control_cost, controls[index, :].T]
            )
            if index % self.ref_gap == 0:
                ref_index = index // self.ref_gap
                error = (
                    states[index, :]
                    - reference[ref_index * 3:ref_index * 3 + 3].T
                )
                objective += ca.mtimes([error, position_cost, error.T])
        opti.minimize(objective)
        opti.subject_to(opti.bounded(0.0, linear, float(v_max)))
        opti.subject_to(opti.bounded(-float(w_max), angular, float(w_max)))
        opti.solver("ipopt", {
            "ipopt.max_iter": int(solver_max_iterations),
            "ipopt.print_level": 0,
            "print_time": 0,
            "ipopt.acceptable_tol": float(solver_acceptable_tolerance),
            "ipopt.acceptable_obj_change_tol": float(
                solver_acceptable_objective_change
            ),
        })

        self.opti = opti
        self.opt_xs = reference
        self.opt_x0 = initial_state
        self.opt_controls = controls
        self.opt_states = states
        self.last_opt_x_states = None
        self.last_opt_u_controls = None

    @staticmethod
    def make_ref_denser(ref_traj, ratio=50):
        ref_traj = np.asarray(ref_traj)
        original = np.arange(len(ref_traj))
        dense = np.linspace(0, len(ref_traj) - 1, num=len(ref_traj) * ratio)
        interpolate_x = interp1d(original, ref_traj[:, 0], kind="linear")
        interpolate_y = interp1d(original, ref_traj[:, 1], kind="linear")
        return np.stack((interpolate_x(dense), interpolate_y(dense)), axis=1)

    def find_reference_traj(self, state, global_planed_traj):
        nearest = int(np.argmin(
            np.linalg.norm(global_planed_traj - state[:2].reshape(1, 2), axis=1)
        ))
        cumulative = np.cumsum(
            np.linalg.norm(np.diff(global_planed_traj, axis=0), axis=1)
        )
        nearest = min(nearest, len(cumulative) - 1)
        desired_arc = self.desired_v * self.ref_gap * self.T
        points = []
        for index in range(nearest, len(global_planed_traj) - 1):
            if cumulative[index] - cumulative[nearest] >= desired_arc * len(points):
                points.append(global_planed_traj[index])
                if len(points) == self.ref_traj_len:
                    break
        while len(points) < self.ref_traj_len:
            points.append(global_planed_traj[-1])
        return np.asarray(points)

    def solve(self, state):
        reference = self.find_reference_traj(state, self.ref_traj)
        reference = np.concatenate(
            (reference, np.zeros((len(reference), 1))), axis=1
        )
        self.opti.set_value(self.opt_xs, reference.reshape(-1, 1))
        initial_controls = (
            np.zeros((self.N, 2))
            if self.last_opt_u_controls is None else self.last_opt_u_controls
        )
        initial_states = (
            np.zeros((self.N + 1, 3))
            if self.last_opt_x_states is None else self.last_opt_x_states
        )
        self.opti.set_value(self.opt_x0, state)
        self.opti.set_initial(self.opt_controls, initial_controls)
        self.opti.set_initial(self.opt_states, initial_states)
        solution = self.opti.solve()
        self.last_opt_u_controls = solution.value(self.opt_controls)
        self.last_opt_x_states = solution.value(self.opt_states)
        return self.last_opt_u_controls, self.last_opt_x_states

    def reset(self):
        self.last_opt_x_states = None
        self.last_opt_u_controls = None


# Backward-compatible import name; new configuration and code should use the
# explicit OfficialNavDPMPCController name.
NavDPMPCController = OfficialNavDPMPCController


class TrajectoryTrendMPCController:
    """Track every time-indexed waypoint and its tangent heading.

    Unlike the official NavDP tracker, this controller does not discard the
    trajectory timestamps through dense spatial interpolation and sparse
    arc-length sampling.  One generated waypoint maps to one MPC prediction
    step, so bends later in the horizon affect the current control immediately.
    """

    def __init__(
        self,
        planned_trajectory,
        *,
        N=15,
        prediction_dt=0.1,
        v_max=1.0,
        w_max=1.0,
        position_weight=10.0,
        heading_weight=2.0,
        terminal_position_weight=20.0,
        terminal_heading_weight=4.0,
        linear_control_weight=0.02,
        angular_control_weight=0.05,
        linear_delta_weight=0.05,
        angular_delta_weight=0.1,
        solver_max_iterations=100,
        solver_acceptable_tolerance=1e-8,
        solver_acceptable_objective_change=1e-6,
    ):
        trajectory = np.asarray(planned_trajectory, dtype=np.float64)
        if trajectory.ndim != 2 or trajectory.shape[1] != 2 or len(trajectory) < 2:
            raise ValueError("planned_trajectory must be [H,2] with H >= 2")
        self.trajectory = trajectory
        self.N = int(N)
        self.T = float(prediction_dt)
        self.progress_index = 0

        opti = ca.Opti()
        controls = opti.variable(self.N, 2)
        states = opti.variable(self.N + 1, 3)
        initial_state = opti.parameter(3)
        reference = opti.parameter(self.N, 3)

        opti.subject_to(states[0, :] == initial_state.T)
        for index in range(self.N):
            theta = states[index, 2]
            linear = controls[index, 0]
            angular = controls[index, 1]
            derivative = ca.horzcat(
                linear * ca.cos(theta), linear * ca.sin(theta), angular
            )
            opti.subject_to(
                states[index + 1, :] == states[index, :] + derivative * self.T
            )

        objective = 0
        for index in range(self.N):
            position_error = states[index + 1, :2] - reference[index, :2]
            heading_error = ca.atan2(
                ca.sin(states[index + 1, 2] - reference[index, 2]),
                ca.cos(states[index + 1, 2] - reference[index, 2]),
            )
            objective += float(position_weight) * ca.sumsqr(position_error)
            objective += float(heading_weight) * heading_error**2
            objective += float(linear_control_weight) * controls[index, 0] ** 2
            objective += float(angular_control_weight) * controls[index, 1] ** 2
            if index > 0:
                delta = controls[index, :] - controls[index - 1, :]
                objective += float(linear_delta_weight) * delta[0] ** 2
                objective += float(angular_delta_weight) * delta[1] ** 2

        terminal_position_error = states[-1, :2] - reference[-1, :2]
        terminal_heading_error = ca.atan2(
            ca.sin(states[-1, 2] - reference[-1, 2]),
            ca.cos(states[-1, 2] - reference[-1, 2]),
        )
        objective += float(terminal_position_weight) * ca.sumsqr(
            terminal_position_error
        )
        objective += float(terminal_heading_weight) * terminal_heading_error**2
        opti.minimize(objective)
        opti.subject_to(opti.bounded(0.0, controls[:, 0], float(v_max)))
        opti.subject_to(opti.bounded(-float(w_max), controls[:, 1], float(w_max)))
        opti.solver("ipopt", {
            "ipopt.max_iter": int(solver_max_iterations),
            "ipopt.print_level": 0,
            "print_time": 0,
            "ipopt.acceptable_tol": float(solver_acceptable_tolerance),
            "ipopt.acceptable_obj_change_tol": float(
                solver_acceptable_objective_change
            ),
        })
        self.opti = opti
        self.initial_state = initial_state
        self.reference = reference
        self.controls = controls
        self.states = states
        self.last_controls = None
        self.last_states = None

    def build_reference(self, state):
        state = np.asarray(state, dtype=np.float64)
        nearest = int(np.argmin(np.linalg.norm(
            self.trajectory - state[:2].reshape(1, 2), axis=1
        )))
        # At 30 Hz the robot cannot legitimately skip many 0.1-second
        # waypoints in one control step.  Limit forward jumps so a looping or
        # self-near generated path cannot snap the tracker to its far end.
        nearest = min(nearest, self.progress_index + 1)
        self.progress_index = max(self.progress_index, nearest)
        indices = np.minimum(
            self.progress_index + np.arange(self.N), len(self.trajectory) - 1
        )
        points = self.trajectory[indices]
        segments = np.diff(np.vstack((state[:2], points)), axis=0)
        headings = np.empty(self.N, dtype=np.float64)
        previous_heading = float(state[2])
        for index, segment in enumerate(segments):
            if np.linalg.norm(segment) > 1e-6:
                raw_heading = float(np.arctan2(segment[1], segment[0]))
                previous_heading += float(np.arctan2(
                    np.sin(raw_heading - previous_heading),
                    np.cos(raw_heading - previous_heading),
                ))
            headings[index] = previous_heading
        return np.column_stack((points, headings))

    def solve(self, state):
        state = np.asarray(state, dtype=np.float64)
        reference = self.build_reference(state)
        self.opti.set_value(self.initial_state, state)
        self.opti.set_value(self.reference, reference)
        if self.last_controls is None:
            initial_controls = np.zeros((self.N, 2), dtype=np.float64)
            initial_states = np.repeat(state[None], self.N + 1, axis=0)
        else:
            initial_controls = np.vstack((self.last_controls[1:], self.last_controls[-1:]))
            initial_states = np.vstack((self.last_states[1:], self.last_states[-1:]))
            initial_states[0] = state
        self.opti.set_initial(self.controls, initial_controls)
        self.opti.set_initial(self.states, initial_states)
        solution = self.opti.solve()
        self.last_controls = solution.value(self.controls)
        self.last_states = solution.value(self.states)
        return self.last_controls, self.last_states

    def reset(self):
        self.progress_index = 0
        self.last_controls = None
        self.last_states = None
