"""Opt-in state recorder for ProtoMotions (active only when PM_DUMP_DIR is set): record every body's position + rotation after
each physics step (60 Hz) in the Isaac Gym simulator, and write one npz per evaluation episode batch."""
import sys, shutil
root = sys.argv[1]
p = f"{root}/protomotions/simulator/isaacgym/simulator.py"; s = open(p).read()
if "PM_DUMP_DIR" not in s:
    shutil.copy(p, p + ".orig")
    old = """            self._simulate()
            if self.device.type == "cpu":
                self._gym.fetch_results(self._sim, True)
"""
    new = """            self._simulate()
            if self.device.type == "cpu":
                self._gym.fetch_results(self._sim, True)
            if __import__("os").environ.get("PM_DUMP_DIR"):
                self._gym.refresh_rigid_body_state_tensor(self._sim)
                if not hasattr(self, "_dump_states"):
                    self._dump_states = []
                self._dump_states.append(torch.cat([self._rigid_body_pos, self._rigid_body_rot], dim=-1).detach().cpu().numpy().copy())
"""
    assert s.count(old) == 1, "simulator.py anchor"
    open(p, "w").write(s.replace(old, new)); print("patched", p)
p = f"{root}/protomotions/agents/evaluators/mimic_evaluator.py"; s = open(p).read()
if "PM_DUMP_DIR" not in s:
    shutil.copy(p, p + ".orig")
    old1 = """        obs = self.agent.add_agent_info_to_obs(obs)
        obs_td = self.agent.obs_dict_to_tensordict(obs)

        for _ in range(max_len):
"""
    new1 = """        obs = self.agent.add_agent_info_to_obs(obs)
        obs_td = self.agent.obs_dict_to_tensordict(obs)
        _pm_dump = __import__("os").environ.get("PM_DUMP_DIR")
        if _pm_dump:
            self.env.simulator._dump_states = []
            _pm_dones = []

        for _ in range(max_len):
"""
    assert s.count(old1) == 1, "evaluator anchor 1"
    s = s.replace(old1, new1)
    old2 = """            self.update_metrics_from_env_extras(
                metrics, extras, active_env_ids, active_motion_ids, actions=actions
            )
"""
    new2 = """            self.update_metrics_from_env_extras(
                metrics, extras, active_env_ids, active_motion_ids, actions=actions
            )
            if _pm_dump:
                _pm_dones.append(torch.stack([dones, terminated]).detach().cpu().numpy().copy())
        if _pm_dump:
            import numpy as _np, os as _os
            _sim = self.env.simulator
            _n = len(active_env_ids)
            _os.makedirs(_pm_dump, exist_ok=True)
            _np.savez(_os.path.join(_pm_dump, f"episode_{int(active_motion_ids[0])}.npz"),
                      rb=_np.stack(_sim._dump_states)[:, :_n], dones=_np.stack(_pm_dones)[:, :, :_n],
                      motion_ids=active_motion_ids.cpu().numpy(), motion_lengths=motion_lengths.cpu().numpy(), dt=float(self.env.dt),
                      body_names=_np.array(_sim._gym.get_asset_rigid_body_names(_sim._humanoid_asset)))
            print("PM_DUMP written", _pm_dump, int(active_motion_ids[0]), flush=True)
            _sim._dump_states = []
"""
    assert s.count(old2) == 1, "evaluator anchor 2"
    open(p, "w").write(s.replace(old2, new2)); print("patched", p)
