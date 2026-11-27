"""PHC batch recorder (opt-in: active only when the PHC_DUMP_DIR env var names a directory). Applied to pristine copies
(*.orig) of two files:
  * phc/env/tasks/humanoid.py   _physics_step: after every physics step (60 Hz) keep every body's position + rotation
  * phc/learning/im_amp_players.py: at the end of each im_eval batch write batch_<start idx>.npz (states, per-env progress,
    termination flags, motion keys, motion lengths, tracking error) and free the buffer; at the end of the whole evaluation
    write summary.json and exit (replaces the stray ipdb breakpoints, which hang a headless run).
  * phc/utils/motion_lib_base.py: PHC_NUM_JOBS caps the motion-loading worker count (shared machine)."""
import sys, shutil, os
root = sys.argv[1]

def fresh(p):
    if os.path.exists(p + ".orig"):
        shutil.copy(p + ".orig", p)
    else:
        shutil.copy(p, p + ".orig")
    return open(p).read()

p = f"{root}/phc/env/tasks/humanoid.py"; s = fresh(p)
old = """                else:
                    self.gym.simulate(self.sim)
        return
"""
new = """                else:
                    self.gym.simulate(self.sim)
            if os.environ.get("PHC_DUMP_DIR"):
                self.gym.refresh_rigid_body_state_tensor(self.sim)
                if not hasattr(self, "_dump_states"):
                    self._dump_states, self._dump_prog = [], []
                self._dump_states.append(self._rigid_body_state_reshaped[:, :self.num_bodies, :7].detach().cpu().numpy().copy())
                self._dump_prog.append(self.progress_buf.detach().cpu().numpy().astype(np.int32).copy())
        return
"""
assert s.count(old) == 1; open(p, "w").write(s.replace(old, new)); print("patched", p)

p = f"{root}/phc/learning/im_amp_players.py"; s = fresh(p)
old = """                except:
                    import ipdb; ipdb.set_trace()
                    print('??')
"""
assert s.count(old) == 1; s = s.replace(old, """                except:
                    print('?? eval length mismatch', all_mpjpe.shape[0], curr_max, flush=True)
""")
old = """                self.mpjpe_all.append(all_mpjpe)
"""
new = """                self.mpjpe_all.append(all_mpjpe)
                if os.environ.get("PHC_DUMP_DIR"):
                    _d = os.environ["PHC_DUMP_DIR"]; os.makedirs(_d, exist_ok=True)
                    _ml = humanoid_env._motion_lib
                    np.savez(osp.join(_d, f"batch_{humanoid_env.start_idx:07d}.npz"),
                             rb=np.stack(humanoid_env._dump_states), progress=np.stack(humanoid_env._dump_prog),
                             terminated=self.terminate_state.cpu().numpy(), keys=np.array([str(k) for k in _ml.curr_motion_keys]),
                             num_steps=_ml.get_motion_num_steps().cpu().numpy(), mpjpe=np.array([float(x) for x in all_mpjpe]),
                             dt=float(humanoid_env.dt), sim_dt=float(humanoid_env.sim_params.dt))
                    humanoid_env._dump_states, humanoid_env._dump_prog = [], []
                    print("PHC_DUMP batch", humanoid_env.start_idx, "envs", humanoid_env.num_envs, "terminated", int(self.terminate_state.sum()), flush=True)
"""
assert s.count(old) == 1; s = s.replace(old, new)
old = """                    import ipdb; ipdb.set_trace()

                    joblib.dump(failed_keys"""
new = """                    if os.environ.get("PHC_DUMP_DIR"):
                        import json
                        json.dump(dict(success_rate=float(self.success_rate), metrics_all={k: float(v) for k, v in metrics_all_print.items()},
                                       metrics_succ={k: float(v) for k, v in metrics_print.items()}, num_motions=int(humanoid_env._motion_lib._num_unique_motions),
                                       failed=[str(k) for k in failed_keys]), open(osp.join(os.environ["PHC_DUMP_DIR"], "summary.json"), "w"))
                        print("PHC_DUMP done", flush=True)
                        os._exit(0)
                    import ipdb; ipdb.set_trace()

                    joblib.dump(failed_keys"""
assert s.count(old) == 1; s = s.replace(old, new)
open(p, "w").write(s); print("patched", p)

p = f"{root}/phc/utils/motion_lib_base.py"; s = fresh(p)
old = "        num_jobs = min(mp.cpu_count(), 64)\n"
assert s.count(old) == 1
open(p, "w").write(s.replace(old, '        num_jobs = min(mp.cpu_count(), int(os.environ.get("PHC_NUM_JOBS", "64")))\n'))
print("patched", p, "| os imported:", "\nimport os" in s)
