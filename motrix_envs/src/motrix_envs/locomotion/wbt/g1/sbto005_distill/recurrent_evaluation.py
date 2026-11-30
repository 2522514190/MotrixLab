# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Small training-time checks; final acceptance uses the MuJoCo physical scorer."""

import numpy as np
import torch

from motrix_envs.locomotion.wbt.g1.sbto005_distill.evaluation import score
from motrix_envs.locomotion.wbt.g1.sbto005_distill.policy import student_terms
from motrix_envs.locomotion.wbt.g1.sbto005_distill.recurrent_depth import RecurrentDepth
from motrix_envs.locomotion.wbt.g1.sbto005_distill.rollout import make_env


@torch.no_grad()
def quick_evaluate(model, count, seed, device, strength):
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        env = make_env(count, seed, evaluation=True, unfiltered_box=True)
        state = env.init_state()
        noise = RecurrentDepth(count, device, seed + 89471)
        columns = student_terms(env).to(device)
        h = torch.zeros(1, count, 256, device=device)
        motion = env.command_terms["motion"].clip
        reference = motion.extensions["object_pos_w"].data.numpy()
        live = torch.ones(count, dtype=torch.bool)
        lengths = torch.full((count,), len(reference), dtype=torch.long)
        complete = torch.zeros_like(live)
        positions, speeds, ages = [], [], []
        for frame in range(len(reference)):
            fresh = torch.nonzero(state.episode_steps == 0).flatten()
            depth, age = noise.observe(env, fresh, strength)
            action, h = model(state.obs.policy.to(device).index_select(1, columns), depth.float(), h)
            state = env.step(action.cpu())
            h *= (~state.done.to(device)).reshape(1, -1, 1)
            positions.append(env.sim_data["object_pos"].clone())
            speeds.append(env.sim_data["object_lin_vel"].norm(dim=-1).clone())
            ages.append(age.cpu())
            done = live & state.done
            lengths[done] = frame + 1
            complete[done] = state.metrics["episode_clip_end"][done]
            live &= ~done
            if not live.any():
                break
        pos, speed = torch.stack(positions).numpy(), torch.stack(speeds).numpy()
        rows = [
            score(pos[:length, lane], speed[:length, lane], reference, bool(complete[lane]))
            for lane, length in enumerate(lengths.tolist())
        ]
        return {
            "quick/strict_box_success_rate": sum(r["success"] for r in rows) / count,
            "quick/stable_lift_rate": sum(r["lift_start"] is not None for r in rows) / count,
            "quick/stable_setdown_rate": sum(r["setdown_start"] is not None for r in rows) / count,
            "quick/complete_episode_rate": float(complete.float().mean()),
            "quick/depth_age_max_s": float(torch.cat(ages).max()) * 0.02,
            "quick/median_final_box_error_m": float(np.median([r["final_position_error_m"] for r in rows])),
        }
