import argparse
import os
import importlib.util

import numpy as np
from PIL import Image
from tqdm import tqdm
from ray.rllib.algorithms.algorithm import Algorithm
import torch

from env.utils_v1 import (
    find_top_left,
    calc_action_mask,
    calc_upsampling_loc,
    get_powermap,
    get_stats,
    calc_optimal_locations,
    calc_random_locations,
    coverage_thresholds,
)

try:
    from autobs.pmnet_adapter import infer_pmnet
except ImportError:
    from pmnet_adapter import infer_pmnet

def _load_sionna_visualizer():
    sionna_path = os.path.join(os.path.dirname(__file__), "visualize", "sionna_vis.py")
    if not os.path.exists(sionna_path):
        return None
    spec = importlib.util.spec_from_file_location("sionna_vis", sionna_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, "Sionna_Visualizer", None)


def _load_city_map(path):
    img = Image.open(path).convert("L")
    return np.asarray(img, dtype=np.float32)


def _resize_crop(crop, size=(256, 256)):
    crop_u8 = crop.astype(np.uint8)
    unique_vals = np.unique(crop_u8)
    is_binary = len(unique_vals) <= 3 and set(unique_vals.tolist()).issubset({0, 255})
    resample = Image.NEAREST if is_binary else Image.BILINEAR
    img = Image.fromarray(crop_u8)
    img = img.resize(size, resample=resample)
    out = np.asarray(img, dtype=np.float32) / 255.0
    if is_binary:
        out = (out >= 0.5).astype(np.float32)
    return out


def _render_scene_png(scene_xml, output_path):
    try:
        from sionna.rt import load_scene, Camera
    except Exception as exc:
        raise RuntimeError(f"Sionna 不可用，无法渲染场景：{exc}") from exc
    cwd = os.getcwd()
    base_dir = os.path.dirname(scene_xml)
    os.chdir(base_dir)
    try:
        scene = load_scene(scene_xml)
    finally:
        os.chdir(cwd)
    bbox = scene.mi_scene.bbox()
    center = bbox.center()
    extents = bbox.extents()
    max_extent = float(np.max([extents.x, extents.y, extents.z]))
    cam_z = float(bbox.max.z) + max(50.0, max_extent * 1.5)
    cam = Camera(
        (float(center.x), float(center.y), cam_z),
        look_at=(float(center.x), float(center.y), float(center.z)),
    )
    scene.render_to_file(camera=cam, filename=output_path, resolution=(512, 512))
    return output_path


def _compute_action(agent, observation):
    try:
        return agent.compute_single_action(observation)
    except AttributeError:
        try:
            module = agent.get_module()
        except Exception:
            module = agent.get_module("default_policy")
        action_dist_class = module.get_inference_action_dist_cls()
        obs = observation["observations"]
        mask = observation["action_mask"]
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        mask_tensor = torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0)
        fwd_ins = {"obs": {"observations": obs_tensor, "action_mask": mask_tensor}}
        fwd_out = module.forward_inference(fwd_ins)
        logits = fwd_out["action_dist_inputs"]
        action_dist = action_dist_class.from_logits(logits)
        action = action_dist.sample()[0].detach().cpu().numpy()
        if isinstance(action, np.ndarray) and action.size == 1:
            return int(action.item())
        return action


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--version", help="single or multi", default="single")
    parser.add_argument("-c", "--crop_id", type=int, help="enter number between 0-15", default=3)
    parser.add_argument("-r", "--reward_type", help="'coverage' or 'capacity' for exhaustive search", default="coverage")
    parser.add_argument("--checkpoint", default="checkpoints")
    parser.add_argument("--city_map_path", default="autobs/visualize/USC_city_map.png")
    parser.add_argument("--scene_xml", default=None)
    parser.add_argument("--scene_only", action="store_true")
    parser.add_argument("--output_dir", default="autobs/visualize/output")
    parser.add_argument("--num_crops", type=int, default=5)
    parser.add_argument("--crop_size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=100)
    parser.add_argument("--enable_sionna", action="store_true")
    parser.add_argument("--print_locs", action="store_true")
    parser.add_argument("--save_optimal", action="store_true")
    parser.add_argument("--save_random", action="store_true")
    parser.add_argument("--crop_ids", default=None, help="comma-separated crop ids, e.g. 0,3,5")
    parser.add_argument("--no_cache", action="store_true")
    args = parser.parse_args()

    version = args.version
    sionna_crop_id = args.crop_id
    reward_type = args.reward_type
    coverage_masks = np.array([0.5, 0.75, 1.0], dtype=np.float32)

    agent = Algorithm.from_checkpoint(os.path.abspath(args.checkpoint))

    if args.scene_xml:
        scene_xml = os.path.abspath(args.scene_xml)
        base_dir = os.path.dirname(scene_xml)
        base_name = os.path.splitext(os.path.basename(scene_xml))[0]
        out_png = os.path.join(base_dir, f"{base_name}_scene.png")
        print(f"渲染原始场景图到: {out_png}")
        args.city_map_path = _render_scene_png(scene_xml, out_png)
        if args.scene_only:
            print("已完成场景渲染（不进行推理）。")
            raise SystemExit(0)

    city_map = _load_city_map(args.city_map_path)
    sionna_vis = None
    sionna_cls = _load_sionna_visualizer() if args.enable_sionna else None
    if args.enable_sionna and sionna_cls is not None:
        sionna_vis = sionna_cls(city_map)
    elif args.enable_sionna:
        print("Sionna 可视化未启用：未找到 sionna_vis.py 或依赖不可用。")

    os.makedirs(args.output_dir, exist_ok=True)
    optimal_coverages = []
    optimal_capacities = []
    coverages = []
    capacities = []
    random_coverages = []
    random_capacities = []

    h, w = city_map.shape
    if args.crop_size > h or args.crop_size > w:
        args.crop_size = min(h, w)
        print(f"crop_size auto-adjusted to {args.crop_size} for image {h}x{w}")

    crop_ids = None
    if args.crop_ids:
        crop_ids = [int(x) for x in args.crop_ids.split(",") if x.strip()]

    crop_iter = crop_ids if crop_ids is not None else list(range(args.num_crops))
    for crop_id in tqdm(crop_iter):
        top, left = find_top_left(
            crop_id,
            crop_size=args.crop_size,
            stride=args.stride,
            height=h,
            width=w,
        )
        crop = city_map[top:top + args.crop_size, left:left + args.crop_size]
        pixel_map = _resize_crop(crop)

        if version == "single":
            mask = calc_action_mask(pixel_map)
            obs = pixel_map.reshape(-1).astype(np.float32)
            observation = {"observations": obs, "action_mask": mask}
            tx_locs = []
            action = _compute_action(agent, observation)
            row, col = calc_upsampling_loc(action)
            tx_locs.append((row, col))
            tx_layer = np.zeros_like(pixel_map, dtype=np.float32)
            tx_layer[row - 3:row + 3, col - 3:col + 3] = 1.0
        else:
            mask = calc_action_mask(pixel_map)
            obs = np.tile(pixel_map.reshape(-1), 2).astype(np.float32)
            observation = {"observations": obs, "action_mask": mask}
            tx_locs = []
            action = _compute_action(agent, observation)
            row, col = calc_upsampling_loc(action)
            tx_locs.append((row, col))
            tx_layer = np.zeros_like(pixel_map, dtype=np.float32)
            tx_layer[row - 3:row + 3, col - 3:col + 3] = 1.0

            power_map = get_powermap(pixel_map, tx_layer, pmnet=infer_pmnet)
            next_obs = np.zeros_like(power_map, dtype=np.float32)
            for i in range(len(coverage_thresholds)):
                covered = np.where(power_map >= coverage_thresholds[i], coverage_masks[i], 0)
                next_obs = np.maximum(next_obs, covered)

            obs = np.concatenate((pixel_map, next_obs), axis=None).astype(np.float32)
            observation = {"observations": obs, "action_mask": mask}
            action = _compute_action(agent, observation)
            row, col = calc_upsampling_loc(action)
            tx_locs.append((row, col))
            tx_layer[row - 3:row + 3, col - 3:col + 3] = 1.0

        pathgain, coverage, capacity = get_stats(pixel_map, tx_locs, pmnet=infer_pmnet)
        base = (0.6 * pixel_map + 0.4 * pathgain).astype(np.float32)
        base = np.clip(base, 0.0, 1.0)
        overlay = base.copy()
        overlay[tx_layer > 0] = 1.0
        out_overlay = os.path.join(args.output_dir, f"{version}_{crop_id}_ppo_overlay.png")
        Image.fromarray((overlay * 255).astype(np.uint8)).save(out_overlay)
        print(f"已保存 PPO overlay: {out_overlay}")
        if args.print_locs:
            from env.utils_v1 import roi_threshold
            gray = float(pixel_map[tx_locs[0][0], tx_locs[0][1]])
            if gray <= roi_threshold:
                roof = 0.0
                z = 3.0
            else:
                roof = 6.6 + gray * (19.8 - 6.6)
                z = roof + 3.0
            print(f"crop {crop_id} ppo_locs: {tx_locs} gray={gray:.4f} roof={roof:.2f} z={z:.2f}")
        coverages.append(coverage)
        capacities.append(capacity)

        optimal_locs, optimal_coverage, optimal_capacity = calc_optimal_locations(
            pixel_map,
            crop_id,
            version,
            reward_type=reward_type,
            pmnet=infer_pmnet,
            save_vis=False,
            use_cache=not args.no_cache,
        )
        optimal_coverages.append(optimal_coverage)
        optimal_capacities.append(optimal_capacity)
        if args.print_locs:
            from env.utils_v1 import roi_threshold
            if optimal_locs:
                gray = float(pixel_map[optimal_locs[0][0], optimal_locs[0][1]])
                if gray <= roi_threshold:
                    roof = 0.0
                    z = 3.0
                else:
                    roof = 6.6 + gray * (19.8 - 6.6)
                    z = roof + 3.0
                print(f"crop {crop_id} optimal_locs: {optimal_locs} gray={gray:.4f} roof={roof:.2f} z={z:.2f}")
            else:
                print(f"crop {crop_id} optimal_locs: -")
        if args.save_optimal and optimal_locs:
            opt_tx = np.zeros_like(pixel_map, dtype=np.float32)
            r, c = optimal_locs[0]
            opt_tx[r - 3:r + 3, c - 3:c + 3] = 1.0
            opt_gain, _, _ = get_stats(pixel_map, optimal_locs, pmnet=infer_pmnet)
            opt_base = (0.6 * pixel_map + 0.4 * opt_gain).astype(np.float32)
            opt_base = np.clip(opt_base, 0.0, 1.0)
            opt_overlay = opt_base.copy()
            opt_overlay[opt_tx > 0] = 1.0
            out_opt = os.path.join(args.output_dir, f"{version}_{crop_id}_optimal.png")
            Image.fromarray((opt_overlay * 255).astype(np.uint8)).save(out_opt)
            print(f"已保存 Optimal overlay: {out_opt}")

        random_locs, random_coverage, random_capacity = calc_random_locations(
            pixel_map,
            crop_id,
            version,
            reward_type=reward_type,
            pmnet=infer_pmnet,
            save_vis=False,
        )
        random_coverages.append(random_coverage)
        random_capacities.append(random_capacity)
        if args.print_locs:
            from env.utils_v1 import roi_threshold
            if random_locs:
                gray = float(pixel_map[random_locs[0][0], random_locs[0][1]])
                if gray <= roi_threshold:
                    roof = 0.0
                    z = 3.0
                else:
                    roof = 6.6 + gray * (19.8 - 6.6)
                    z = roof + 3.0
                print(f"crop {crop_id} random_locs: {random_locs} gray={gray:.4f} roof={roof:.2f} z={z:.2f}")
            else:
                print(f"crop {crop_id} random_locs: -")
        if args.save_random and random_locs:
            rand_tx = np.zeros_like(pixel_map, dtype=np.float32)
            r, c = random_locs[0]
            rand_tx[r - 3:r + 3, c - 3:c + 3] = 1.0
            rand_gain, _, _ = get_stats(pixel_map, random_locs, pmnet=infer_pmnet)
            rand_base = (0.6 * pixel_map + 0.4 * rand_gain).astype(np.float32)
            rand_base = np.clip(rand_base, 0.0, 1.0)
            rand_overlay = rand_base.copy()
            rand_overlay[rand_tx > 0] = 1.0
            out_rand = os.path.join(args.output_dir, f"{version}_{crop_id}_random.png")
            Image.fromarray((rand_overlay * 255).astype(np.uint8)).save(out_rand)
            print(f"已保存 Random overlay: {out_rand}")

        if sionna_vis is not None and crop_id == sionna_crop_id:
            sionna_vis.move_camera(sionna_crop_id, top, left)
            sionna_vis.deploy_tx(tx_locs)
            sionna_vis.render_coverage()
            sionna_vis.remove_all_tx()
            sionna_vis.deploy_tx(optimal_locs)
            sionna_vis.render_coverage(baseline="Exhaustive")
            sionna_vis.remove_all_tx()
            sionna_vis.deploy_tx(random_locs)
            sionna_vis.render_coverage(baseline="Heuristic")
            sionna_vis.remove_all_tx()

    mean_optimal_coverage = float(np.mean(optimal_coverages))
    mean_optimal_capacity = float(np.mean(optimal_capacities))
    mean_coverage = float(np.mean(coverages))
    mean_capacity = float(np.mean(capacities))
    mean_random_coverage = float(np.mean(random_coverages))
    mean_random_capacity = float(np.mean(random_capacities))
    print(f"Mean Optimal Coverage: {mean_optimal_coverage}")
    print(f"Mean Optimal Capacity: {mean_optimal_capacity}")
    print(f"Mean Coverage: {mean_coverage}")
    print(f"Mean Capacity: {mean_capacity}")
    print(f"Mean Random Coverage: {mean_random_coverage}")
    print(f"Mean Random Capacity: {mean_random_capacity}")
    print(f"Coverage Ratio: {mean_coverage / mean_optimal_coverage}")
    print(f"Capacity Ratio: {mean_capacity / mean_optimal_capacity}")
    print(f"Coverage vs Random Ratio: {mean_coverage / mean_random_coverage}")
    print(f"Capacity vs Random Ratio: {mean_capacity / mean_random_capacity}")

    def _safe_ratio(a, b):
        return float(a / b) if b not in (0, 0.0) else float("nan")

    def _loc_str(locs, height_map):
        if not locs:
            return "-"
        r, c = locs[0]
        # Dataset: 0-1 gray -> 6.6-19.8m, then Tx height = roof + 3m.
        gray = float(height_map[r, c])
        from env.utils_v1 import roi_threshold
        if gray <= roi_threshold:
            z_m = 3.0
        else:
            height_m = 6.6 + gray * (19.8 - 6.6)
            z_m = height_m + 3.0
        return f"({r},{c},{z_m:.2f}m)"

    table = [
        (
            "Optimal",
            mean_optimal_coverage,
            mean_optimal_capacity,
            _safe_ratio(mean_optimal_coverage, mean_optimal_coverage),
            _safe_ratio(mean_optimal_capacity, mean_optimal_capacity),
            _loc_str(optimal_locs if isinstance(optimal_locs, list) else [], pixel_map),
        ),
        (
            "PPO",
            mean_coverage,
            mean_capacity,
            _safe_ratio(mean_coverage, mean_optimal_coverage),
            _safe_ratio(mean_capacity, mean_optimal_capacity),
            _loc_str(tx_locs, pixel_map),
        ),
        (
            "Random",
            mean_random_coverage,
            mean_random_capacity,
            _safe_ratio(mean_random_coverage, mean_optimal_coverage),
            _safe_ratio(mean_random_capacity, mean_optimal_capacity),
            _loc_str(random_locs, pixel_map),
        ),
    ]

    header = f"{'Method':<10} {'Coverage':>12} {'Capacity':>12} {'Cov/Opt':>10} {'Cap/Opt':>10} {'Loc(r,c,z)':>18}"
    print(header)
    print("-" * len(header))
    for name, cov, cap, cov_r, cap_r, locs in table:
        print(f"{name:<10} {cov:>12.6f} {cap:>12.6f} {cov_r:>10.3f} {cap_r:>10.3f} {locs:>18}")
