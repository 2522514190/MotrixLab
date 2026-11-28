# PPO 5200 独立部署

MuJoCo 和 PC2 使用同一个 5200 ONNX 与参考帧时钟。两者都从第 0 帧播放到第 494 帧。MuJoCo 可继续评估末帧闭环保持，PC2 实机版在整段播放结束后进入阻尼退出流程。

## MuJoCo

```bash
BUNDLE=runs/sbto005-ppo/grasp-4096-from2400-warmup200-20261126/mujoco-matrix-20261127/bundles/ppo-5200.deploy
PYTHONPATH=scripts/motion .venv/bin/python -m sbto005_g1.sim --bundle "$BUNDLE" --viewer
```

关闭窗口或按 Ctrl-C 结束。无窗口验收可传 `--hold-seconds 5`。带噪声测试可传 `--profile asym-noisy --seed 1040`。

## PC2

部署目录为 `~/g1-ppo-5200`。运行环境使用 PC2 原有 MotrixLab 9e499a6、WBT v2 插件及 Python 环境。`bundle/` 包含 `deployment.json`、`motion.npz` 和 `policy.onnx`。以下命令在 PC2 运行。

```bash
cd ~/g1-ppo-5200
bash sbto005_g1/run_pc2.sh --shadow-seconds 22
```

默认只读接收实机关节状态和深度，并记录每拍算出的目标。电脑连到同一个 G1 网络后，在浏览器打开 `http://10.42.0.1:8520/`。运行期间页面并排显示原始深度和实际策略输入，预览与录像各约 5 FPS。`recordings/` 内每次运行保存 `depth.avi`、`ticks.jsonl` 和 `depth.f32`。每条 JSON 记录对应 `depth.f32` 的一个 `[1,48,64]` 小端 float32 张量。记录中的帧龄是 PC2 从 RealSense SDK 取出帧到策略使用的时间。

实机测试由现场操作员启动。准备好能在阻尼阶段承重的吊架、测试空间和急停，确认 G1 已进入调试模式、官方运动服务已释放，结束占用相机或低层控制的其他进程，再运行 `bash sbto005_g1/run_pc2.sh --arm`。手柄 Start 渐变到第 0 帧，确认姿态和箱子在画面里的位置后按 A 播放。第 494 帧发出后，控制循环结束并调用 G1 原有阻尼停止流程。按 SELECT 可提前触发阻尼停止。相机或机器人状态过期时也会退出控制。

### 回放 MuJoCo 深度

在 MotrixLab 工作目录运行下列命令，导出全 DR 和深度噪声全开的成功局。NPZ 包含逐拍的原始仿真深度、实际策略深度、状态观测、动作和关节目标，并绑定同一份 ONNX 和参考动作。

```bash
BUNDLE=runs/sbto005-ppo/grasp-4096-from2400-warmup200-20261126/mujoco-matrix-20261127/bundles/ppo-5200.deploy
PYTHONPATH=scripts/motion .venv/bin/python -m sbto005_g1.capture_replay \
  --bundle "$BUNDLE" --profile asym-noisy --seed 1116 --output seed1116-asym-noisy.npz
```

更新 PC2 上 `sbto005_g1` 目录的脚本，将 NPZ 放到 `~/g1-ppo-5200`，然后在该目录做一次只读回放。

```bash
bash sbto005_g1/run_pc2.sh --replay-depth seed1116-asym-noisy.npz
```

回放按策略 tick 从第 0 帧开始取深度，播放一遍自动结束。策略接收实机 IMU、关节状态和上一拍自己产生的动作。预览和日志用 `mujoco` 标识来源，`ticks.jsonl` 同时保存本次推理的 `target` 与同一拍仿真原始 `sim_target`，单位是 rad。

现场做受保护的运动对照时，可在只读命令后加 `--arm`，使用上面的 Start、A 和 SELECT 流程。仿真深度固定跟着参考帧推进。若实机已落后参考动作或箱子摆放不同，画面就会与实机状态不匹配，应结合录像和逐拍日志解释对照结果。

相机采集程序可在 PC2 用现有 librealsense 重新编译。

```bash
g++ -std=c++17 -O2 -I/opt/ros/noetic/include sbto005_g1/realsense.cpp \
  -L/opt/ros/noetic/lib/aarch64-linux-gnu -Wl,-rpath,/opt/ros/noetic/lib/aarch64-linux-gnu \
  -lrealsense2 -o realsense_depth
```
