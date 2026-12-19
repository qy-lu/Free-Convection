# 烛流 · CandleFlow

在桌面上搭一盏走马灯，改变蜡烛位置、叶片倾角或轴承阻力，观察热羽流如何使转盘加速。Python 负责场景编辑和三维回放，Julia 在本机单张 NVIDIA GPU 上求解。示例和测量数据随代码提供，无需原视频。

## 开始

本机用 Windows、Julia 1.12.7、Python 3.13 和 RTX 5070 Ti 测试。在仓库根目录执行一次依赖安装，之后双击 `CandleFlow.cmd` 即可。

```powershell
julia --project=. -e "using Pkg; Pkg.instantiate()"
python -m pip install -r requirements.txt
.\CandleFlow.cmd
```

- **新建**可选视频工况、静止起转或空白计算域。默认加载 [视频工况](examples/candle.json)。想看从零起转，选第二项，热源恒定为 22 W。
- **场景**中导入 STL、OBJ、PLY 或 VTP。核对比例和局部尺寸，指定固定体、转动体或仅显示的参考模型。可一键替换内置转盘。转动体共享一根竖直轴，惯量需按全部转动件填写。
- **在视口定位**可放置模型、转轴和热源。俯视调 X/Y，正视调 X/Z，侧视调 Y/Z。原点在域底面中心，尺寸用 mm。热源可设置随时间变化的功率、偏移和宽度。`.candle` 草稿内嵌导入的曲面。
- **环境**中设置网格、空气参数和六个面的开放、无滑移、自由滑移或速度入口条件。壁面可指定温度。所有参与求解的曲面和旋转轨迹须离域边界至少一格。
- **计算**中选择时长、输出间隔和存档间隔，点 **运行模拟**。首次启动会编译内核。**回放**支持拖动时间轴、体渲染、切片、等值面、速度箭头和模型视图，可导出 VTI、STL、VTP、PNG、MP4 和转速对照 CSV。

有 E 盘时任务保存在 `E:\Computation\Free-Convection`，否则使用 `out/candle`。可用 `CANDLE_OUTPUT` 和 `CANDLE_JULIA` 指定目录和 Julia 可执行文件。每次提交独立保存输入。默认每 0.1 s 抽样一帧，约占 2 GiB，回放按需读取。

**中断与恢复**　点“存档并暂停”或在命令行按 Ctrl+C。断电后从“任务记录”打开任务，点“从存档继续”。两份全分辨率存档每 2 s 轮换，校验失败会尝试上一份。中断点之后未存档的部分会重算。已完成的任务可以延长时间。修改参数请载入编辑器并重新提交。

## 如何看转速

[求解器](src/candle/CandleFlow.jl) 使用交错网格、瞬态不可压 Navier–Stokes 方程、温度输运和多重网格压力投影。浮力加速度为 `g ΔT / (T₀ + ΔT)`，T₀ 用 K。三角曲面按面积采样，依据气流与表面的相对速度交换动量。反作用力矩、惯量、干摩擦和阻力共同决定角速度。输入和 `history.csv` 遵循右手系，俯视逆时针为正。回放曲线及视频对照以俯视顺时针为正。

| 对照量 | 视频 | 默认网格模拟 |
| --- | ---: | ---: |
| 可追踪区间的圈数 | 11 | 10.96 |
| 首个整圈平均转速 | 4.25 rpm | 4.12 rpm |
| 末个整圈平均转速 | 17.23 rpm | 17.12 rpm |

以原片 6.4 s 为点火时刻。[测量脚本](scripts/measure_rotor.py) 使用每帧时间戳，跟踪五根吊线的 56 次过线，按每隔五次过线得到 [51 个重叠的整圈区间](reference/turns.csv)。模拟对相同区间的转角求差，平均绝对误差 0.24 rpm。参考转速只用于回放和对照，求解器不读取它。

这是同一视频上的标定。照片给出约 150 mm 总高和 90 mm 底盘，转盘半径 34 mm、10 片叶片、26° 倾角、惯量 52 g·cm²、初始顺时针 1 rpm 和轴承参数取估计值。22 W 是输入空气的基准功率，按[火焰亮区变化](reference/flame.csv)手工调整时间曲线。没有实测功率和质量。模型忽略燃烧化学、辐射、吊饰摆动和碰撞，曲面用允许少量穿透的薄层近似。改变网格或换实物后需要重新核对。

换网格的影响比缩短时间步明显。保持 160 × 160 × 240 mm 的计算域和其余物理参数，网格间距 1.67、1.25、1.00 mm 的末圈转速分别为 19.00、17.12、15.99 rpm。默认分辨率下把 CFL 减半，前 15 s 转速最大差异约 0.007 rpm。

从静止开始做 3 s 对照。全程关闭热源得到 0 rpm，恒定 22 W 得到顺时针 1.38 rpm，反转叶片倾角得到逆时针 1.37 rpm。锁定转轴时仍可读出力矩。

默认网格为 128 × 128 × 192。RTX 5070 Ti 在本机计算 64.3 s 工况约用 2 分多钟，另计 Julia 启动时间。流场用 Float32，转轴和时钟用 Float64。CUDA Graphs 批量执行相邻两步，交换温度缓冲区，按需重算通量和高斯热源权重。只有回放帧压成 Float16。

## 命令行

下列 `JOB` 代表任务目录。`run` 会打印路径，`--until` 指新的模拟终点。无显卡的短测试可在 `run` 或 `resume` 后加 `--cpu`。

```powershell
python -m candle run examples/candle.json
python -m candle resume JOB --until 90
python -m candle view JOB
python -m candle compare JOB --csv comparison.csv
python -m candle export JOB rotor.stl --role rotor --frame 0
python -m candle movie JOB replay.mp4
julia --project=. benchmark/candle.jl JOB
julia --startup-file=no test/candle.jl
python -m unittest discover -s test -p "test_candle*.py"
```

要自行重测同一机位的原片，另装 `scripts/requirements-video.txt`，再运行 `python scripts/measure_rotor.py video.mp4 --output out/measurements`。换机位需调整脚本中的像素窗口。

旧的 [Stokes 算例](doc/model.md) 和 [性能记录](doc/performance.md) 保留作参考。`python scripts/view_pvd.py out.pvd --mesh part.stl` 可对旧 PVD 序列叠加同坐标系模型。原项目由 Qiyu Lu 和 David Doebel 开发，沿用 [MIT 许可](LICENSE)。
