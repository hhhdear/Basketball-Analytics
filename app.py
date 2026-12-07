# -*- coding: utf-8 -*-
"""篮球投篮动作分析 - Web 可视化界面（Streamlit）

复用项目原有分析逻辑：
- 姿态检测 / 角加速度计算：AnalyzerModule.py 中的 Analyzer 类
- 打分与文字建议：Scoring.py（由 Analyzer.score_motion / give_suggestions 内部调用）

不改动 AnalyzerModule.py、Scoring.py、constants.py 的任何分析逻辑。

启动方式：
    streamlit run app.py
"""
import os

os.environ.setdefault("MPLBACKEND", "Agg")  # Streamlit 线程环境下禁用 GUI 后端

import subprocess
import time
import traceback
from pathlib import Path

import streamlit as st

import AnalyzerModule as pm  # 复用原有姿态分析模块

# ---------------------------------------------------------------- 路径与参数
ROOT = Path(__file__).resolve().parent
VIDEOS_DIR = ROOT / "Videos"
GRAPHS_DIR = ROOT / "Graphs"
UPLOAD_DIR = ROOT / "uploads"
MODEL_PATH = ROOT / "pose_landmarker_lite.task"

OUTPUT_NAME = "web_latest"  # 固定输出名：每次分析自动覆盖旧结果

# 与 pipeline.py 保持一致的关节 / 肢体配置
JOINTS = [pm.SHOULDER_RIGHT, pm.HIP_RIGHT, pm.KNEE_RIGHT, pm.ANKLE_RIGHT, pm.ELBOW_RIGHT]
LIMBS = [
    pm.ARM_LOWER_RIGHT,
    pm.ARM_UPPER_RIGHT,
    pm.UPPER_BODY_RIGHT,
    pm.LEG_UPPER_RIGHT,
    pm.LEG_LOWER_RIGHT,
    pm.FOOT_RIGHT,
]


# ---------------------------------------------------------------- 工具函数
def cleanup_old_outputs():
    """清理上一次分析产生的输出文件与上传暂存文件（覆盖控制）。"""
    patterns = [
        (VIDEOS_DIR, f"{OUTPUT_NAME}*.avi"),
        (VIDEOS_DIR, f"{OUTPUT_NAME}*.mp4"),
        (GRAPHS_DIR, f"{OUTPUT_NAME}*.pdf"),
        (UPLOAD_DIR, "upload_*"),
    ]
    for folder, pattern in patterns:
        for f in folder.glob(pattern):
            try:
                f.unlink()
            except OSError:
                pass


def save_upload(uploaded_file) -> Path:
    """把上传的视频保存到 uploads/，每次覆盖旧文件。"""
    UPLOAD_DIR.mkdir(exist_ok=True)
    ext = Path(uploaded_file.name).suffix.lower()
    if ext not in (".mp4", ".mov"):
        raise ValueError("仅支持 mp4 / mov 格式的视频文件")
    save_path = UPLOAD_DIR / f"upload_latest{ext}"
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return save_path


def convert_avi_to_mp4(avi_path: Path, mp4_path: Path) -> bool:
    """用 imageio-ffmpeg 自带的 ffmpeg 把 MJPG 的 avi 转成浏览器可播放的 H.264 mp4。"""
    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(avi_path),
                "-vcodec",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(mp4_path),
            ],
            check=True,
            capture_output=True,
        )
        return mp4_path.exists() and mp4_path.stat().st_size > 0
    except Exception:
        return False


def run_analysis(video_path: Path, out_frame_rate: int, status) -> dict:
    """调用原有 Analyzer 完成全流程分析，返回结果字典。"""
    analyzer = pm.Analyzer()

    status.update(label="分析运行中：正在进行姿态检测与角加速度计算（耗时较长，请耐心等待）…")
    analyzer.analyze(str(video_path), JOINTS)

    n_detected = len(analyzer.all_positions)
    if n_detected == 0:
        raise RuntimeError("识别失败：未能在视频中检测到人体姿态，请确保画面中有完整的投篮者全身。")

    result = {
        "score": float(analyzer.score_motion()),
        "suggestions": analyzer.give_suggestions(),
        "n_frames": n_detected,
        "partial": False,
    }

    # 带关节标注的视频（原有逻辑输出 MJPG avi 到 Videos/）
    status.update(label="分析运行中：正在生成带关节标注的视频…")
    avi_path = VIDEOS_DIR / f"{OUTPUT_NAME}.avi"
    try:
        analyzer.output_video(name=OUTPUT_NAME, limbs=LIMBS, out_frame_rate=out_frame_rate)
    except IndexError:
        # 部分帧未检测到完整姿态时原逻辑会在末尾越界，此时保留已生成的视频并提示
        result["partial"] = True
        try:
            import cv2

            cv2.destroyAllWindows()
        except Exception:
            pass
    result["avi_path"] = avi_path if avi_path.exists() else None

    # 转成浏览器可播放的 mp4
    mp4_path = VIDEOS_DIR / f"{OUTPUT_NAME}.mp4"
    result["mp4_path"] = None
    if result["avi_path"] is not None:
        if convert_avi_to_mp4(result["avi_path"], mp4_path):
            result["mp4_path"] = mp4_path

    # 分析图表（原有逻辑输出 PDF 到 Graphs/，同时返回 fig 用于页面展示）
    status.update(label="分析运行中：正在生成动作分析图表…")
    fig = analyzer.output_graph(name=OUTPUT_NAME)
    result["fig"] = fig
    result["pdf_path"] = GRAPHS_DIR / f"{OUTPUT_NAME}.pdf"

    try:
        analyzer.detector.close()  # 释放 PoseLandmarker 底层资源
    except Exception:
        pass
    return result


def show_result(result: dict):
    """在页面展示分析结果。"""
    st.success("分析完成 ✅")

    if result.get("partial"):
        st.warning("注意：视频中部分帧未能检测到完整姿态，标注视频可能不完整，建议确保投篮者全身始终处于画面内。")

    col_score, _ = st.columns([1, 2])
    with col_score:
        st.metric("动作效率评分", f"{result['score']:.1f} / 100")

    st.subheader("📝 动作建议")
    st.info(result["suggestions"])

    st.subheader("🎬 带关节标注的输出视频")
    if result.get("mp4_path") is not None:
        st.video(str(result["mp4_path"]))
    elif result.get("avi_path") is not None:
        st.warning("浏览器不支持直接播放 avi，请下载后使用本地播放器观看。")
    else:
        st.error("未能生成标注视频。")

    st.subheader("📊 肌肉激活曲线分析图")
    st.pyplot(result["fig"])

    st.subheader("⬇️ 下载结果文件")
    dcol1, dcol2, dcol3 = st.columns(3)
    with dcol1:
        if result.get("avi_path") is not None:
            st.download_button(
                "下载标注视频 (avi)",
                data=open(result["avi_path"], "rb").read(),
                file_name=result["avi_path"].name,
                mime="video/avi",
            )
    with dcol2:
        if result.get("mp4_path") is not None:
            st.download_button(
                "下载标注视频 (mp4)",
                data=open(result["mp4_path"], "rb").read(),
                file_name=result["mp4_path"].name,
                mime="video/mp4",
            )
    with dcol3:
        if result.get("pdf_path") is not None and result["pdf_path"].exists():
            st.download_button(
                "下载分析图表 (pdf)",
                data=open(result["pdf_path"], "rb").read(),
                file_name=result["pdf_path"].name,
                mime="application/pdf",
            )


# ---------------------------------------------------------------- 页面
st.set_page_config(page_title="篮球投篮动作分析", page_icon="🏀", layout="wide")
st.title("🏀 篮球投篮动作分析")
st.caption("基于 MediaPipe 姿态估计的投篮发力时序分析：肌肉激活曲线、动作效率评分与改进建议")

# 模型文件检查（由用户自行准备，放在项目根目录）
if not MODEL_PATH.exists():
    st.error(
        f"未找到姿态模型文件 `{MODEL_PATH.name}`。\n\n"
        "请自行下载 pose_landmarker_lite.task 并放到项目根目录后刷新页面。\n\n"
        "下载地址：https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    )
    st.stop()

with st.sidebar:
    st.header("⚙️ 参数设置")
    out_frame_rate = st.slider("输出视频帧率", min_value=6, max_value=30, value=12)
    st.markdown(
        """
        **使用说明**
        1. 上传一段投篮视频（mp4 / mov），画面中应包含投篮者完整全身
        2. 点击「开始分析」，等待后台完成姿态分析
        3. 查看标注视频、肌肉激活曲线、评分与建议

        输出文件会自动覆盖上一次的结果：
        - `Videos/web_latest.avi / .mp4`
        - `Graphs/web_latest.pdf`
        """
    )

uploaded = st.file_uploader("上传投篮视频（mp4 / mov）", type=["mp4", "mov"])

if uploaded is not None:
    st.write(f"已选择文件：`{uploaded.name}`（{uploaded.size / 1024 / 1024:.1f} MB）")
    if st.button("🚀 开始分析", type="primary"):
        VIDEOS_DIR.mkdir(exist_ok=True)
        GRAPHS_DIR.mkdir(exist_ok=True)
        cleanup_old_outputs()

        with st.status("上传中：正在保存视频文件…", expanded=True) as status:
            try:
                video_path = save_upload(uploaded)
            except ValueError as e:
                status.update(label="上传失败", state="error")
                st.error(str(e))
                st.stop()

            t0 = time.time()
            try:
                result = run_analysis(video_path, out_frame_rate, status)
            except Exception as e:
                status.update(label="识别失败", state="error")
                st.error(f"分析失败：{e}")
                with st.expander("错误详情"):
                    st.code(traceback.format_exc())
                st.session_state.pop("analysis_result", None)
            else:
                elapsed = time.time() - t0
                status.update(label=f"分析完成 ✅（耗时 {elapsed:.0f} 秒）", state="complete")
                st.session_state["analysis_result"] = result

if "analysis_result" in st.session_state:
    show_result(st.session_state["analysis_result"])
