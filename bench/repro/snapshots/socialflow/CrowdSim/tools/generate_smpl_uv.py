# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""生成 smpl_uv.npz —— 从 SMPL OBJ 文件中提取 UV 坐标。

SMPL 官方模型网站（https://smpl.is.tue.mpg.de）提供带 UV 的 OBJ 版本，
文件名通常为 ``basicModel_neutral_lbs_10_207_0_v1.0.0.obj`` 或类似形式。
将该 OBJ 放到 ``data/smpl/`` 目录后运行本脚本即可。

生成的 ``smpl_uv.npz`` 包含：
  uvs        : (N_uv, 2)  float32  唯一 UV 顶点坐标 (OpenGL 约定，V=0=底部)
  uv_faces   : (13776, 3) int64    每个面的 UV 顶点索引（与 smplx faces 顺序一致）

UV 约定说明
-----------
SMPL OBJ 文件使用 OBJ 标准 UV（V=0 在底部），与 USD UsdUVTexture 一致。
smpl_mesh_visualizer.py 中已删除多余的 V 轴翻转（``1.0 - v``）。
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np


def parse_smpl_obj(obj_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """解析 SMPL OBJ 文件，返回 (vertices, faces, uvs, uv_faces)。

    OBJ 格式:
      v  x y z        → 几何顶点
      vt u v          → UV 顶点
      f  v/vt/vn ...  → 面（顶点/UV/法线索引，1-based）

    Returns
    -------
    vertices : (N_v, 3) float32
    faces    : (N_f, 3) int64  几何顶点索引 (0-based)
    uvs      : (N_uv, 2) float32
    uv_faces : (N_f, 3) int64  UV 顶点索引 (0-based)
    """
    vertices: list[list[float]] = []
    uvs: list[list[float]] = []
    faces: list[list[int]] = []
    uv_faces: list[list[int]] = []

    print(f"正在解析 OBJ: {obj_path} ...")
    with open(obj_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line.startswith("vt "):
                parts = line.split()
                uvs.append([float(parts[1]), float(parts[2])])
            elif line.startswith("v ") and not line.startswith("vn"):
                parts = line.split()
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:]  # 去掉 "f"
                face_v = []
                face_uv = []
                for part in parts:
                    # 支持 v/vt/vn 或 v/vt 或 v//vn 或 v 格式
                    indices = part.split("/")
                    face_v.append(int(indices[0]) - 1)   # 转为 0-based
                    if len(indices) > 1 and indices[1]:
                        face_uv.append(int(indices[1]) - 1)
                    else:
                        face_uv.append(-1)
                if len(face_v) == 3:
                    faces.append(face_v)
                    uv_faces.append(face_uv)
                elif len(face_v) == 4:
                    # 四边形三角化
                    faces.append([face_v[0], face_v[1], face_v[2]])
                    uv_faces.append([face_uv[0], face_uv[1], face_uv[2]])
                    faces.append([face_v[0], face_v[2], face_v[3]])
                    uv_faces.append([face_uv[0], face_uv[2], face_uv[3]])

    v_arr = np.asarray(vertices, dtype=np.float32)
    uv_arr = np.asarray(uvs, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int64)
    uvf_arr = np.asarray(uv_faces, dtype=np.int64)

    print(f"  几何顶点数: {len(v_arr)}  (SMPL 期望 6890)")
    print(f"  UV 顶点数:  {len(uv_arr)}")
    print(f"  面片数:     {len(f_arr)}  (SMPL 期望 13776)")
    return v_arr, f_arr, uv_arr, uvf_arr


def validate_smpl_dimensions(
    vertices: np.ndarray, faces: np.ndarray, uvs: np.ndarray, uv_faces: np.ndarray
) -> None:
    """检查维度是否符合 SMPL 预期，如有差异给出警告（不崩溃）。"""
    if len(vertices) != 6890:
        print(f"  ⚠️  警告: 几何顶点数 {len(vertices)} ≠ 6890，可能不是标准 SMPL 模型")
    if len(faces) != 13776:
        print(f"  ⚠️  警告: 面片数 {len(faces)} ≠ 13776，可能不是标准 SMPL 模型")
    if len(uvs) == 0 or np.any(uv_faces < 0):
        raise ValueError("OBJ 文件中缺少 UV 坐标（vt 行）或面中没有 UV 索引。"
                         "请确认使用的是带 UV 的 SMPL OBJ 版本。")

    u_range = (float(uvs[:, 0].min()), float(uvs[:, 0].max()))
    v_range = (float(uvs[:, 1].min()), float(uvs[:, 1].max()))
    print(f"  UV 范围: U={u_range}, V={v_range}")
    if v_range[0] < -0.01 or v_range[1] > 1.01:
        print("  ⚠️  V 轴范围超出 [0, 1]，请检查 OBJ 是否使用了标准 UV 约定")


def save_smpl_uv_npz(
    output_path: Path, uvs: np.ndarray, uv_faces: np.ndarray
) -> None:
    """保存 smpl_uv.npz，只保留必要的 uvs 和 uv_faces（不做 vtx_uv 平均）。

    旧格式包含 vtx_uv（逐顶点平均 UV），但简单平均在 seam 处会产生错误，
    已在 smpl_mesh_visualizer.py 中改用 faceVarying 插值，不再需要 vtx_uv。
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(output_path),
        uvs=uvs.astype(np.float32),
        uv_faces=uv_faces.astype(np.int64),
    )
    size_kb = output_path.stat().st_size / 1024
    print(f"\n✅ 已保存 {output_path}  ({size_kb:.1f} KB)")
    print(f"   uvs:      {uvs.shape}  float32")
    print(f"   uv_faces: {uv_faces.shape}  int64")


def find_smpl_obj(search_dir: Path) -> Path | None:
    """在 search_dir 中自动找到第一个 OBJ 文件。"""
    for pattern in ("*.obj", "**/*.obj"):
        found = list(search_dir.glob(pattern))
        if found:
            if len(found) > 1:
                print(f"找到多个 OBJ 文件，使用第一个: {found[0]}")
            return found[0]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="从 SMPL OBJ 文件生成 smpl_uv.npz",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--obj",
        default=None,
        help="SMPL OBJ 文件路径（带 UV 的版本）。"
             "如不指定，自动在 --smpl-dir 中搜索 *.obj 文件。",
    )
    parser.add_argument(
        "--smpl-dir",
        default="data/smpl",
        help="SMPL 数据目录（用于自动搜索 OBJ 和保存 NPZ）",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="输出路径，默认为 <smpl-dir>/smpl_uv.npz",
    )
    args = parser.parse_args()

    smpl_dir = Path(args.smpl_dir).expanduser().resolve()
    output_path = Path(args.output) if args.output else smpl_dir / "smpl_uv.npz"

    # 找到 OBJ 文件
    if args.obj:
        obj_path = Path(args.obj).expanduser().resolve()
    else:
        obj_path = find_smpl_obj(smpl_dir)
        if obj_path is None:
            print(
                f"ERROR: 在 {smpl_dir} 中未找到 OBJ 文件。\n"
                "请从 SMPL 官方网站下载带 UV 的 OBJ 版本：\n"
                "  https://smpl.is.tue.mpg.de → Downloads → SMPL for Python users\n"
                "  (文件名通常为 basicModel_*_lbs_10_207_0_v1.0.0.obj)\n"
                "将 OBJ 文件放到 data/smpl/ 目录后重新运行本脚本。",
                file=sys.stderr,
            )
            sys.exit(1)

    if not obj_path.exists():
        print(f"ERROR: OBJ 文件不存在: {obj_path}", file=sys.stderr)
        sys.exit(1)

    vertices, faces, uvs, uv_faces = parse_smpl_obj(obj_path)
    validate_smpl_dimensions(vertices, faces, uvs, uv_faces)
    save_smpl_uv_npz(output_path, uvs, uv_faces)


if __name__ == "__main__":
    main()
