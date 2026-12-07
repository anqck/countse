"""Dynamic Object Query (DOQ) allocation decoding and pixel-perfect visualization utilities."""

from bisect import bisect_right
from dataclasses import dataclass
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import numpy as np

from models.GroundingDINO.doq import partition_windows_grid

BG_COLOR: Tuple[int, int, int] = (18, 20, 26)
GRID_COLOR: Tuple[int, int, int] = (95, 105, 120)
DUPLICATE_COLOR: Tuple[int, int, int] = (255, 255, 255)
LEVEL_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (0, 229, 255),
    (255, 214, 0),
    (255, 64, 129),
    (118, 255, 3),
)
LEVEL_STRIDES: Tuple[int, ...] = (8, 16, 32, 64)


@dataclass
class DOQDecodedAllocation:
    """Decoded per-level query allocation grids and quota metadata for one sample."""

    level_count_grids: List[np.ndarray]
    level_full_shapes: List[Tuple[int, int]]
    level_valid_shapes: List[Tuple[int, int]]
    level_quotas: List[int]
    region_quotas: List[np.ndarray]
    windows_per_level: List[List[Tuple[int, int, int, int]]]
    grid_size: Tuple[int, int]
    total_queries: int
    duplicate_count: int
    padded_query_count: int


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def _get_field(container: Any, key: str, default: Any = None) -> Any:
    if isinstance(container, dict):
        return container.get(key, default)
    return getattr(container, key, default)


def _normalize_grid_size(
    raw_grid_size: Any,
    region_quotas: Optional[Sequence[Any]],
) -> Tuple[int, int]:
    if raw_grid_size is not None:
        if isinstance(raw_grid_size, (tuple, list)):
            return (max(1, int(raw_grid_size[0])), max(1, int(raw_grid_size[1])))
        g_int = max(1, int(raw_grid_size))
        return (g_int, g_int)

    if region_quotas:
        first = _to_numpy(region_quotas[0])
        num_windows = int(first.shape[-1]) if first.ndim > 0 else 0
        side = int(round(num_windows**0.5)) if num_windows > 0 else 0
        if side > 0 and side * side == num_windows:
            return (side, side)

    return (4, 4)


def decode_doq_allocations(
    doq_out: Union[Dict[str, Any], Any],
    sample_idx: int = 0,
    spatial_shapes: Optional[Union[Sequence[Tuple[int, int]], np.ndarray, Any]] = None,
    mask_flatten: Optional[Any] = None,
    grid_size: Optional[Union[int, Tuple[int, int]]] = None,
) -> DOQDecodedAllocation:
    """Decode flattened DOQ selected token indices into 2D per-level query-count grids."""
    raw_selected = _get_field(doq_out, "selected_indices")
    if raw_selected is None:
        raise ValueError("doq_out must contain 'selected_indices'.")
    selected_np = _to_numpy(raw_selected).astype(np.int64, copy=False)
    if selected_np.ndim == 1:
        selected_np = selected_np[None, :]
    if sample_idx < 0 or sample_idx >= selected_np.shape[0]:
        raise IndexError(f"sample_idx {sample_idx} out of range for batch size {selected_np.shape[0]}.")

    raw_shapes = spatial_shapes if spatial_shapes is not None else _get_field(doq_out, "spatial_shapes")
    if raw_shapes is None:
        raise ValueError("spatial_shapes must be provided directly or present on doq_out.")
    shapes_np = _to_numpy(raw_shapes).astype(np.int64, copy=False)
    full_shapes: List[Tuple[int, int]] = [(int(h), int(w)) for h, w in shapes_np.tolist()]
    n_levels = len(full_shapes)

    level_start_offsets: List[int] = [0]
    for h_l, w_l in full_shapes:
        level_start_offsets.append(level_start_offsets[-1] + h_l * w_l)
    total_tokens = level_start_offsets[-1]

    raw_mask = mask_flatten if mask_flatten is not None else _get_field(doq_out, "mask_flatten")
    mask_per_level: List[Optional[np.ndarray]] = []
    if raw_mask is not None:
        mask_np = _to_numpy(raw_mask).astype(bool, copy=False)
        if mask_np.ndim == 1:
            mask_np = mask_np[None, :]
        mask_sample = mask_np[sample_idx]
        for lvl, (h_l, w_l) in enumerate(full_shapes):
            start = level_start_offsets[lvl]
            end = level_start_offsets[lvl + 1]
            mask_per_level.append(mask_sample[start:end].reshape(h_l, w_l))
    else:
        mask_per_level = [None] * n_levels

    full_grids = [np.zeros((h_l, w_l), dtype=np.int32) for h_l, w_l in full_shapes]
    sample_indices = selected_np[sample_idx].reshape(-1)
    padded_query_count = 0

    for idx_val in sample_indices.tolist():
        idx = int(idx_val)
        if idx < 0 or idx >= total_tokens:
            raise ValueError(f"Token index {idx} out of bounds [0, {total_tokens}).")
        lvl = bisect_right(level_start_offsets, idx) - 1
        local_idx = idx - level_start_offsets[lvl]
        _, w_l = full_shapes[lvl]
        row, col = divmod(local_idx, w_l)
        full_grids[lvl][row, col] += 1
        mask_lvl = mask_per_level[lvl]
        if mask_lvl is not None and bool(mask_lvl[row, col]):
            padded_query_count += 1

    valid_shapes: List[Tuple[int, int]] = []
    cropped_grids: List[np.ndarray] = []
    for lvl, (h_l, w_l) in enumerate(full_shapes):
        mask_lvl = mask_per_level[lvl]
        if mask_lvl is not None:
            valid_rows = np.where(~mask_lvl.all(axis=1))[0]
            valid_cols = np.where(~mask_lvl.all(axis=0))[0]
            h_valid = int(valid_rows[-1]) + 1 if valid_rows.size > 0 else 0
            w_valid = int(valid_cols[-1]) + 1 if valid_cols.size > 0 else 0
        else:
            h_valid, w_valid = h_l, w_l
        valid_shapes.append((h_valid, w_valid))
        cropped_grids.append(full_grids[lvl][:h_valid, :w_valid].copy())

    duplicate_count = int(sum(int(np.maximum(g - 1, 0).sum()) for g in full_grids))

    raw_level_quotas = _get_field(doq_out, "level_quotas")
    if raw_level_quotas is not None:
        lq_np = _to_numpy(raw_level_quotas).astype(np.int64, copy=False)
        if lq_np.ndim == 1:
            lq_np = lq_np[None, :]
        level_quotas = [int(x) for x in lq_np[sample_idx].tolist()]
    else:
        level_quotas = [int(g.sum()) for g in full_grids]

    raw_region_quotas = _get_field(doq_out, "region_quotas")
    raw_grid_size = grid_size if grid_size is not None else _get_field(doq_out, "grid_size")
    resolved_grid_size = _normalize_grid_size(raw_grid_size, raw_region_quotas)

    windows_per_level = [
        partition_windows_grid(h_l, w_l, resolved_grid_size)
        for h_l, w_l in full_shapes
    ]

    if raw_region_quotas is not None:
        region_quotas: List[np.ndarray] = []
        for rq in raw_region_quotas:
            rq_np = _to_numpy(rq).astype(np.int64, copy=False)
            if rq_np.ndim == 1:
                rq_np = rq_np[None, :]
            region_quotas.append(rq_np[sample_idx].copy())
    else:
        region_quotas = []
        for lvl, windows in enumerate(windows_per_level):
            counts = [int(full_grids[lvl][h0:h1, w0:w1].sum()) for h0, h1, w0, w1 in windows]
            region_quotas.append(np.asarray(counts, dtype=np.int64))

    return DOQDecodedAllocation(
        level_count_grids=cropped_grids,
        level_full_shapes=full_shapes,
        level_valid_shapes=valid_shapes,
        level_quotas=level_quotas,
        region_quotas=region_quotas,
        windows_per_level=windows_per_level,
        grid_size=resolved_grid_size,
        total_queries=int(sample_indices.size),
        duplicate_count=duplicate_count,
        padded_query_count=padded_query_count,
    )


def upscale_level_grid_pixel_perfect(
    grid: np.ndarray,
    scale_factor: int,
    target_hw: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Pixel-perfect integer upscaling via Kronecker repetition with optional right/bottom crop."""
    scale = int(scale_factor)
    if scale < 1:
        raise ValueError(f"scale_factor must be >= 1, got {scale_factor}.")
    arr = np.asarray(grid)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D grid, got shape {arr.shape}.")

    up = np.repeat(np.repeat(arr, scale, axis=0), scale, axis=1)
    if target_hw is not None:
        target_h, target_w = int(target_hw[0]), int(target_hw[1])
        up = up[:target_h, :target_w]
        pad_h = max(0, target_h - up.shape[0])
        pad_w = max(0, target_w - up.shape[1])
        if pad_h > 0 or pad_w > 0:
            pad_width = (
                ((0, pad_h), (0, pad_w))
                if up.ndim == 2
                else ((0, pad_h), (0, pad_w), (0, 0))
            )
            up = np.pad(up, pad_width, mode="constant", constant_values=0)
    return up


def render_doq_level_canvas(
    decoded: DOQDecodedAllocation,
    *,
    pixel_scale: int = 4,
    show_grid: bool = True,
) -> List[np.ndarray]:
    """Render each granularity level as a pixel-perfect upscaled RGB canvas."""
    scale = int(pixel_scale)
    if scale < 1:
        raise ValueError(f"pixel_scale must be >= 1, got {pixel_scale}.")
    if not decoded.level_valid_shapes:
        return []

    base_h, base_w = decoded.level_valid_shapes[0]
    canvases: List[np.ndarray] = []

    for lvl, count_grid in enumerate(decoded.level_count_grids):
        rel_scale = 1 << lvl
        up_counts = upscale_level_grid_pixel_perfect(
            count_grid,
            scale_factor=rel_scale,
            target_hw=(base_h, base_w),
        )
        rgb = np.empty((base_h, base_w, 3), dtype=np.uint8)
        rgb[:, :] = BG_COLOR
        level_color = LEVEL_COLORS[lvl % len(LEVEL_COLORS)]
        rgb[up_counts == 1] = level_color
        rgb[up_counts > 1] = DUPLICATE_COLOR

        canvas = upscale_level_grid_pixel_perfect(rgb, scale_factor=scale)
        if show_grid and lvl < len(decoded.windows_per_level):
            step = rel_scale * scale
            canvas_h, canvas_w = canvas.shape[:2]
            for h0, _, w0, _ in decoded.windows_per_level[lvl]:
                if h0 > 0:
                    y = h0 * step
                    if 0 < y < canvas_h:
                        canvas[y, :, :] = GRID_COLOR
                if w0 > 0:
                    x = w0 * step
                    if 0 < x < canvas_w:
                        canvas[:, x, :] = GRID_COLOR
        canvases.append(canvas)

    return canvases


def render_doq_combined_overlay(
    decoded: DOQDecodedAllocation,
    *,
    source_image: Optional[np.ndarray] = None,
    pixel_scale: int = 4,
) -> np.ndarray:
    """Render all granularity levels together on the source image or a dark base grid."""
    if source_image is not None:
        img = np.asarray(source_image, dtype=np.float32)
        if img.ndim == 2:
            img = np.repeat(img[:, :, None], 3, axis=2)
        elif img.shape[2] > 3:
            img = img[:, :, :3]
        if img.size > 0 and float(img.max()) > 1.0:
            img = img / 255.0
        img = np.clip(img, 0.0, 1.0)
        h_img, w_img = img.shape[:2]
        canvas = 0.45 * img

        for lvl in range(len(decoded.level_count_grids) - 1, -1, -1):
            up_counts = upscale_level_grid_pixel_perfect(
                decoded.level_count_grids[lvl],
                scale_factor=8 * (1 << lvl),
                target_hw=(h_img, w_img),
            )
            mask = up_counts > 0
            if not np.any(mask):
                continue
            alpha = 0.55 if lvl >= 2 else (0.70 if lvl == 1 else 0.90)
            color = np.asarray(LEVEL_COLORS[lvl % len(LEVEL_COLORS)], dtype=np.float32) / 255.0
            canvas[mask] = (1.0 - alpha) * canvas[mask] + alpha * color

        return np.clip(canvas * 255.0, 0.0, 255.0).astype(np.uint8)

    base_h, base_w = decoded.level_valid_shapes[0]
    rgb = np.empty((base_h, base_w, 3), dtype=np.uint8)
    rgb[:, :] = BG_COLOR
    for lvl in range(len(decoded.level_count_grids) - 1, -1, -1):
        up_counts = upscale_level_grid_pixel_perfect(
            decoded.level_count_grids[lvl],
            scale_factor=1 << lvl,
            target_hw=(base_h, base_w),
        )
        level_color = LEVEL_COLORS[lvl % len(LEVEL_COLORS)]
        rgb[up_counts == 1] = level_color
        rgb[up_counts > 1] = DUPLICATE_COLOR
    return upscale_level_grid_pixel_perfect(rgb, scale_factor=pixel_scale)


def visualise_doq_and_save(
    doq_out: Union[Dict[str, Any], Any],
    save_path: str,
    *,
    sample_idx: int = 0,
    source_image: Optional[np.ndarray] = None,
    density_map: Optional[Any] = None,
    pixel_scale: int = 4,
    show_grid: bool = True,
    show_quotas: bool = True,
    gt_count: Optional[int] = None,
    title_prefix: Optional[str] = None,
) -> DOQDecodedAllocation:
    """Save a 5-panel PNG summarizing per-level pixel allocations and combined overlay."""
    decoded = decode_doq_allocations(doq_out, sample_idx=sample_idx)
    panels = render_doq_level_canvas(
        decoded,
        pixel_scale=pixel_scale,
        show_grid=show_grid,
    )
    combined = render_doq_combined_overlay(
        decoded,
        source_image=source_image,
        pixel_scale=pixel_scale,
    )

    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    n_levels = max(len(panels), 1)
    base_h, base_w = decoded.level_valid_shapes[0]
    aspect = float(base_h) / float(max(1, base_w))
    fig_h = min(max(8.5, 12.0 * aspect + 1.8), 18.0)

    fig = Figure(figsize=(16.0, fig_h), facecolor="#12141A")
    FigureCanvasAgg(fig)
    gs = GridSpec(2, n_levels, figure=fig, height_ratios=[1.0, 1.45], hspace=0.24, wspace=0.08)

    legend_handles: List[Patch] = []
    for lvl, panel in enumerate(panels):
        ax = fig.add_subplot(gs[0, lvl])
        ax.set_facecolor("#12141A")
        ax.imshow(panel, interpolation="nearest", resample=False)
        ax.set_axis_off()

        stride = LEVEL_STRIDES[lvl] if lvl < len(LEVEL_STRIDES) else 8 * (1 << lvl)
        vh, vw = decoded.level_valid_shapes[lvl]
        q_l = decoded.level_quotas[lvl] if lvl < len(decoded.level_quotas) else int(decoded.level_count_grids[lvl].sum())
        pct = (100.0 * q_l / decoded.total_queries) if decoded.total_queries > 0 else 0.0
        scale_up = 1 << lvl
        ax.set_title(
            f"Level {lvl} (s{stride}, {vh}x{vw}, {scale_up}x)\n{q_l} / {decoded.total_queries} ({pct:.1f}%)",
            color="white",
            fontsize=9,
            pad=6,
        )

        color_hex = "#{:02x}{:02x}{:02x}".format(*LEVEL_COLORS[lvl % len(LEVEL_COLORS)])
        legend_handles.append(
            Patch(
                facecolor=color_hex,
                edgecolor="none",
                label=f"L{lvl} (s{stride}, {scale_up}x): {q_l}",
            )
        )

        if show_quotas and lvl < len(decoded.windows_per_level) and lvl < len(decoded.region_quotas):
            step = scale_up * int(pixel_scale)
            canvas_h, canvas_w = panel.shape[:2]
            for (h0, h1, w0, w1), q_r in zip(decoded.windows_per_level[lvl], decoded.region_quotas[lvl]):
                y0 = max(0, h0 * step)
                y1 = min(canvas_h, h1 * step)
                x0 = max(0, w0 * step)
                x1 = min(canvas_w, w1 * step)
                if y1 <= y0 or x1 <= x0:
                    continue
                cy = 0.5 * (y0 + y1) - 0.5
                cx = 0.5 * (x0 + x1) - 0.5
                ax.text(
                    cx,
                    cy,
                    str(int(q_r)),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=7,
                    fontweight="bold",
                    bbox={
                        "boxstyle": "round,pad=0.15",
                        "facecolor": "#12141A",
                        "edgecolor": "none",
                        "alpha": 0.72,
                    },
                )

    if decoded.duplicate_count > 0:
        legend_handles.append(
            Patch(
                facecolor="#ffffff",
                edgecolor="#606878",
                label=f"Duplicate pad: {decoded.duplicate_count}",
            )
        )

    ax_bot = fig.add_subplot(gs[1, :])
    ax_bot.set_facecolor("#12141A")
    ax_bot.imshow(combined, interpolation="nearest", resample=False)
    ax_bot.set_axis_off()
    overlay_kind = "Combined Pixel-Perfect Overlay on Image" if source_image is not None else "Combined Pixel-Perfect Level Grid"
    ax_bot.set_title(overlay_kind, color="white", fontsize=10, pad=6)

    if legend_handles:
        ax_bot.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=len(legend_handles),
            frameon=True,
            facecolor="#1B1E28",
            edgecolor="#3A4050",
            labelcolor="white",
            fontsize=8.5,
        )

    header_parts = [title_prefix if title_prefix else "DOQ Query Allocation"]
    header_parts.append(f"Queries: {decoded.total_queries}")
    if gt_count is not None:
        header_parts.append(f"GT: {int(gt_count)}")
    if density_map is not None:
        dm_sum = float(_to_numpy(density_map).sum())
        header_parts.append(f"Density sum: {dm_sum:.2f}")
    if decoded.duplicate_count > 0:
        header_parts.append(f"Duplicates: {decoded.duplicate_count}")
    if decoded.padded_query_count > 0:
        header_parts.append(f"Padded hits: {decoded.padded_query_count}")
    fig.suptitle("  |  ".join(header_parts), color="white", fontsize=11, fontweight="bold", y=0.99)

    fig.savefig(
        save_path,
        dpi=150,
        facecolor="#12141A",
        bbox_inches="tight",
        pad_inches=0.2,
    )
    return decoded
