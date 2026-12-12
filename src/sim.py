import math
import random

import numpy as np
from scipy.special import ellipe, ellipk


def generate_before(
    d: int,
    bead_density: float,
    noise_level=1,
    background=100,
    amplitude=1000,
    sigma=0.5,
) -> np.ndarray:
    """
    Generates a synthetic bead image.
    Args:
        noise_level (int):
        background (int):
        amplitude (int):
        sigma (float):
        d:
        bead_density:

    Returns:

    """
    before = np.zeros((d, d))

    X, Y = np.meshgrid(np.arange(d), np.arange(d))
    bead_pos = []

    before += background
    # bead_density directly = probability a pixel is a bead center
    mask = np.random.rand(d, d) < bead_density
    rows, cols = np.where(mask)
    bead_pos = list(zip(rows.tolist(), cols.tolist()))

    before += np.random.normal(0, noise_level, (d, d))

    for pos in bead_pos:
        xl = int(pos[1] - 10 * sigma)
        xu = int(pos[1] + 10 * sigma)
        yl = int(pos[0] - 10 * sigma)
        yu = int(pos[0] + 10 * sigma)

        xl_c, xu_c = max(0, xl), min(d, xu)
        yl_c, yu_c = max(0, yl), min(d, yu)
        if xl_c >= xu_c or yl_c >= yu_c:
            continue  # bead window fully outside image somehow

        profile = (
            amplitude
            * np.exp(-((X[yl_c:yu_c, xl_c:xu_c] - pos[1]) ** 2) / (2 * sigma**2))
            * np.exp(-((Y[yl_c:yu_c, xl_c:xu_c] - pos[0]) ** 2) / (2 * sigma**2))
        )
        before[yl_c:yu_c, xl_c:xu_c] += profile

    # --- cast to proper 8-bit grayscale ---
    before = np.clip(np.round(before), 0, 255).astype(np.uint16)

    return before, bead_pos


def force(
    x: int,
    y: int,
    magnitude: float,
    noise_strength: float,
):
    """
    Returns a displacement vector (dx, dy) based on position.
    """

    distance = np.sqrt(x**2 + y**2)
    if distance < 1e-6:
        return 0, 0
    # Rotation
    dx = -y
    dy = x
    # Inwards force
    dx -= x
    dy -= y
    # Scaling
    dx *= magnitude / distance
    dy *= magnitude / distance

    # Add random noise
    noise_x = random.uniform(-noise_strength, noise_strength)
    noise_y = random.uniform(-noise_strength, noise_strength)
    total_dx = dx + noise_x
    total_dy = dy + noise_y

    return total_dx, total_dy


def traction_patch(x, y, R=50.0, nu=0.5, f0=1.0, E=1):
    r = np.sqrt(x**2 + y**2)
    epsilon = r**2 / R**2
    theta = np.arcsin(y / r)
    if r < 1e-6:
        return 0, 0
    if r < R:
        N1 = 4 * ellipk(epsilon)
        N2 = (
            4
            * np.cos(2 * theta)
            * ((r**2 + R**2) * ellipk(epsilon) + (r**2 - R**2) * ellipe(epsilon))
        ) / (3 * r**2)
        N2 += 4 * np.sin(theta) ** 2 * ellipk(epsilon)
        N3 = (
            2
            * np.cos(2 * theta)
            * (
                (r**2 + 2 * R**2) * ellipk(epsilon)
                + 2 * (r**2 - R**2) * ellipe(epsilon)
            )
        ) / (3 * r**2)
        N4 = (
            -N2
            - 4 * np.sin(theta) ** 2 * ellipk(epsilon)
            + 4 * np.cos(theta) ** 2 * ellipk(epsilon)
        )
    else:
        epsilon2 = R**2 / r**2
        N1 = (4 * (r**2 * ellipk(epsilon2)) + (R**2 - r**2) * ellipe(epsilon2)) / (
            r * R
        )
        N2 = (
            (6 * r**2 - 2 * (r**2 - 2 * R**2) * np.cos(theta)) * ellipk(epsilon2)
            + 2 * (r**2 - R**2) * (np.cos(2 * theta) - 3) * ellipe(epsilon2)
        ) / (3 * r * R)
        N3 = (
            2
            * np.sin(2 * theta)
            * ((r**2 - 2 * R**2) * ellipk(epsilon2) + (R**2 - r**2) * ellipe(epsilon2))
        ) / (3 * r * R)
        N4 = (
            (6 * r**2 - 2 * (r**2 - 2 * R**2) * np.cos(theta)) * ellipk(epsilon2)
            - 2 * (r**2 - R**2) * (np.cos(2 * theta) - 3) * ellipe(epsilon2)
        ) / (3 * r * R)

    dx = ((R * (1 + nu)) / (np.pi * E)) * (
        ((1 - nu) * N1 + nu * N2) * f0 * np.cos(theta) - N3 * f0 * np.sin(theta)
    )
    dy = ((R * (1 + nu)) / (np.pi * E)) * (
        -nu * N3 * f0 * np.cos(theta) + ((1 - nu) * N1 + nu * N4) * f0 * np.sin(theta)
    )

    if math.isnan(dx) or math.isnan(dy) or math.isinf(dx) or math.isinf(dy):
        return 0, 0
    return dx, dy


def Gaussian_Force(x, y, force_strength):

    force_x = -force_strength * np.exp(-((x) ** 2 + (y) ** 2) / (2 * 10**2)) * (x) / 10
    force_y = -force_strength * np.exp(-((x) ** 2 + (y) ** 2) / (2 * 10**2)) * (y) / 10
    return force_x, force_y


# Apply force and move beads
def generate_after(
    before: np.ndarray, magnitude: float, noise_strength: float
) -> np.ndarray:
    """Generates particle field after force application.

    Args:
        before: Before Image
        magnitude: Magnitude of force
        force_par: force parameters

    Returns:

    """
    after = np.copy(before)
    d = np.shape(before)[0]
    for row in range(d):
        for col in range(d):
            if before[row][col] > 0:
                # Relative position to center
                x = col - d // 2
                y = row - d // 2
                dx, dy = force(x, y, magnitude, noise_strength)

                step_x = int(np.rint(dx))
                step_y = int(np.rint(dy))

                new_row = row + step_y
                new_col = col + step_x

                if 0 <= new_row < d and 0 <= new_col < d:
                    after[new_row][new_col] += before[row][col]

                # Clear original position
                after[row][col] -= before[row][col]
    return after


def generate_after_vector(
    before: np.ndarray,
    bead_pos: list,
    ux: np.ndarray,
    uy: np.ndarray,
    background: int = 100,
    d: int = 500,
    noise_level: float = 1,
    amplitude: float = 1000,
    sigma: float = 2,
) -> np.ndarray:
    """Generates particle field after force application.

    Args:
        before: Before Image
        magnitude: Magnitude of force
        force_par: force parameters
    Returns:

    """

    new_pos = []
    for pos in bead_pos:
        x = int(pos[1])
        y = int(pos[0])

        x_new = x + ux[y][x]
        y_new = y + uy[y][x]
        new_pos.append((y_new, x_new))

    X, Y = np.meshgrid(np.arange(d), np.arange(d))
    after = np.zeros((d, d))
    after += background
    after += np.random.normal(0, noise_level, (d, d))

    for pos in new_pos:
        xl = int(pos[1] - 10 * sigma)
        xu = int(pos[1] + 10 * sigma)
        yl = int(pos[0] - 10 * sigma)
        yu = int(pos[0] + 10 * sigma)

        xl_c, xu_c = max(0, xl), min(d, xu)
        yl_c, yu_c = max(0, yl), min(d, yu)
        if xl_c >= xu_c or yl_c >= yu_c:
            continue  # bead window fully outside image somehow

        profile = (
            amplitude
            * np.exp(-((X[yl_c:yu_c, xl_c:xu_c] - pos[1]) ** 2) / (2 * sigma**2))
            * np.exp(-((Y[yl_c:yu_c, xl_c:xu_c] - pos[0]) ** 2) / (2 * sigma**2))
        )
        after[yl_c:yu_c, xl_c:xu_c] += profile

    # --- cast to proper 8-bit grayscale ---
    after = np.clip(np.round(after), 0, 255).astype(np.uint16)

    return after
