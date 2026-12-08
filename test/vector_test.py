import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.registration import optical_flow_ilk
from traction_force.displacement import dft_displacement, elastix_displacement
from traction_force.force import tract
from traction_force.plot import plot_dis_vec

import sim
import vector

d = 700  # in pixel
bead_density = 0.02  # in percent
A = 200  # Pascal
E = 1200  # Youngs Modulus in pascal
nu = 0.49
noise = 10
background = 100
sigma = 0.1  # Micrometer
R = 1  # Micrometer; Radius of Adhesion spot
N = 6  # Number of adhesion spots
C_r = 10  # in micrometer; Radius of Cell
mue2pix = 0.0772  # micrometer per pixel
intensity = 200
grid = 8
sigma /= mue2pix

# Generate before
before, pos = sim.generate_before(
    d,
    bead_density,
    noise_level=noise,
    background=background,
    sigma=sigma,
    amplitude=intensity,
)

plt.figure()
plt.title("Before")
plt.imshow(before, cmap="gray")
# plt.savefig("test/before.tiff")

# Generate after
ux, uy, Fx, Fy = vector.vector_force(d, 0, nu, E, R, d // 2, d // 2, mue2pix)
for i in range(N):
    Cx = C_r / mue2pix * np.cos(i * 2 * np.pi / N) + d // 2
    Cy = C_r / mue2pix * np.sin(i * 2 * np.pi / N) + d // 2
    uxt, uyt, Fxt, Fyt = vector.vector_force(d, A, nu, E, R / mue2pix, Cx, Cy, mue2pix)
    ux += uxt
    uy += uyt
    Fx += Fxt
    Fy += Fyt

# ux = vector.add_gaussian_noise(ux, noise)
# uy = vector.add_gaussian_noise(uy, noise)
after = sim.generate_after_vector(
    before, pos, ux / mue2pix, uy / mue2pix, background, d, noise, intensity, sigma
)

plt.figure()
plt.title("After")
plt.imshow(after, cmap="gray")
# plt.savefig("test/after.tiff")

# Calculate displacements
result = dft_displacement(before, after, grid, grid)[0] * mue2pix
# dis = optical_flow_ilk(after, before, radius=12) * mue2pix
# result = np.stack([dis[1], dis[0]], axis=-1)
# result = elastix_displacement(after, before, grid, grid, grid, grid) * mue2pix


plot_dis_vec(result, mode="both")
plt.savefig("test/calculated_displacement.jpg")

# Calculate tractions
tractions = tract(result, E, nu, mue2pix, 1e-15, 70, 70, 2, [True, grid])

t = tractions["tractions"].real

plot_dis_vec(t, mode="both")
plt.savefig("test/calculated_traction.jpg")

# print(np.max(result))

Image.fromarray(before).save("test/before.tif")
Image.fromarray(after).save("test/after.tif")

plt.figure()
plt.imshow(np.sqrt(ux**2 + uy**2))
plt.title("True Displacements")
plt.colorbar()
plt.savefig("test/True_Displacement.jpg")

plt.figure()
plt.imshow(np.sqrt(Fx**2 + Fy**2))
plt.title("True Tractions")
plt.colorbar()
plt.savefig("test/True_Tractions.jpg")


plt.show()


# Debug
print("Maxium displacement is:", np.max(np.sqrt(ux**2 + uy**2)))

# Calculate some metric for reconstructed values
## Compare mean stress
F = np.sqrt(Fx**2 + Fy**2)
print("Mean stress of ground truth in the entire field of view is:", np.mean(F))

t = np.sqrt(t[:, :, 0] ** 2 + t[:, :, 1] ** 2)
print("Mean stress of reconstructed stress in the entire field of view is:", np.mean(t))

## Total Force
force_truth = np.sum(F) * mue2pix**2
print("Total force of ground truth in the entire field of view is:", force_truth)

force_rec = np.sum(t) * grid**2 * mue2pix**2
print("Total force of reconstructed stress in the entire field of view is:", force_rec)

## Downsample and compare pixel wise:
F_down = F[::grid, ::grid]
F_down = F_down[: t.shape[0], : t.shape[1]]
print(
    "Difference per pixel in the mean is:",
    np.mean(np.abs(F_down - t)),
)

## Metric by Schwarz
### DTMA
tDTMA = 0
SNR = 0
t_masked = np.copy(t)
for i in range(N):
    Cx = C_r / (mue2pix * grid) * np.cos(i * 2 * np.pi / N) + t.shape[1] // 2
    Cy = C_r / (mue2pix * grid) * np.sin(i * 2 * np.pi / N) + t.shape[0] // 2
    R_rec = R / (mue2pix * grid)
    tDTMA += np.mean(
        t[int(Cy - R_rec) : int(Cy + R_rec), int(Cx - R_rec) : int(Cx + R_rec)]
        - F_down[
            int(Cy - R_rec) : int(Cy + R_rec),
            int(Cx - R_rec) : int(Cx + R_rec),
        ]
    ) / np.mean(
        F_down[
            int(Cy - R_rec) : int(Cy + R_rec),
            int(Cx - R_rec) : int(Cx + R_rec),
        ]
    )
    print(
        np.mean(
            F_down[
                int(Cy - R_rec) : int(Cy + R_rec),
                int(Cx - R_rec) : int(Cx + R_rec),
            ]
        ),
        R_rec,
    )
    SNR += np.mean(
        t[int(Cy - R_rec) : int(Cy + R_rec), int(Cx - R_rec) : int(Cx + R_rec)]
    )
    t_masked[int(Cy - R_rec) : int(Cy + R_rec), int(Cx - R_rec) : int(Cx + R_rec)] = (
        np.nan
    )

tDTMA /= N
SNR /= N * np.std(t_masked, where=np.invert(np.isnan(t_masked)))

prim_SNR = np.mean(t) / np.std(t)

print("tDTMA:", tDTMA)
print("SNR:", SNR)
print("Primitve SNR:", prim_SNR)
